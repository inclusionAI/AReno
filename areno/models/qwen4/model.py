"""Native text path for the Qwen4 hybrid MoE checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F

from areno.engine.layers.attention_backend.infer import build_infer_attention_backend
from areno.engine.layers.attention_backend.train import build_train_attention_backend
from areno.engine.layers.vocab import VocabParallelEmbedding, VocabParallelLMHead
from areno.engine.parallel.context import get_tp_context
from areno.engine.runtime.decoder import decoder_activation_offload, project_lm_head
from areno.engine.runtime.recompute import checkpoint_layer, tokenwise_forward
from areno.engine.runtime.routing_replay import resolve_softmax_routes
from areno.models.base import CausalLMOutput, ModelAdapter
from areno.models.qwen3_5.model import (
    Qwen35FullAttention,
    Qwen35GatedDeltaNet,
    Qwen35MoeAdapter,
    Qwen35MoeForCausalLM,
    Qwen35MoeMLP,
)
from areno.models.qwen4.attention import GroupIndexer
from areno.models.qwen4.ple import PerLayerEmbedding, Projection, StreamNorm, normalize


class HyperConnection(nn.Module):
    def __init__(self, config, *, final=False):
        super().__init__()
        text = config.hf_text_config
        self.count = text["hc_count"]
        width = config.hidden_size * self.count
        self.hc_norm = StreamNorm(width, config.hidden_size, config.rms_norm_eps)
        self.input_mix_weight_down = Projection(width, text["hc_lowrank"], bias=False)
        self.input_mix_weight_up = Projection(text["hc_lowrank"], width, bias=False)
        self.block_inject_weight = None if final else Projection(width, self.count, bias=False)

    def forward(self, x):
        norm = self.hc_norm(x)
        low = F.silu(self.input_mix_weight_down(norm) / self.count)
        mixing = self.input_mix_weight_up(low).sigmoid()
        mixed = (norm * mixing).unflatten(-1, (self.count, -1)).mean(-2)
        if self.block_inject_weight is None:
            return mixed
        return mixed, 2 * (self.block_inject_weight(norm) / self.count).sigmoid()


class Qwen4DeltaNet(Qwen35GatedDeltaNet):
    def _rmsnorm_gate(self, x, gate):
        norm = normalize(x, self.eps)
        return (self.norm_weight * norm.to(x.dtype) * gate.float().sigmoid()).to(x.dtype)

    def _causal_conv(self, x, train_meta, infer_meta):
        if infer_meta is None and x.is_cuda and self.native_delta and not getattr(train_meta, "packed", False):
            return self._causal_conv_dense(x)
        return super()._causal_conv(x, train_meta, infer_meta)


class Qwen4Attention(Qwen35FullAttention):
    def __init__(self, config, index):
        super().__init__(config, index)
        self.indexer = GroupIndexer(config)
        self.index_cache = None
        self.train_backend = build_train_attention_backend(config.attn_backend, fixed_native_tiles=True)
        self.infer_backend = build_infer_attention_backend(config.attn_backend, fixed_native_tiles=True)
        # Preserve the checkpoint's zero-centered scales without rounding 1+w in BF16.
        self.q_norm = StreamNorm(self.head_dim, self.head_dim, config.rms_norm_eps)
        self.k_norm = StreamNorm(self.head_dim, self.head_dim, config.rms_norm_eps)

    def set_kv_cache(self, k_cache, v_cache):
        super().set_kv_cache(k_cache, v_cache)
        self.index_cache = k_cache.new_zeros(*k_cache.shape[:2], self.indexer.dim)

    def clear_kv_cache(self):
        super().clear_kv_cache()
        self.index_cache = None

    def _attend(self, hidden_states, q, k, v, position_ids, train_meta, infer_meta):
        if infer_meta is not None and self.infer_backend is None:
            self.infer_backend = build_infer_attention_backend(self.attn_backend, fixed_native_tiles=True)
        dense = super()._attend(hidden_states, q, k, v, position_ids, train_meta, infer_meta)
        return self.indexer.apply_sparse(self, hidden_states, position_ids, q, k, v, dense, train_meta, infer_meta)


class Qwen4MoE(Qwen35MoeMLP):
    def _experts(self, flat, ids, weights):
        if flat.is_cuda and self.experts.use_native_kernels(self.native_backend):
            return self.experts.native_forward(flat, ids, weights, self._fused_moe_config)
        return self.experts(flat, ids, weights)

    def forward(self, x, train_meta):
        flat = x.reshape(-1, x.shape[-1])
        if flat.is_cuda:
            from areno.accel.kernels.invariant_linear import InvariantLinear

            logits = InvariantLinear.apply(flat, self.gate.to(flat.dtype), None)
            gate = InvariantLinear.apply(flat, self.shared_expert_gate[None], None)
        else:
            logits = F.linear(flat, self.gate.to(flat.dtype))
            gate = F.linear(flat, self.shared_expert_gate[None])
        weights, ids = logits.float().softmax(-1).topk(self.top_k)
        if self.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        ids, weights = resolve_softmax_routes(
            self.routing_layer_slot, logits, ids, weights, renormalize=self.norm_topk_prob
        )
        # Keep routing outside the chunk VJP. Both native BF16 and packed NF4
        # kernels receive the same per-token expert assignments on recompute.
        routed = tokenwise_forward(self._experts, flat, ids, weights.to(flat.dtype).float(), train_meta=train_meta)
        shared = tokenwise_forward(self.shared_expert, flat, train_meta=train_meta)
        return (routed + shared * gate.sigmoid()).view_as(x)


class DecoderLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.ple = PerLayerEmbedding(config) if index + 1 in config.hf_text_config["ple_layer_ids"] else None
        self.attn_hyper_connection = HyperConnection(config)
        self.mlp_hyper_connection = HyperConnection(config)
        attention = Qwen4DeltaNet if config.layer_types[index] == "linear_attention" else Qwen4Attention
        self.attention = attention(config, index)
        self.mlp = Qwen4MoE(config, index)

    def _attention_block(self, x, embedding, positions, train_meta, infer_meta):
        if self.ple is not None:
            x = x + self.ple(x, embedding, train_meta, infer_meta)
        mixed, inject = self.attn_hyper_connection(x)
        result = self.attention(mixed, positions, train_meta, infer_meta)
        return x + (result.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)

    def forward(self, x, embedding, positions, train_meta, infer_meta):
        x = checkpoint_layer(
            self._attention_block,
            x,
            embedding,
            positions,
            train_meta,
            infer_meta,
            train_meta=train_meta,
            infer_meta=infer_meta,
        )
        mixed, inject = self.mlp_hyper_connection(x)
        result = self.mlp(mixed, train_meta if infer_meta is None else None)
        return x + (result.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


class Qwen4MoeForCausalLM(Qwen35MoeForCausalLM):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, dtype=config.dtype)
        self.layers = nn.ModuleList(DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.hyper_connection_mixer = HyperConnection(config, final=True)
        self.lm_head = VocabParallelLMHead(config.hidden_size, config.vocab_size, dtype=config.dtype)

    def forward(
        self,
        input_ids,
        position_ids=None,
        train_meta=None,
        infer_meta=None,
        features=None,
        defer_lm_head=False,
        logits_indices=None,
        ple_inputs=None,
    ):
        if features is not None and any(features):
            raise ValueError("Qwen4 MoE currently accepts text inputs only")
        if getattr(train_meta, "sequence_parallel", False):
            raise ValueError("Qwen4 MoE requires sequence_parallel=False")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        text = self.config.hf_text_config
        hidden = self.embed_tokens(input_ids).repeat(1, 1, text["hc_count"])
        if ple_inputs is None:
            ple_inputs = self._lookup(input_ids, train_meta, infer_meta)
        embeddings = iter(ple_inputs)
        with decoder_activation_offload(hidden, train_meta):
            for layer in self.layers:
                embedding = next(embeddings) if layer.ple is not None else None
                hidden = layer(hidden, embedding, position_ids, train_meta, infer_meta)
        hidden = self.hyper_connection_mixer(hidden)
        logits = project_lm_head(self.lm_head, hidden, defer=defer_lm_head, logits_indices=logits_indices)
        return CausalLMOutput(logits_shard=logits, hidden_states=hidden)

    def _lookup(self, ids, train_meta, infer_meta):
        slots = None
        if infer_meta is not None:
            slots = infer_meta.recurrent_slots
            slots = (slots if slots is not None else infer_meta.block_table[:, 0]).long()
        cu = getattr(infer_meta if infer_meta is not None else train_meta, "cu_seqlens", None)
        return [ple.ple_embedding(ids, cu, slots).to(self.config.dtype) for ple in self._embeddings()]

    def prepare_decode_inputs(self, input_ids, infer_meta):
        embeddings = self._lookup(input_ids, None, infer_meta)
        return {"ple_inputs": torch.stack(embeddings)} if embeddings else {}

    def _embeddings(self):
        for layer in self.layers:
            if layer.ple is not None:
                yield layer.ple

    def set_kv_caches(self, kv_caches, *, num_slots=None):
        super().set_kv_caches(kv_caches, num_slots=num_slots)
        for ple in self._embeddings():
            ple.allocate(num_slots if num_slots is not None else (len(kv_caches[0][0]) if kv_caches else 1))

    def reset_kv_caches(self):
        super().reset_kv_caches()
        for ple in self._embeddings():
            ple.reset()

    def reset_recurrent_cache_slots(self, slots):
        super().reset_recurrent_cache_slots(slots)
        for ple in self._embeddings():
            ple.reset(slots)

    def clear_kv_caches(self):
        super().clear_kv_caches()
        for ple in self._embeddings():
            ple.cache = ple.ple_embedding.cache = None


class Qwen4MoeAdapter(ModelAdapter):
    name = "qwen4_moe"
    supports_qlora = True

    @property
    def lora_initializer(self):
        from areno.models.qwen3_5.lora import initialize_qwen35_lora

        return initialize_qwen35_lora

    def match_hf_config(self, hf_config):
        return hf_config.get("model_type") in (self.name, "qwen4_moe_text")

    def config_from_hf(self, hf_config):
        text = hf_config.get("text_config") or hf_config
        if text.get("output_gate_type") != "sigmoid":
            raise ValueError("Qwen4 MoE requires sigmoid output gates")
        config = Qwen35MoeAdapter().config_from_hf(hf_config)
        config.model_type = self.name
        config.hf_text_config = dict(text)
        config.checkpoint_prefix = "model.language_model" if "text_config" in hf_config else "model"
        return config

    def build(self, config):
        if get_tp_context().world_size != 1:
            raise ValueError("Qwen4 MoE requires TP=1")
        return Qwen4MoeForCausalLM(config)

    def load_weights(self, model, model_path):
        from .checkpoint import load_weights

        load_weights(model, model_path)

    def save_weights(self, model, output_path, source_path):
        from .checkpoint import save_weights

        return save_weights(model, output_path, source_path)

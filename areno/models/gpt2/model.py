"""AReno-native GPT-2 with learned absolute position embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from areno.engine.checkpoints.common import (
    build_checkpoint_policy_plan,
    load_checkpoint_weights,
    save_checkpoint_weights,
)
from areno.engine.checkpoints.io import SafetensorsIndex
from areno.engine.config import ModelConfig, _parse_dtype
from areno.engine.layers.attention import CausalSelfAttention
from areno.engine.layers.linear import ColumnParallelLinear, RowParallelLinear, mark_tensor_parallel_parameter
from areno.engine.runtime.metadata import InferMeta, TrainMeta
from areno.engine.runtime.recompute import tokenwise_forward
from areno.models.base import ModelAdapter
from areno.models.gpt2.checkpoint import BARE_CHECKPOINT, HF_CHECKPOINT
from areno.models.qwen3.model import Qwen3ForCausalLM


class Gpt2LayerNorm(nn.LayerNorm):
    def __init__(self, config: ModelConfig):
        super().__init__(config.hidden_size, eps=config.rms_norm_eps, dtype=config.dtype)
        for parameter in (self.weight, self.bias):
            mark_tensor_parallel_parameter(parameter, False, sequence_parallel=True, tp_grad_allreduce=True)


class Gpt2MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.up_proj = ColumnParallelLinear(config.hidden_size, config.intermediate_size, bias=True)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=True)
        self.activation = {
            "gelu_new": nn.GELU(approximate="tanh"),
            "gelu_pytorch_tanh": nn.GELU(approximate="tanh"),
            "gelu": nn.GELU(),
            "relu": nn.ReLU(),
            "silu": nn.SiLU(),
        }[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.up_proj(hidden_states)))


class Gpt2DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        scale = config.attention_softmax_scale
        if (config.hf_text_config or {}).get("scale_attn_by_inverse_layer_idx"):
            scale = (config.head_dim**-0.5 if scale is None else scale) / (layer_idx + 1)
        self.input_layernorm = Gpt2LayerNorm(config)
        self.self_attn = CausalSelfAttention(
            config, layer_idx, use_rotary=False, output_bias=True, softmax_scale=scale, fixed_native_tiles=True
        )
        self.post_attention_layernorm = Gpt2LayerNorm(config)
        self.mlp = Gpt2MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        train_meta: TrainMeta | None = None,
        infer_meta: InferMeta | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), position_ids, train_meta, infer_meta
        )
        return hidden_states + tokenwise_forward(
            self.mlp, self.post_attention_layernorm(hidden_states), train_meta=train_meta, infer_meta=infer_meta
        )


class Gpt2ForCausalLM(Qwen3ForCausalLM):
    """GPT-2 blocks on the common packed decoder and KV-cache lifecycle."""

    def __init__(self, config: ModelConfig):
        super().__init__(config, layer_cls=Gpt2DecoderLayer, norm=Gpt2LayerNorm(config))
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size, dtype=config.dtype)
        mark_tensor_parallel_parameter(self.position_embeddings.weight, False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def embed_inputs(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) + self.position_embeddings(position_ids)


class Gpt2Adapter(ModelAdapter):
    """Adapter for text-only Hugging Face GPT-2 causal LM checkpoints."""

    name = "gpt2"

    def match_hf_config(self, hf_config: dict[str, Any]) -> bool:
        return str(hf_config.get("model_type", "")).lower() == self.name

    def config_from_hf(self, hf_config: dict[str, Any]) -> ModelConfig:
        if hf_config.get("add_cross_attention"):
            raise ValueError("GPT-2 cross-attention is not supported")
        hidden = int(hf_config["n_embd"])
        heads = int(hf_config["n_head"])
        if heads < 1 or hidden % heads:
            raise ValueError("GPT-2 n_embd must be divisible by n_head")
        head_dim = hidden // heads
        return ModelConfig(
            model_type=self.name,
            checkpoint_prefix="transformer",
            vocab_size=int(hf_config["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(hf_config.get("n_inner") or 4 * hidden),
            num_hidden_layers=int(hf_config["n_layer"]),
            num_attention_heads=heads,
            num_key_value_heads=heads,
            head_dim=head_dim,
            rms_norm_eps=float(hf_config.get("layer_norm_epsilon", 1e-5)),
            max_position_embeddings=int(hf_config.get("n_positions", hf_config.get("n_ctx", 1024))),
            learned_position_embeddings=True,
            qkv_bias=True,
            qk_norm=False,
            dtype=_parse_dtype(hf_config.get("torch_dtype") or hf_config.get("dtype")),
            tie_word_embeddings=bool(hf_config.get("tie_word_embeddings", True)),
            hidden_act=str(hf_config.get("activation_function", "gelu_new")),
            attention_softmax_scale=head_dim**-0.5 if hf_config.get("scale_attn_weights", True) else 1.0,
            hf_text_config={"scale_attn_by_inverse_layer_idx": bool(hf_config.get("scale_attn_by_inverse_layer_idx"))},
        )

    def build(self, config: ModelConfig) -> nn.Module:
        if config.hidden_act not in {"gelu_new", "gelu_pytorch_tanh", "gelu", "relu", "silu"}:
            raise ValueError(f"unsupported GPT-2 activation {config.hidden_act!r}")
        return Gpt2ForCausalLM(config)

    def load_weights(self, model: nn.Module, model_path: str | Path) -> None:
        index = SafetensorsIndex(model_path)
        spec = HF_CHECKPOINT if HF_CHECKPOINT.top_level.embedding_key in index.weight_map else BARE_CHECKPOINT
        load_checkpoint_weights(model, model_path, spec, index=index)

    def save_weights(self, model: nn.Module, output_path: str | Path, source_path: str | Path | None) -> str | None:
        # Legacy checkpoints serialize causal masks. AReno builds masks from
        # request metadata and exports the canonical Transformers weight keys.
        return save_checkpoint_weights(model, str(output_path), source_path, HF_CHECKPOINT, copy_passthrough=False)

    def build_policy_plan(self, model: nn.Module):
        return build_checkpoint_policy_plan(model, HF_CHECKPOINT)

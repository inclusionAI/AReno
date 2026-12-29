"""Bidirectional TP=1 tensor views for Qwen4 MoE language checkpoints."""

import torch

from areno.engine.checkpoints.common import copy_source_passthrough_weights
from areno.engine.checkpoints.io import (
    CheckpointTensorStore,
    SafetensorsIndex,
    rank0_tensor,
    write_hf_safetensors_checkpoint,
)
from areno.models.qwen3_5.model import Qwen35FullAttention


def _views(model):
    prefix = model.config.checkpoint_prefix
    yield f"{prefix}.embed_tokens.weight", model.embed_tokens.weight
    yield "lm_head.weight", model.lm_head.weight
    yield from model.hyper_connection_mixer.state_dict(prefix=f"{prefix}.hyper_connection_mixer.").items()
    for i, layer in enumerate(model.layers):
        base = f"{prefix}.layers.{i}"
        for name in ("attn_hyper_connection", "mlp_hyper_connection", "ple"):
            module = getattr(layer, name)
            if module is not None:
                yield from module.state_dict(prefix=f"{base}.{name}.").items()

        a = layer.attention
        if isinstance(a, Qwen35FullAttention):
            path = f"{base}.self_attn"
            qkv = a.qkv_proj.weight.split(a.qkv_proj.local_out_features)
            for name, weight in zip(("q", "k", "v"), qkv, strict=True):
                yield f"{path}.{name}_proj.weight", weight
            yield f"{path}.o_proj.weight", a.o_proj.weight
            yield f"{path}.q_norm.weight", a.q_norm.weight
            yield f"{path}.k_norm.weight", a.k_norm.weight
            yield from a.indexer.state_dict(prefix=f"{path}.indexer.").items()
        else:
            path = f"{base}.linear_attn"
            qkv, z = a.in_proj_qkvz.weight.split((2 * a.key_dim + a.value_dim, a.value_dim))
            b, alpha = a.in_proj_ba.weight.chunk(2)
            yield f"{path}.in_proj_qkv.weight", qkv
            yield f"{path}.in_proj_z.weight", z
            yield f"{path}.in_proj_b.weight", b
            yield f"{path}.in_proj_a.weight", alpha
            yield f"{path}.conv1d.weight", a.conv1d_weight
            yield f"{path}.out_proj.weight", a.out_proj.weight
            yield f"{path}.norm.weight", a.norm_weight
            yield f"{path}.dt_bias", a.dt_bias
            yield f"{path}.A_log", a.A_log

        mlp = layer.mlp
        yield f"{base}.mlp.gate.weight", mlp.gate
        yield f"{base}.mlp.experts.gate_up_proj", mlp.experts.gate_up_weight
        yield f"{base}.mlp.experts.down_proj", mlp.experts.down_weight
        yield f"{base}.mlp.shared_expert_gate.weight", mlp.shared_expert_gate[None]
        for name in ("gate_proj", "up_proj", "down_proj"):
            yield f"{base}.mlp.shared_expert.{name}.weight", getattr(mlp.shared_expert, name).weight


def _tables(model):
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            path = f"{model.config.checkpoint_prefix}.layers.{i}.ple.ple_embedding.ngram_embedding"
            yield path, layer.ple.ple_embedding


@torch.no_grad()
def load_weights(model, model_path):
    index = SafetensorsIndex(model_path)
    try:
        views = dict(_views(model))
        tables = []
        for path, embedding in _tables(model):
            count = model.config.hf_text_config["split_ngram_parts"]
            names = [f"{path}.shard_{i}.weight" for i in range(count)]
            tables.append((embedding, names))
        expected = set(views).union(*(names for _, names in tables))
        actual = {
            key
            for key in index.weight_map
            if key.startswith(model.config.checkpoint_prefix + ".") or key == "lm_head.weight"
        }
        if expected != actual:
            raise ValueError(
                f"Qwen4 checkpoint mismatch: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
            )
        index.set_progress_total(len(expected))
        for name, dst in views.items():
            src = index.get_tensor(name)
            if src.shape != dst.shape:
                raise ValueError(f"{name}: expected {dst.shape}, got {src.shape}")
            # On unified memory GPUs, direct DMA from a multi-GB file
            # mapping serializes page faults. Stage a bounded window at a time.
            if dst.is_cuda and src.device.type == "cpu" and src.nbytes >= 64 << 20:
                block = (64 << 20) // src.element_size()
                for target, data in zip(dst.view(-1).split(block), src.view(-1).split(block), strict=True):
                    target.copy_(data.clone())
            else:
                dst.copy_(src)
        for embedding, names in tables:
            embedding.shards = tuple(index.get_tensor(name) for name in names)
            shape = (len(embedding.shards[0]), embedding.width)
            if any(shard.shape != shape for shard in embedding.shards):
                raise ValueError(f"Invalid Qwen4 n-gram shard layout, expected {shape}")
    finally:
        index.close()


@torch.no_grad()
def save_weights(model, output_path, source_path):
    tensors = CheckpointTensorStore()
    for name, value in _views(model):
        tensors[name] = rank0_tensor(value)
    for path, embedding in _tables(model):
        for i, shard in enumerate(embedding.shards):
            tensors[f"{path}.shard_{i}.weight"] = rank0_tensor(shard)
    saved = write_hf_safetensors_checkpoint(tensors, output_path, source_path)
    if saved is not None and source_path is not None:
        copy_source_passthrough_weights(source_path, saved, protected_prefix=model.config.checkpoint_prefix + ".")
    return saved

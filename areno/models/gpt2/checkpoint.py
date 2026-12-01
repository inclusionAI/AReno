"""GPT-2 checkpoint layouts, including legacy bare transformer keys."""

from areno.engine.checkpoints.common import (
    CheckpointSpec,
    LayerSpec,
    PackedSectionColumnSpec,
    ParallelTensorSpec,
    ReplicatedTensorSpec,
    TopLevelSpec,
)


def checkpoint_spec(prefix: str) -> CheckpointSpec:
    qkv = "self_attn.qkv_proj"
    qkv_weight = PackedSectionColumnSpec(
        "{prefix}.attn.c_attn.weight",
        f"{qkv}.weight",
        f"{qkv}.out_features",
        f"{qkv}.local_out_features",
        transpose=True,
    )
    qkv_bias = PackedSectionColumnSpec(
        "{prefix}.attn.c_attn.bias", f"{qkv}.bias", f"{qkv}.out_features", f"{qkv}.local_out_features"
    )
    projections = (
        qkv_weight,
        qkv_bias,
        ParallelTensorSpec("{prefix}.attn.c_proj.weight", "self_attn.o_proj.weight", 1, transpose=True),
        ParallelTensorSpec("{prefix}.mlp.c_fc.weight", "mlp.up_proj.weight", 0, transpose=True),
        ParallelTensorSpec("{prefix}.mlp.c_fc.bias", "mlp.up_proj.bias", 0),
        ParallelTensorSpec("{prefix}.mlp.c_proj.weight", "mlp.down_proj.weight", 1, transpose=True),
    )
    return CheckpointSpec(
        top_level=TopLevelSpec(
            embedding_key=f"{prefix}wte.weight",
            embedding_attr="embed_tokens",
            norm_key=f"{prefix}ln_f.weight",
            replicated=(
                ReplicatedTensorSpec(f"{prefix}ln_f.bias", "norm.bias"),
                ReplicatedTensorSpec(f"{prefix}wpe.weight", "position_embeddings.weight"),
            ),
        ),
        layer=LayerSpec(
            prefix=f"{prefix}h.{{layer}}",
            replicated=(
                ReplicatedTensorSpec("{prefix}.ln_1.weight", "input_layernorm.weight"),
                ReplicatedTensorSpec("{prefix}.ln_1.bias", "input_layernorm.bias"),
                ReplicatedTensorSpec("{prefix}.ln_2.weight", "post_attention_layernorm.weight"),
                ReplicatedTensorSpec("{prefix}.ln_2.bias", "post_attention_layernorm.bias"),
                ReplicatedTensorSpec("{prefix}.attn.c_proj.bias", "self_attn.o_proj.bias"),
                ReplicatedTensorSpec("{prefix}.mlp.c_proj.bias", "mlp.down_proj.bias"),
            ),
            load_ops=projections,
            save_ops=projections,
        ),
    )


HF_CHECKPOINT = checkpoint_spec("transformer.")
BARE_CHECKPOINT = checkpoint_spec("")

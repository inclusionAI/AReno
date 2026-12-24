from __future__ import annotations

import pytest
import torch
from torch import nn

from areno.models.olmo2.checkpoint import CHECKPOINT_SPEC
from areno.models.olmo2.config import config_from_hf
from areno.models.olmo2.semantics import post_norm_residual, projected_rms_norm


def test_olmo2_config_translation_matches_checkpoint():
    config = config_from_hf(
        {
            "model_type": "olmo2",
            "vocab_size": 100352,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 16,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 500000,
            "max_position_embeddings": 4096,
            "torch_dtype": "bfloat16",
            "hidden_act": "silu",
            "tie_word_embeddings": False,
            "attention_bias": False,
        }
    )

    assert config.model_type == "olmo2"
    assert config.head_dim == 128
    assert config.rope_theta == 500000
    assert config.dtype == torch.bfloat16
    assert config.qk_norm is False


def test_olmo2_checkpoint_maps_projected_qk_norms():
    mappings = {(spec.key, spec.attr, spec.dim) for spec in CHECKPOINT_SPEC.layer.load_ops if hasattr(spec, "dim")}

    assert ("{prefix}.self_attn.q_norm.weight", "self_attn.q_norm.weight", 0) in mappings
    assert ("{prefix}.self_attn.k_norm.weight", "self_attn.k_norm.weight", 0) in mappings


def test_olmo2_projected_rmsnorm_matches_full_vector_reference():
    hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    weight = torch.ones(4)
    squared_sum = hidden.float().square().sum(dim=-1, keepdim=True)

    output = projected_rms_norm(hidden, squared_sum, weight, global_size=4, eps=1e-6)
    expected = hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + 1e-6)

    torch.testing.assert_close(output, expected)


def test_olmo2_decoder_applies_post_norm_before_residual_add():
    hidden = torch.ones(1, 2, 32)

    output = post_norm_residual(hidden, hidden, nn.Identity())
    output = post_norm_residual(output, output, nn.Identity())

    torch.testing.assert_close(output, hidden * 4)


@pytest.mark.parametrize("mode", ["prefill", "decode", None])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_olmo2_invariant_linear_is_scoped_to_single_rank_prefill(monkeypatch, mode, tp_size):
    from types import SimpleNamespace

    from areno.engine.layers.linear import _BATCH_INVARIANT_PREFILL
    from areno.engine.runtime.metadata import InferMeta
    from areno.models.olmo2 import model as olmo2

    observed = []

    def capture_forward(self, *args):
        observed.append(_BATCH_INVARIANT_PREFILL.get())

    monkeypatch.setattr(olmo2.Qwen3ForCausalLM, "forward", capture_forward)
    monkeypatch.setattr(olmo2, "get_tp_context", lambda: SimpleNamespace(world_size=tp_size))
    model = object.__new__(olmo2.Olmo2ForCausalLM)
    model.forward(torch.zeros(1, 2, dtype=torch.long), infer_meta=InferMeta(mode=mode) if mode else None)

    assert observed == [mode == "prefill" and tp_size == 1]
    assert not _BATCH_INVARIANT_PREFILL.get()

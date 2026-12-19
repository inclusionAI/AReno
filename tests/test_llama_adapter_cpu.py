from __future__ import annotations

import pytest
import torch

from areno.engine.layers.rotary import RotaryEmbedding
from areno.models.llama.model import LlamaAdapter, LlamaRotaryEmbedding


def _config():
    return {
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "rope_theta": 500000.0,
        "max_position_embeddings": 64,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    }


def test_llama3_rotary_matches_transformers_and_has_training_gradients():
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    raw_config = _config()
    config = LlamaAdapter().config_from_hf(raw_config)
    rope = LlamaRotaryEmbedding(config)
    frequencies, scale = ROPE_INIT_FUNCTIONS["llama3"](LlamaConfig(**raw_config), torch.device("cpu"))
    angles = torch.outer(torch.arange(64).float(), frequencies)
    angles = torch.cat((angles, angles), dim=-1)
    torch.testing.assert_close(rope.cos_cached, angles.cos() * scale)
    torch.testing.assert_close(rope.sin_cached, angles.sin() * scale)

    query = torch.randn(1, 3, 1, 128, requires_grad=True)
    key = torch.randn_like(query, requires_grad=True)
    output_query, output_key = rope(query, key, torch.tensor([[0, 31, 63]]))
    (output_query.sum() + output_key.sum()).backward()
    assert torch.isfinite(query.grad).all() and query.grad.abs().sum() > 0
    assert torch.isfinite(key.grad).all() and key.grad.abs().sum() > 0


@pytest.mark.parametrize("scaled", [False, True])
def test_llama_adapter_preserves_config_and_reuses_scaled_rope(scaled):
    raw_config = _config()
    if not scaled:
        del raw_config["rope_scaling"]
    adapter = LlamaAdapter()
    config = adapter.config_from_hf(raw_config)
    model = adapter.build(config)
    expected_type = LlamaRotaryEmbedding if scaled else RotaryEmbedding
    assert type(model.layers[0].self_attn.rope) is expected_type
    assert config.hf_text_config == raw_config
    if scaled:
        assert model.layers[0].self_attn.rope is model.layers[1].self_attn.rope

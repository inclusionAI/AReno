"""GPT-2 weight layout, absolute positions, and checkpoint round trips."""

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from areno.engine.layers import linear, vocab
from areno.models.registry import (
    adapter_from_hf,
    build_model,
    build_policy_weight_plan,
    config_from_hf,
    load_model_weights,
    save_model_weights,
)


@pytest.mark.parametrize("legacy", [False, True], ids=["transformers", "legacy-bare"])
def test_gpt2_checkpoint_matches_transformers_and_round_trips(tmp_path, monkeypatch, legacy):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(vocab, "areno_vocab_embedding", lambda ids, weight, start, end: F.embedding(ids, weight))
    monkeypatch.setattr(linear, "_areno_linear_forward", F.linear)
    config = transformers.GPT2Config(
        vocab_size=32,
        n_positions=24,
        n_embd=16,
        n_head=2,
        n_layer=2,
        n_inner=40,
        bos_token_id=0,
        eos_token_id=1,
        scale_attn_by_inverse_layer_idx=True,
        scale_attn_weights=not legacy,
        tie_word_embeddings=legacy,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(42)
    reference = transformers.GPT2LMHeadModel(config).eval()
    source = tmp_path / "source"
    reference.save_pretrained(source)
    if legacy:
        tensors = {key: weight.contiguous() for key, weight in reference.transformer.state_dict().items()}
        tensors["h.0.attn.bias"] = torch.ones((1, 1, 24, 24), dtype=torch.bool).tril()
        save_file(tensors, source / "model.safetensors", metadata={"format": "pt"})

    assert adapter_from_hf(source).name == "gpt2"
    native_config = config_from_hf(source)
    assert native_config.max_position_embeddings == 24
    assert native_config.intermediate_size == 40
    native = build_model(native_config).eval()
    load_model_weights(native, native_config, source)
    assert (native.lm_head.weight is native.embed_tokens.weight) == legacy
    assert native.layers[0].self_attn.rope is None
    with pytest.raises(ValueError, match="24-token position table"):
        native(torch.zeros((1, 25), dtype=torch.long))

    input_ids = torch.tensor([[8, 1, 11, 12]])
    position_ids = torch.tensor([[7, 8, 9, 10]])
    with torch.no_grad():
        expected = reference(input_ids, position_ids=position_ids).logits
        actual = native(input_ids, position_ids=position_ids).logits_shard
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    plan = build_policy_weight_plan(native, native_config)
    assert plan["transformer.h.0.attn.c_attn.weight"].policy_layout().shape == (48, 16)
    output = tmp_path / "output"
    save_model_weights(native, native_config, output, source)
    restored = build_model(native_config).eval()
    load_model_weights(restored, native_config, output)
    restored_reference = transformers.GPT2LMHeadModel.from_pretrained(output, attn_implementation="eager").eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(input_ids, position_ids=position_ids).logits_shard, actual, rtol=0, atol=0)
        torch.testing.assert_close(restored_reference(input_ids, position_ids=position_ids).logits, expected)

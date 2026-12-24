from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import areno.api.multimodal as multimodal
from areno.api.multimodal import encode_processor_messages, record_has_multimodal
from areno.engine.data.batch import to_device
from areno.engine.data.rollout_state import InferenceBatchState


@pytest.fixture
def gemma4_text_model(monkeypatch):
    from areno.engine.layers import linear, norm, vocab
    from areno.models.gemma4 import model as gemma4

    def rmsnorm(x, weight, eps):
        result = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype)
        return result if weight is None else result * weight.to(x.dtype)

    def embedding(ids, weight, vocab_start, vocab_end):
        return F.embedding(ids - vocab_start, weight)

    def gelu_and_mul(x):
        gate, up = x.chunk(2, dim=-1)
        return F.gelu(gate, approximate="tanh") * up

    monkeypatch.setattr(norm, "_areno_rmsnorm_no_compile", rmsnorm)
    monkeypatch.setattr(linear, "areno_linear", F.linear)
    monkeypatch.setattr(vocab, "areno_vocab_embedding", embedding)
    monkeypatch.setattr(gemma4, "_areno_optional_scale_rmsnorm_no_compile", rmsnorm)
    monkeypatch.setattr(gemma4, "_areno_gelu_tanh_and_mul_no_compile", gelu_and_mul)
    monkeypatch.setattr(
        gemma4.Gemma4Attention,
        "forward_infer",
        lambda self, q, k, v, meta: self.forward_train(q, k, v, None),
    )
    config = gemma4.Gemma4Adapter().config_from_hf(
        {
            "model_type": "gemma4",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 16,
            "max_position_embeddings": 32,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "sliding_window": 4,
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 8,
            "use_double_wide_mlp": True,
            "final_logit_softcapping": 3.0,
            "dtype": "float32",
        }
    )
    config.attn_backend = "native"
    torch.manual_seed(2026)
    model = gemma4.Gemma4Adapter().build(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim > 1:
                parameter.normal_(std=0.02)
    return model


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_gemma4_inference_covers_ple_and_decoder_with_invariant_linear(gemma4_text_model, mode):
    from areno.engine.layers.linear import _BATCH_INVARIANT_PREFILL
    from areno.engine.runtime.metadata import InferMeta

    model = gemma4_text_model
    seen = []
    handles = [
        module.register_forward_pre_hook(lambda *args: seen.append(_BATCH_INVARIANT_PREFILL.get()))
        for module in (model.per_layer_model_projection, model.layers[0], model.lm_head)
    ]
    try:
        with torch.no_grad():
            model(torch.tensor([[3, 4, 5]]), infer_meta=InferMeta(mode=mode))
        assert seen == [True, True, True]
        assert not _BATCH_INVARIANT_PREFILL.get()
        seen.clear()
        output = model(torch.tensor([[3, 4, 5]]))
        output.logits_shard.square().mean().backward()
        assert seen == [False, False, False]
        assert model.per_layer_model_projection.weight.grad.abs().max() > 0
    finally:
        for handle in handles:
            handle.remove()


def test_gemma4_kv_allocation_preserves_cross_layer_sharing(gemma4_text_model):
    model = gemma4_text_model
    caches = model.allocate_kv_caches(3, 4, torch.device("cpu"))
    model.set_kv_caches(caches)

    assert caches[0] is caches[2]
    assert caches[1] is caches[3]
    assert caches[0][0].shape == (3, 4, 1, 8)
    assert caches[1][0].shape == (3, 4, 1, 16)
    assert model.layers[2].self_attn.k_cache is model.layers[0].self_attn.k_cache
    assert model.layers[3].self_attn.v_cache is model.layers[1].self_attn.v_cache
    for layer_caches in caches[:2]:
        for cache in layer_caches:
            cache.zero_()
            cache[0].fill_(2)
    model.copy_kv_cache_page(0, 1, 3)
    for layer_caches in caches:
        for cache in layer_caches:
            torch.testing.assert_close(cache[1, :3], cache[0, :3])
            assert not cache[1, 3:].any()


@pytest.mark.parametrize("batched", [False, True])
def test_gemma4_video_accepts_concatenated_frames_and_batched_frames(gemma4_text_model, batched):
    model = gemma4_text_model
    pixels = torch.randn(2, 4, 3)
    positions = torch.zeros(2, 4, 2, dtype=torch.long)

    class VisionTower(torch.nn.Module):
        def forward(self, pixel_values, pixel_position_ids, return_dict):
            torch.testing.assert_close(pixel_values, pixels)
            torch.testing.assert_close(pixel_position_ids, positions)
            return SimpleNamespace(last_hidden_state=torch.ones(2, 4, model.config.hidden_size))

    model.vision_tower = VisionTower()
    model.embed_vision = torch.nn.Identity()
    features = {
        "pixel_values_videos": pixels.unsqueeze(0) if batched else pixels,
        "video_position_ids": positions.unsqueeze(0) if batched else positions,
    }
    result = model._project_modality(features, "video", torch.device("cpu"), torch.float32)

    assert result.shape == (8, model.config.hidden_size)


class _NativeProcessor:
    image_token_id = 101
    audio_token_id = 102
    video_token_id = 103

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return {
            "input_ids": torch.tensor([[1, 101, 102, 103, 2]]),
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 1, 3, 2, 0]]),
            "pixel_values": torch.ones(1, 2, 3),
            "image_position_ids": torch.zeros(1, 2, 2, dtype=torch.long),
            "input_features": torch.ones(1, 4, 3),
            "input_features_mask": torch.ones(1, 4, dtype=torch.bool),
            "pixel_values_videos": torch.ones(1, 1, 2, 3),
            "video_position_ids": torch.zeros(1, 1, 2, 2, dtype=torch.long),
        }


def test_native_processor_normalizes_openai_media_parts():
    processor = _NativeProcessor()
    tokens, features = encode_processor_messages(
        processor,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}},
                    {"type": "text", "text": "describe"},
                ],
            }
        ],
    )

    assert tokens == [1, 101, 102, 103, 2]
    assert features["modality_token_ids"] == {"image": 101, "video": 103, "audio": 102}
    parts = processor.messages[0]["content"]
    assert parts[0] == {"type": "image", "url": "data:image/png;base64,AA=="}
    assert parts[1] == {"type": "audio", "url": "data:audio/wav;base64,AA=="}
    assert parts[2] == {"type": "video", "url": "data:video/mp4;base64,AA=="}


def test_record_detects_media_inside_messages():
    assert record_has_multimodal(
        {"messages": [{"role": "user", "content": [{"type": "audio", "audio": "/tmp/a.wav"}]}]}
    )


def test_gemma4_torchvision_video_fps_is_backfilled(monkeypatch):
    from transformers import video_utils

    def read_video(*args, **kwargs):
        return torch.zeros(2, 3, 4, 4), torch.empty(0), {}

    fake_io = SimpleNamespace(
        read_video=read_video,
        read_video_timestamps=lambda *args, **kwargs: ([0, 1], 24.0),
    )
    processor_type = type("Gemma4Processor", (), {})
    processor_type.__module__ = "transformers.models.gemma4.processing_gemma4"
    monkeypatch.setattr(video_utils, "torchvision_io", fake_io, raising=False)
    monkeypatch.setattr(multimodal, "_VIDEO_FPS_PATCHED", False)

    multimodal._ensure_gemma4_torchvision_video_fps(processor_type())
    _, _, info = fake_io.read_video("capture.mp4")

    assert info["video_fps"] == 24.0


def test_torchvision_video_fps_uses_safe_default():
    fake_io = SimpleNamespace(read_video_timestamps=lambda *args, **kwargs: ([], None))

    assert multimodal._read_torchvision_fps(fake_io, "capture.mp4") == 30.0


def test_rollout_chunks_track_each_modality_offset():
    prompt = [1, 101, 101, 2, 102, 102, 102, 3, 103, 4]
    features = {
        "modality_token_ids": {"image": 101, "audio": 102, "video": 103},
        "pixel_values": torch.ones(1, 2, 3),
        "image_position_ids": torch.zeros(1, 2, 2, dtype=torch.long),
        "input_features": torch.ones(1, 4, 3),
        "input_features_mask": torch.ones(1, 4, dtype=torch.bool),
        "pixel_values_videos": torch.ones(1, 1, 2, 3),
        "video_position_ids": torch.zeros(1, 1, 2, 2, dtype=torch.long),
    }
    state = InferenceBatchState(
        [prompt],
        max_new_tokens=1,
        max_prefill_tokens=6,
        max_cache_len=32,
        kv_block_size=4,
        num_cache_blocks=8,
        prompt_features=[features],
    )

    first = state.build_prefill_payload()
    first_row = first["features"]["image_feature_rows"][0]
    assert first_row["modality_token_offsets"] == {"image": 0, "audio": 0, "video": 0}
    assert first_row["modality_token_counts"] == {"image": 2, "audio": 2, "video": 0}

    second = state.build_prefill_payload()
    second_row = second["features"]["image_feature_rows"][0]
    assert second_row["modality_token_offsets"] == {"image": 2, "audio": 2, "video": 0}
    assert second_row["modality_token_counts"] == {"image": 0, "audio": 1, "video": 1}


def test_gemma4_embedding_ids_replace_all_media_tokens():
    from areno.models.gemma4_utils import text_embedding_ids

    ids = torch.tensor([[1, 101, 102, 103, 2]])
    result = text_embedding_ids(ids, modality_token_ids=(101, 102, 103), pad_token_id=0)

    assert result.tolist() == [[1, 0, 0, 0, 2]]


def test_gemma4_frozen_media_modules_stay_in_eval_mode():
    from areno.models.gemma4_utils import keep_frozen_modules_in_eval

    modules = [torch.nn.Dropout(0.5), torch.nn.Linear(2, 2)]
    for module in modules:
        module.train()

    keep_frozen_modules_in_eval(modules)

    assert all(not module.training for module in modules)


def test_to_device_preserves_repeated_media_tensor_aliases():
    media = torch.ones(2, 3)

    moved = to_device([{"pixel_values": media}, {"pixel_values": media}], torch.device("meta"))

    assert moved[0]["pixel_values"] is moved[1]["pixel_values"]

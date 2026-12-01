from types import SimpleNamespace

import torch

from areno.engine.data.rollout_state import _slice_prompt_multimodal_features
from areno.engine.runtime.train_step import _pack_multimodal_features
from areno.models.minicpmv47 import MiniCPMV47Adapter
from areno.models.minicpmv47.processing import prepare_media_features
from areno.models.qwen3_5.model import Qwen35GatedDeltaNet


def test_minicpm47_dense_adapter_uses_canvas_rope_and_keeps_media_frozen():
    checkpoint = {
        "model_type": "minicpmv4_7",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "layer_types": ["full_attention", "linear_attention"],
            "rope_parameters": {"mrope_section": [1, 1, 2], "partial_rotary_factor": 0.5},
            "max_position_embeddings": 32,
        },
        "vision_config": {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 8,
            "patch_size": 2,
        },
    }
    adapter = MiniCPMV47Adapter()
    assert adapter.match_hf_config(checkpoint)
    config = adapter.config_from_hf(checkpoint)
    config.attn_backend = "native"
    model = adapter.build(config).train()
    assert config.model_type == "minicpmv47"
    assert model.layers[0].attention.rope.mrope_section == (1, 1, 2)
    assert model.layers[0].attention.rope.mrope_interleaved
    assert isinstance(model.layers[1].attention, Qwen35GatedDeltaNet)
    assert model.layers[1].attention.native_delta
    for module in (model.vision_tower, model.merger):
        assert not module.training
        assert not any(parameter.requires_grad for parameter in module.parameters())
    assert any(parameter.requires_grad for parameter in model.layers.parameters())
    checkpoint["text_config"]["model_type"] = "qwen3_5_moe_text"
    assert not adapter.match_hf_config(checkpoint)


def test_minicpm47_mixed_media_order_and_positions_survive_packed_training():
    markers = {"<image>": 10, "</image>": 11, "<slice>": 12, "</slice>": 13}
    tokenizer = SimpleNamespace(convert_tokens_to_ids=markers.__getitem__, encode=lambda text, **kwargs: [14])
    media_processor = SimpleNamespace(downsample_mode="16x")
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        image_start_token="<image>",
        image_end_token="</image>",
        slice_start_token="<slice>",
        slice_end_token="</slice>",
        image_processor=media_processor,
        video_processor=media_processor,
    )
    tokens = [2, 10, 98, 11, 3, 10, 99, 99, 11, 4]
    features = {
        "mm_token_type_ids": torch.tensor([[0, 0, 2, 0, 0, 0, 1, 1, 0, 0]]),
        "pixel_values": torch.ones(1, 3, 2, 64),
        "target_sizes": torch.tensor([[4, 8]]),
        "pixel_values_videos": torch.zeros(1, 3, 2, 32),
        "target_sizes_videos": torch.tensor([[4, 4]]),
        "image_token_id": 99,
    }

    prepare_media_features(processor, tokens, features)
    assert features["target_sizes"].tolist() == [[4, 4], [4, 8]]
    assert features["pixel_values"].shape == (1, 3, 2, 96)
    assert not features["pixel_values"][..., :32].any()
    assert features["pixel_values"][..., 32:].all()
    positions = features["mrope_position_ids"]
    assert positions[:, 1].tolist() == [1, 0, 0]
    assert positions[:, 6:8].tolist() == [[4, 4], [4, 4], [4, 5]]
    assert positions[:, -1].tolist() == [7, 7, 7]

    _, _, video_prefill = _slice_prompt_multimodal_features(features, tokens, 0, 5)
    assert video_prefill["image_token_offset"] == 0
    assert video_prefill["image_token_count"] == 1
    _, _, image_prefill = _slice_prompt_multimodal_features(features, tokens, 5, 5)
    assert image_prefill["image_token_offset"] == 1
    assert image_prefill["image_token_count"] == 2

    packed = _pack_multimodal_features(
        [features], torch.tensor([tokens + [5, 6]]), torch.tensor([len(tokens) + 2]), torch.device("cpu")
    )
    assert packed["image_token_mask"].nonzero().flatten().tolist() == [2, 6, 7]
    assert packed["mrope_position_ids"][:, -2:].tolist() == [[8, 9], [8, 9], [8, 9]]

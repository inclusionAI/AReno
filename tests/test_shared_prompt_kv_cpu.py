from types import SimpleNamespace

from areno.engine.shared_prompt_kv import SharedPromptKVCapability, shared_prompt_kv_capability
from areno.models import registry


def _model(model_type: str, *, enable_moe_block: bool = False):
    return SimpleNamespace(model_type=model_type, enable_moe_block=enable_moe_block)


def test_shared_prompt_kv_capabilities_cover_validated_families():
    assert shared_prompt_kv_capability(_model("qwen3")) is not None
    assert shared_prompt_kv_capability(_model("llama")) is not None
    assert shared_prompt_kv_capability(_model("olmo2")) is not None

    qwen35 = shared_prompt_kv_capability(_model("qwen3_5"))
    assert qwen35 is not None
    assert not qwen35.allow_prompt_features

    qwen35_vl = shared_prompt_kv_capability(_model("qwen3_5_vl"))
    assert qwen35_vl is not None
    assert qwen35_vl.allow_prompt_features

    gemma4 = shared_prompt_kv_capability(_model("gemma4"))
    assert gemma4 is not None
    assert gemma4.allow_prompt_features

    for model_type in ("phi4mm", "minicpmv46"):
        capability = shared_prompt_kv_capability(_model(model_type))
        assert capability is not None
        assert capability.allow_prompt_features


def test_shared_prompt_kv_capabilities_fall_back_for_unknown_and_moe_models():
    assert shared_prompt_kv_capability(_model("gemma4", enable_moe_block=True)) is None
    assert shared_prompt_kv_capability(_model("unknown")) is None
    assert shared_prompt_kv_capability(_model("qwen3_moe")) is None
    assert shared_prompt_kv_capability(_model("qwen3", enable_moe_block=True)) is None
    assert shared_prompt_kv_capability(_model("qwen3_5_moe")) is None
    assert shared_prompt_kv_capability(_model("qwen3_5_vl_moe")) is None


def test_shared_prompt_kv_uses_registered_adapter_capabilities(monkeypatch):
    monkeypatch.setattr(registry, "_ADAPTERS", {})
    monkeypatch.setattr(registry, "_PLUGINS_LOADED", True)
    capability = SharedPromptKVCapability(allow_prompt_features=True)
    registry.register_adapter(SimpleNamespace(name="custom", shared_prompt_kv=capability))
    registry.register_adapter(SimpleNamespace(name="independent"))

    assert shared_prompt_kv_capability(_model("custom")) is capability
    assert shared_prompt_kv_capability(_model("independent")) is None

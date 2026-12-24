"""Shared prompt KV capabilities declared by model adapters."""

from __future__ import annotations

from dataclasses import dataclass

from areno.engine.config import ModelConfig


@dataclass(frozen=True, slots=True)
class SharedPromptKVCapability:
    """Capabilities required by shared prompt KV caching for one model family."""

    allow_prompt_features: bool = False


def shared_prompt_kv_capability(model: ModelConfig) -> SharedPromptKVCapability | None:
    """Return the capability for a config, or ``None`` when unsupported."""

    from areno.models.registry import _adapter

    if getattr(model, "enable_moe_block", False):
        return None
    try:
        adapter = _adapter(str(model.model_type).lower())
    except ValueError:
        return None
    return getattr(adapter, "shared_prompt_kv", None)

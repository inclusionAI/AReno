"""MiniCPM-V 4.7 reuses the dense 4.6 weights with canvas M-RoPE."""

from __future__ import annotations

from typing import Any

from areno.engine.config import ModelConfig
from areno.models.minicpmv46 import MiniCPMV46Adapter


class MiniCPMV47Adapter(MiniCPMV46Adapter):
    name = "minicpmv47"

    def match_hf_config(self, hf_config: dict[str, Any]) -> bool:
        return (
            hf_config.get("model_type") == "minicpmv4_7"
            and (hf_config.get("text_config") or {}).get("model_type") == "qwen3_5_text"
        )

    def config_from_hf(self, hf_config: dict[str, Any]) -> ModelConfig:
        config = super().config_from_hf(hf_config)
        rope = hf_config["text_config"]["rope_parameters"]
        section = tuple(int(value) for value in rope["mrope_section"])
        if len(section) != 3 or sum(section) != int(config.head_dim * config.partial_rotary_factor) // 2:
            raise ValueError("MiniCPM-V 4.7 requires three M-RoPE sections spanning the rotary frequency pairs")
        config.mrope_section = section
        config.mrope_interleaved = bool(rope.get("mrope_interleaved", True))
        return config

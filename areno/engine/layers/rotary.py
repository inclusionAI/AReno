"""Compute rotary embeddings on demand for the supplied positions.

Only FP32 inverse frequencies are stored. The constructors retain
``max_position`` for compatibility with model adapters.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dim by 90 degrees: (-x2, x1)."""

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _normalize_mrope_positions(position_ids: torch.Tensor) -> torch.Tensor | None:
    """Return Qwen-style MRoPE positions as (3, batch, seqlen), if present."""

    if position_ids.ndim == 2 and int(position_ids.shape[0]) == 3:
        return position_ids.unsqueeze(1)
    if position_ids.ndim == 3 and int(position_ids.shape[0]) == 3:
        return position_ids
    if position_ids.ndim == 3 and int(position_ids.shape[1]) == 3:
        return position_ids.permute(1, 0, 2)
    return None


def _apply_interleaved_mrope(x: torch.Tensor, mrope_section: tuple[int, int, int]) -> torch.Tensor:
    """Match SGLang/Qwen3.5-VL's interleaved T/H/W RoPE axis selection."""

    out = x[0].clone()
    out[..., 1 : mrope_section[1] * 3 : 3] = x[1, ..., 1 : mrope_section[1] * 3 : 3]
    out[..., 2 : mrope_section[2] * 3 : 3] = x[2, ..., 2 : mrope_section[2] * 3 : 3]
    return out


class RotaryEmbedding(nn.Module):
    """Standard RoPE that rotates every (i, i+head_dim/2) pair."""

    def __init__(self, head_dim: int, max_position: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> RotaryEmbedding:
        # Rounding frequencies to the weight dtype shifts long-context phases.
        inv_freq = self.inv_freq
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq = inv_freq.to(device=self.inv_freq.device)
        return self

    def _angles(self, position_ids: torch.Tensor) -> torch.Tensor:
        return position_ids.float().unsqueeze(-1) * self.inv_freq

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = self._angles(position_ids)
        cos = angles.cos().to(q.dtype).unsqueeze(-2)
        sin = angles.sin().to(q.dtype).unsqueeze(-2)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            first, second = x.chunk(2, dim=-1)
            return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

        return rotate(q), rotate(k)


class PartialRotaryEmbedding(RotaryEmbedding):
    """RoPE applied to only the first ``partial_rotary_factor`` of each head.

    The remaining "pass" channels are left untouched and concatenated back.
    Supports both neox-style (paired by half) and gpt-j-style (paired by
    adjacent channels) rotation via ``is_neox_style``.
    """

    def __init__(
        self,
        head_dim: int,
        max_position: int,
        theta: float,
        partial_rotary_factor: float,
        *,
        is_neox_style: bool,
        mrope_section: tuple[int, int, int] | None = None,
        mrope_interleaved: bool = False,
    ):
        rope_dim = int(head_dim * partial_rotary_factor)
        super().__init__(rope_dim, max_position, theta)
        self.rope_dim = rope_dim
        self.is_neox_style = is_neox_style
        self.mrope_section = mrope_section
        self.mrope_interleaved = mrope_interleaved

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self._cos_sin(position_ids, q.dtype)
        # Split each head into rotated and pass-through segments.
        q_rot, q_pass = q[..., : self.rope_dim], q[..., self.rope_dim :]
        k_rot, k_pass = k[..., : self.rope_dim], k[..., self.rope_dim :]
        q_rot = apply_rotary(q_rot, cos, sin, self.is_neox_style)
        k_rot = apply_rotary(k_rot, cos, sin, self.is_neox_style)
        return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)

    def _cos_sin(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = _normalize_mrope_positions(position_ids)
        if positions is None or self.mrope_section is None:
            angles = self._angles(position_ids)
        else:
            # Select each frequency's time, height or width axis before taking cos/sin.
            angles = self._angles(positions)
            if self.mrope_interleaved:
                angles = _apply_interleaved_mrope(angles, self.mrope_section)
            else:
                parts = angles.split(self.mrope_section, dim=-1)
                angles = torch.cat([part[i] for i, part in enumerate(parts)], dim=-1)
        cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
        return torch.cat((cos, cos), dim=-1).unsqueeze(-2), torch.cat((sin, sin), dim=-1).unsqueeze(-2)


class Gemma4RotaryEmbedding(RotaryEmbedding):
    """Gemma4 pairs the two head halves and skips the tail of each half."""

    def __init__(self, head_dim: int, max_position: int, theta: float, partial_rotary_factor: float):
        super().__init__(head_dim, max_position, theta)
        # Keep the full head_dim denominator. Zero frequency gives the identity rotation.
        rope_angles = int(head_dim * partial_rotary_factor) // 2
        self.inv_freq[rope_angles:] = 0


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_neox_style: bool) -> torch.Tensor:
    """Apply RoPE to ``x`` using neox or gpt-j channel pairing."""

    if is_neox_style:
        # Pair channel i with channel i + head_dim/2 (rotate_half layout).
        return (x * cos) + (rotate_half(x) * sin)
    # gpt-j style: pair adjacent channels (i, i+1) and rotate per pair.
    cos = cos[..., : x.shape[-1] // 2]
    sin = sin[..., : x.shape[-1] // 2]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = (x1 * cos) - (x2 * sin)
    out2 = (x2 * cos) + (x1 * sin)
    # Re-interleave the rotated pairs back to the original channel order.
    return torch.stack((out1, out2), dim=-1).flatten(-2)

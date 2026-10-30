"""Training-time FlashAttention backend.

Supports two activation layouts:

- padded (default): tensors are ``(batch, seqlen, heads, head_dim)`` and
  use `flash_attn_func` directly.
- varlen packed: when `TrainMeta.cu_seqlens` is supplied the tensors are
  flattened to ``(total_tokens, heads, head_dim)`` and routed through
  `flash_attn_varlen_func` so packed batches without padding can be
  trained efficiently.

The ``native`` backend keeps rollout prefill/decode on native kernels while
CUDA training uses PyTorch's SDPA math backend unless kernel matching is
requested. NPU training uses native Ascend kernels, including when the optional
flash library is unavailable or the tensor layout is unsupported.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from areno.accel.attention import TILED_HEAD_DIMS, areno_varlen_causal_attention
from areno.engine.layers.attention_backend.common import (
    AttnBackend,
    build_attention_call,
    expand_kv_heads,
    require_flash_attention_supported,
    use_native_attention,
)
from areno.engine.runtime.activation_compression import saved_uncompressed
from areno.engine.runtime.metadata import TrainMeta

_SDPA_MATH_QUERY_CHUNK = 512
# A module flag rather than a ContextVar: activation recompute replays the
# forward on autograd's device thread, which does not inherit context variables.
_DETERMINISTIC_FLASH_BACKWARD = False


@contextmanager
def deterministic_flash_backward() -> Iterator[None]:
    """Use FlashAttention's deterministic backward for forwards run inside."""

    global _DETERMINISTIC_FLASH_BACKWARD
    previous = _DETERMINISTIC_FLASH_BACKWARD
    _DETERMINISTIC_FLASH_BACKWARD = True
    try:
        yield
    finally:
        _DETERMINISTIC_FLASH_BACKWARD = previous


class TrainAttentionBackend(nn.Module, ABC):
    """Abstract training attention backend."""

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: TrainMeta | None,
        window_size: tuple[int, int] | None = None,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class FlashAttnTrainAttentionBackend(TrainAttentionBackend):
    """FlashAttention backend shared by padded and varlen packed training."""

    def __init__(
        self,
        attn_backend: AttnBackend = "flash",
        *,
        native_train_matches_rollout: bool | None = None,
        fixed_native_tiles: bool = False,
    ):
        super().__init__()
        self.attn_backend = attn_backend
        self.native_train_matches_rollout = (
            attn_backend == "native" if native_train_matches_rollout is None else native_train_matches_rollout
        )
        self.fixed_native_tiles = fixed_native_tiles

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: TrainMeta | None,
        window_size: tuple[int, int] | None = None,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        # Attention backward recombines its saved Q, K, V, output and softmax
        # statistics exactly; compressing them independently breaks that.
        with saved_uncompressed():
            return self._attend(q, k, v, meta, window_size, softmax_scale)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: TrainMeta | None,
        window_size: tuple[int, int] | None,
        softmax_scale: float | None,
    ) -> torch.Tensor:
        if (
            self.attn_backend == "native"
            and self.native_train_matches_rollout
            and q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape[-1] in TILED_HEAD_DIMS
            and k.shape[-1] == q.shape[-1]
            and v.shape[-1] <= q.shape[-1]
            and q.shape[-2] % k.shape[-2] == 0
            and k.shape[-2] == v.shape[-2]
            and (meta is None or not meta.bi_attn)
            and (self.fixed_native_tiles or (meta is not None and meta.cu_seqlens is not None))
        ):
            from areno.accel.kernels.native_attention import PackedAttention, tiled_forward

            window = _native_window_left(window_size or (-1, -1))
            bounds = meta.cu_seqlens if meta is not None else None
            if bounds is None:
                bounds = torch.arange(q.shape[0] + 1, device=q.device, dtype=torch.int32) * q.shape[1]
            args = (
                q.reshape(-1, *q.shape[-2:]).contiguous(),
                k.reshape(-1, *k.shape[-2:]).contiguous(),
                v.reshape(-1, *v.shape[-2:]).contiguous(),
                bounds.contiguous(),
                -1 if window is None else window,
                q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale,
            )
            if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
                out = PackedAttention.apply(*args, self.fixed_native_tiles)
            else:
                out = tiled_forward(*args, fixed_tiles=self.fixed_native_tiles)
            return out.view(*q.shape[:-1], v.shape[-1])
        call = build_attention_call(q, k, v, window_size, softmax_scale)
        # Sliding attention and recurrent/linear layers keep their existing semantics.
        causal = not (getattr(meta, "bi_attn", False) and call.window_size == (-1, -1))
        if not causal and use_native_attention(self.attn_backend, call.q):
            return call.trim_value_dim(_bidirectional_train(call.q, call.k, call.v, meta, call.softmax_scale))
        if use_native_attention(self.attn_backend, call.q):
            use_kernel = q.device.type == "npu" or (self.native_train_matches_rollout and q.is_cuda)
            native_fn = _native_train_areno if use_kernel else _native_train
            out = native_fn(call.q, call.k, call.v, meta, call.window_size, call.softmax_scale)
            return call.trim_value_dim(out)
        require_flash_attention_supported(call, mode="training attention")
        if meta is not None and meta.cu_seqlens is not None:
            # Varlen packed path: tensors must be flattened to (T, H, D) so
            # cu_seqlens can carve out the per-sequence boundaries.
            if meta.max_seqlen is None:
                raise ValueError("TrainMeta.max_seqlen is required with cu_seqlens")
            batch, seqlen = q.shape[:2]
            del batch, seqlen
            q_flat = q.reshape(-1, q.shape[-2], q.shape[-1])
            k_flat = k.reshape(-1, k.shape[-2], k.shape[-1])
            v_flat = v.reshape(-1, v.shape[-2], v.shape[-1])
            # Rebuild the AttentionCall on the flat layout so V padding is
            # applied to the tensor we actually hand to the kernel.
            flat_call = build_attention_call(q_flat, k_flat, v_flat, window_size, softmax_scale)
            out = _flash_attn_varlen_train_no_compile(
                flat_call.q,
                flat_call.k,
                flat_call.v,
                cu_seqlens_q=meta.cu_seqlens,
                cu_seqlens_k=meta.cu_seqlens,
                max_seqlen_q=meta.max_seqlen,
                max_seqlen_k=meta.max_seqlen,
                causal=causal,
                window_size=flat_call.window_size,
                softmax_scale=flat_call.softmax_scale,
            )
            out = flat_call.trim_value_dim(out)
            # Restore the original (B, S, H, D) layout for downstream code.
            return out.view(q.shape[0], q.shape[1], q.shape[2], flat_call.value_dim)

        # Padded path: directly call flash-attn over the 4D batch tensor.
        out = _flash_attn_train_no_compile(
            call.q,
            call.k,
            call.v,
            causal=causal,
            window_size=call.window_size,
            softmax_scale=call.softmax_scale,
        )
        return call.trim_value_dim(out)


def build_train_attention_backend(
    attn_backend: AttnBackend = "native",
    *,
    native_train_matches_rollout: bool | None = None,
    fixed_native_tiles: bool = False,
) -> TrainAttentionBackend:
    """Build the selected training attention backend."""

    return FlashAttnTrainAttentionBackend(
        attn_backend=attn_backend,
        native_train_matches_rollout=native_train_matches_rollout,
        fixed_native_tiles=fixed_native_tiles,
    )


@torch._dynamo.disable
def _flash_attn_train_no_compile(*args, **kwargs) -> torch.Tensor:
    """Dynamo-opaque wrapper for the dense flash-attn training kernel."""

    from areno.accel.flash_attention import flash_attention

    q = args[0] if args else kwargs["q"]
    if _DETERMINISTIC_FLASH_BACKWARD and q.is_cuda:
        kwargs["deterministic"] = True
    return flash_attention(q.device).flash_attn_func(*args, **kwargs)


@torch._dynamo.disable
def _flash_attn_varlen_train_no_compile(*args, **kwargs) -> torch.Tensor:
    """Dynamo-opaque wrapper for the packed varlen flash-attn training kernel."""

    from areno.accel.flash_attention import flash_attention

    q = args[0] if args else kwargs["q"]
    if _DETERMINISTIC_FLASH_BACKWARD and q.is_cuda:
        kwargs["deterministic"] = True
    return flash_attention(q.device).flash_attn_varlen_func(*args, **kwargs)


@torch._dynamo.disable
def _native_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: TrainMeta | None,
    window_size: tuple[int, int],
    softmax_scale: float | None,
) -> torch.Tensor:
    """Training path for attn_backend=native using PyTorch SDPA math."""

    if meta is not None and meta.cu_seqlens is not None:
        cu = meta.cu_seqlens.detach().cpu().tolist()
        q_flat = q.reshape(-1, q.shape[-2], q.shape[-1])
        k_flat = k.reshape(-1, k.shape[-2], k.shape[-1])
        v_flat = v.reshape(-1, v.shape[-2], v.shape[-1])
        outs = [
            _sdpa_math_sequence(q_flat[start:end], k_flat[start:end], v_flat[start:end], window_size, softmax_scale)
            for start, end in zip(cu[:-1], cu[1:], strict=True)
            if end > start
        ]
        return torch.cat(outs, dim=0).view(q.shape)
    k = expand_kv_heads(k, q.shape[-2])
    v = expand_kv_heads(v, q.shape[-2])
    return _sdpa_math_padded(q, k, v, window_size, softmax_scale)


def _native_train_areno(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: TrainMeta | None,
    window_size: tuple[int, int],
    softmax_scale: float | None,
) -> torch.Tensor:
    """Run native CUDA training with the same varlen kernel as rollout prefill."""

    batch, seqlen = q.shape[:2]
    if meta is not None and meta.cu_seqlens is not None:
        cu_seqlens = meta.cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
    else:
        cu_seqlens = torch.arange(
            0,
            (batch + 1) * seqlen,
            seqlen,
            device=q.device,
            dtype=torch.int32,
        )
    out = areno_varlen_causal_attention(
        q.reshape(-1, q.shape[-2], q.shape[-1]).contiguous(),
        k.reshape(-1, k.shape[-2], k.shape[-1]).contiguous(),
        v.reshape(-1, v.shape[-2], v.shape[-1]).contiguous(),
        cu_seqlens,
        window_left=_native_window_left(window_size),
        softmax_scale=softmax_scale,
        force_native=True,
    )
    return out.view_as(q)


def _native_window_left(window_size: tuple[int, int]) -> int | None:
    if window_size == (-1, -1):
        return None
    if window_size[1] != 0:
        raise ValueError("native attention backend only supports causal right window 0")
    return int(window_size[0])


@contextmanager
def _sdpa_math_kernel() -> Iterator[None]:
    with sdpa_kernel(SDPBackend.MATH):
        yield


def _sdpa_math_padded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: tuple[int, int],
    softmax_scale: float | None,
) -> torch.Tensor:
    q_seq = q.transpose(1, 2)
    k_seq = k.transpose(1, 2)
    v_seq = v.transpose(1, 2)
    if q.shape[1] > _SDPA_MATH_QUERY_CHUNK:
        return _sdpa_math_chunked(q_seq, k_seq, v_seq, window_size, softmax_scale).transpose(1, 2)
    with _sdpa_math_kernel():
        if window_size == (-1, -1):
            out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, is_causal=True, scale=softmax_scale)
        else:
            out = F.scaled_dot_product_attention(
                q_seq,
                k_seq,
                v_seq,
                attn_mask=_causal_window_mask(q.shape[1], k.shape[1], window_size, q.device, 0),
                scale=softmax_scale,
            )
    return out.transpose(1, 2)


def _sdpa_math_sequence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: tuple[int, int],
    softmax_scale: float | None,
) -> torch.Tensor:
    k = expand_kv_heads(k, q.shape[-2])
    v = expand_kv_heads(v, q.shape[-2])
    q_seq = q.transpose(0, 1).unsqueeze(0)
    k_seq = k.transpose(0, 1).unsqueeze(0)
    v_seq = v.transpose(0, 1).unsqueeze(0)
    if q.shape[0] > _SDPA_MATH_QUERY_CHUNK:
        return _sdpa_math_chunked(q_seq, k_seq, v_seq, window_size, softmax_scale).squeeze(0).transpose(0, 1)
    with _sdpa_math_kernel():
        if window_size == (-1, -1):
            out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, is_causal=True, scale=softmax_scale)
        else:
            out = F.scaled_dot_product_attention(
                q_seq,
                k_seq,
                v_seq,
                attn_mask=_causal_window_mask(q.shape[0], k.shape[0], window_size, q.device, 0),
                scale=softmax_scale,
            )
    return out.squeeze(0).transpose(0, 1)


def _sdpa_math_chunked(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    window_size: tuple[int, int],
    softmax_scale: float | None,
) -> torch.Tensor:
    chunks = []
    seqlen = q_seq.shape[-2]
    with _sdpa_math_kernel():
        for start in range(0, seqlen, _SDPA_MATH_QUERY_CHUNK):
            end = min(start + _SDPA_MATH_QUERY_CHUNK, seqlen)
            chunks.append(
                F.scaled_dot_product_attention(
                    q_seq[:, :, start:end],
                    k_seq,
                    v_seq,
                    attn_mask=_causal_window_mask(end - start, k_seq.shape[-2], window_size, q_seq.device, start),
                    scale=softmax_scale,
                )
            )
    return torch.cat(chunks, dim=-2)


def _causal_window_mask(
    q_len: int,
    k_len: int,
    window_size: tuple[int, int],
    device: torch.device,
    query_start: int,
) -> torch.Tensor:
    if window_size != (-1, -1) and window_size[1] != 0:
        raise ValueError("SDPA math training only supports causal right window 0")
    rows = torch.arange(query_start, query_start + q_len, device=device).view(q_len, 1)
    cols = torch.arange(k_len, device=device).view(1, k_len)
    mask = cols <= rows
    if window_size[0] >= 0:
        mask = mask & (cols >= rows - int(window_size[0]))
    return mask.view(1, 1, q_len, k_len)


def _bidirectional_train(q, k, v, meta, softmax_scale):
    """Full prompt SDPA, isolated by packed boundaries and bounded query chunks."""

    def sequence(qi, ki, vi):
        ki = expand_kv_heads(ki, qi.shape[-2])
        vi = expand_kv_heads(vi, qi.shape[-2])
        qs, ks, vs = (x.transpose(0, 1).unsqueeze(0) for x in (qi, ki, vi))
        with _sdpa_math_kernel():
            chunks = [
                F.scaled_dot_product_attention(
                    qs[:, :, start : start + _SDPA_MATH_QUERY_CHUNK],
                    ks,
                    vs,
                    is_causal=False,
                    scale=softmax_scale,
                )
                for start in range(0, qi.shape[0], _SDPA_MATH_QUERY_CHUNK)
            ]
        return torch.cat(chunks, dim=2).squeeze(0).transpose(0, 1)

    if meta.cu_seqlens is not None:
        cu = meta.cu_seqlens.detach().cpu().tolist()
        qf, kf, vf = (x.reshape(-1, x.shape[-2], x.shape[-1]) for x in (q, k, v))
        out = torch.cat([sequence(qf[a:b], kf[a:b], vf[a:b]) for a, b in zip(cu[:-1], cu[1:], strict=True) if b > a])
        return out.reshape(q.shape[0], q.shape[1], q.shape[2], v.shape[-1])
    return torch.stack([sequence(qi, ki, vi) for qi, ki, vi in zip(q, k, v, strict=True)])

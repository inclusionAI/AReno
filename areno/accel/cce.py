"""Selected-token log probabilities without full vocabulary logits."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

# Larger tiles reduce Python and GEMM launches while bounding temporary memory.
_VOCAB_TILE = 16384
_MAX_GRAD_BYTES = 64 * 1024 * 1024
_BF16_BLOCK_M = 64
_FP32_BLOCK_M = 32
_BLOCK_N = 128
_BLOCK_K = 32


def linear_selected_logprobs(x: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Score [N,H] inputs against a [V,H] linear head on CUDA."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("CCE expects x [N,H] and weight [V,H] with matching H")
    if labels.shape != (x.shape[0],) or labels.dtype not in (torch.int32, torch.int64):
        raise ValueError("CCE labels must be int32/int64 with shape [N]")
    if x.shape[1] == 0 or weight.shape[0] == 0:
        raise ValueError("CCE requires positive hidden and vocabulary sizes")
    if x.device.type != "cuda" or weight.device != x.device or labels.device != x.device:
        raise ValueError("CCE inputs must be on the same CUDA device")
    if x.dtype not in (torch.float32, torch.bfloat16) or weight.dtype != x.dtype:
        raise ValueError("CCE supports matching FP32 or BF16 inputs")
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise ValueError("CCE requires CUDA compute capability 8.0 or newer")
    torch._assert_async(((labels >= 0) & (labels < weight.shape[0])).all(), "CCE label out of range")
    return _LinearSelectedLogprobs.apply(x.contiguous(), weight.contiguous(), labels.contiguous())


class _LinearSelectedLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, labels):
        import triton

        from areno.accel.kernels.cce import merge_lse, project_reduce

        n, h = x.shape
        v = weight.shape[0]
        block_m = _BF16_BLOCK_M if x.dtype == torch.bfloat16 else _FP32_BLOCK_M
        tiles = triton.cdiv(v, _BLOCK_N)
        normalizer = torch.empty((n, 2), device=x.device, dtype=torch.float32)
        output = torch.empty(n, device=x.device, dtype=torch.float32)
        if v == 1:
            output.zero_()
        elif n:
            partial = torch.empty((n, tiles, 2), device=x.device, dtype=torch.float32)
            target = torch.empty_like(output)
            with torch.cuda.device(x.device):
                project_reduce[(triton.cdiv(n, block_m), tiles)](
                    x,
                    weight,
                    labels,
                    partial,
                    target,
                    normalizer,
                    output,
                    output,
                    n,
                    h,
                    v,
                    0,
                    v,
                    tiles,
                    False,
                    block_m,
                    _BLOCK_N,
                    _BLOCK_K,
                )
                merge_lse[(n,)](partial, target, normalizer, output, tiles, triton.next_power_of_2(tiles))
        ctx.save_for_backward(x, weight, labels, normalizer)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        import triton

        from areno.accel.kernels.cce import project_reduce

        x, weight, labels, normalizer = ctx.saved_tensors
        n, h = x.shape
        v = weight.shape[0]
        block_m = _BF16_BLOCK_M if x.dtype == torch.bfloat16 else _FP32_BLOCK_M
        need_x, need_w = ctx.needs_input_grad[:2]
        dx = torch.zeros(x.shape, device=x.device, dtype=torch.float32) if need_x else None
        dw = torch.empty_like(weight) if need_w else None
        upstream = upstream.contiguous()
        if n and v > 1 and (need_x or need_w):
            memory_limited_tile = _MAX_GRAD_BYTES // (n * x.element_size())
            tile_size = min(_VOCAB_TILE, max(1, memory_limited_tile), (v + 1) // 2)
            with torch.cuda.device(x.device):
                for start in range(0, v, tile_size):
                    width = min(tile_size, v - start)
                    grad = torch.empty((n, width), device=x.device, dtype=x.dtype)
                    project_reduce[(triton.cdiv(n, block_m), triton.cdiv(width, _BLOCK_N))](
                        x,
                        weight,
                        labels,
                        normalizer,
                        normalizer,
                        normalizer,
                        upstream,
                        grad,
                        n,
                        h,
                        v,
                        start,
                        width,
                        0,
                        True,
                        block_m,
                        _BLOCK_N,
                        _BLOCK_K,
                    )
                    if need_x:
                        dx.add_(torch.mm(grad, weight[start : start + width]).float())
                    if need_w:
                        torch.mm(grad.T, x, out=dw[start : start + width])
        elif need_w:
            dw.zero_()
        return dx.to(x.dtype) if need_x else None, dw, None

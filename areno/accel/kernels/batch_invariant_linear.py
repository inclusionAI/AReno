"""Batch-row-invariant BF16 linear for shared-prompt rollout prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_linear_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile_m = tl.program_id(0)
    tile_n = tl.program_id(1)
    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for block_k in range(tl.cdiv(K, BLOCK_K)):
        k = block_k * BLOCK_K + offsets_k
        input_values = tl.load(
            input_ptr + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        weight_values = tl.load(
            weight_ptr + cols[None, :] * K + k[:, None],
            mask=(cols[None, :] < N) & (k[:, None] < K),
            other=0.0,
        )
        accumulator = tl.dot(input_values, weight_values, accumulator)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + cols, mask=cols < N, other=0.0)
        accumulator += bias[None, :].to(tl.float32)

    tl.store(
        output_ptr + rows[:, None].to(tl.int64) * N + cols[None, :],
        accumulator,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def batch_invariant_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute BF16 ``input @ weight.T`` with an invariant row tile shape."""

    if torch.is_grad_enabled():
        raise RuntimeError("batch_invariant_linear is inference-only")
    if input.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("batch_invariant_linear requires BF16 input and weight")
    if input.device.type != "cuda" or weight.device.type != "cuda":
        raise ValueError("batch_invariant_linear requires CUDA tensors")
    if input.device != weight.device:
        raise ValueError("input and weight must be on the same CUDA device")
    if input.shape[-1] != weight.shape[1]:
        raise ValueError("input and weight feature dimensions do not match")

    output_features = weight.shape[0]
    input_rows = input.reshape(-1, input.shape[-1]).contiguous()
    contiguous_weight = weight.contiguous()
    rows, input_features = input_rows.shape
    output = torch.empty((rows, output_features), device=input.device, dtype=input.dtype)
    bias_pointer = contiguous_weight if bias is None else bias.contiguous()

    _bf16_linear_kernel[(triton.cdiv(rows, 32), triton.cdiv(output_features, 128))](
        input_rows,
        contiguous_weight,
        bias_pointer,
        output,
        rows,
        output_features,
        input_features,
        bias is not None,
        32,
        128,
        64,
        num_warps=4,
        num_stages=3,
    )
    return output.reshape(*input.shape[:-1], output_features)

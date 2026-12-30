"""Exact (unfiltered) cut selected-log-probability autograd for CUDA heads."""

from __future__ import annotations

import torch
import torch.distributed as dist


class _CutLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, softcap, vocab_start, group, world_size):
        from areno.accel.kernels.cce import forward_kernel

        n, d = hidden.shape
        v = weight.shape[0]
        lse = torch.empty(n, device=hidden.device, dtype=torch.float32)
        # BF16 also normalizes in FP32. Adding a large maximum to a small
        # log denominator can erase the residual before the gradient cast.
        row_max = torch.empty_like(lse) if hidden.dtype in (torch.float32, torch.bfloat16) else None
        target = torch.zeros_like(lse)
        # Bound the partial reduction workspace independently of sequence length.
        for begin in range(0, n, 1024):
            end = min(begin + 1024, n)
            size = end - begin
            partial = torch.empty(((v + 127) // 128, size), device=hidden.device, dtype=torch.float32)
            tile_max = torch.empty_like(partial) if row_max is not None else None
            forward_kernel[((size + 31) // 32, (v + 127) // 128)](
                hidden[begin:end],
                weight,
                labels[begin:end],
                partial,
                tile_max,
                target[begin:end],
                size,
                v,
                d,
                vocab_start,
                32,
                128,
                64,
                softcap,
                num_stages=1,
            )
            if row_max is None:
                lse[begin:end] = torch.logsumexp(partial, dim=0)
            else:
                maximum = tile_max.amax(dim=0)
                row_max[begin:end] = maximum
                lse[begin:end] = partial.mul_(tile_max.sub_(maximum).exp_()).sum(dim=0)
        if row_max is not None:
            # Until log_(), lse contains sums relative to each rank's maximum.
            if world_size > 1:
                maximum = row_max.clone()
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
                lse.mul_((row_max - maximum).exp())
                dist.all_reduce(lse, op=dist.ReduceOp.SUM, group=group)
                row_max = maximum
            lse.log_()
            if n and world_size == 1 and hidden.dtype == torch.float32 and v >= 16384 and v % 4 == 0:
                from areno.accel.kernels.cce import finish_normalizer, replay_normalizer

                sums = lse.new_empty((min(n, 1024), 32))
                for start in range(0, n, 1024):
                    stop = min(n, start + 1024)
                    blocks = (stop - start + 31) // 32
                    # Spread the 32 x 128 projection over four warps like the
                    # first pass. The explicit lane reduction fixes sum order.
                    replay_normalizer[(blocks, 32)](
                        hidden[start:stop], weight, row_max[start:stop], lse[start:stop], sums,
                        stop - start, v, d, softcap, num_warps=4,
                    )
                    finish_normalizer[(blocks,)](lse[start:stop], sums, stop - start, num_warps=1)
        elif world_size > 1:
            maximum = lse.clone()
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
            sums = (lse - maximum).exp()
            dist.all_reduce(sums, op=dist.ReduceOp.SUM, group=group)
            lse = maximum + sums.log()
        if world_size > 1:
            dist.all_reduce(target, op=dist.ReduceOp.SUM, group=group)
        if row_max is not None:
            target.sub_(row_max)
        ctx.save_for_backward(hidden, weight, labels, lse, row_max)
        ctx.softcap, ctx.vocab_start = softcap, vocab_start
        return target - lse

    @staticmethod
    def backward(ctx, grad_output):
        from areno.accel.kernels.cce import backward_kernel

        hidden, weight, labels, lse, row_max = ctx.saved_tensors
        n, d = hidden.shape
        v = weight.shape[0]
        need_x, need_w = ctx.needs_input_grad[:2]
        # FP32 reductions avoid repeated low-precision rounding across tiles.
        dx = torch.zeros_like(hidden, dtype=torch.float32) if need_x else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
        if n and (need_x or need_w):
            backward_kernel[((n + 31) // 32, (v + 127) // 128)](
                hidden,
                weight,
                labels,
                lse,
                row_max,
                grad_output.contiguous(),
                dx,
                dw,
                n,
                v,
                d,
                ctx.vocab_start,
                32,
                128,
                64,
                ctx.softcap,
                need_x,
                need_w,
                num_stages=1,
            )
        return (
            dx.to(hidden.dtype) if need_x else None,
            dw.to(weight.dtype) if need_w else None,
            None,
            None,
            None,
            None,
            None,
        )


@torch._dynamo.disable
def cut_logprobs(hidden, weight, labels, *, softcap=0.0, vocab_start=0, group=None, world_size=1):
    """Return one log-prob per row; TP input-gradient reduction belongs to the caller.

    Projection and softcap preserve the head's dtype rounding. All vocabulary
    entries contribute; no probability/gradient threshold is applied. CUDA
    atomics can change the final FP32 reduction order between executions.
    """
    if hidden.ndim != 2 or weight.ndim != 2 or labels.shape != hidden.shape[:1]:
        raise ValueError("CCE expects hidden [tokens, hidden], weight [vocab, hidden], labels [tokens]")
    if hidden.shape[1] != weight.shape[1] or not weight.shape[0] or not weight.shape[1]:
        raise ValueError("CCE requires matching nonempty hidden dimensions and a nonempty vocabulary")
    if hidden.device.type != "cuda" or weight.device != hidden.device or labels.device != hidden.device:
        raise ValueError("CCE requires hidden, weight and labels on the same CUDA device")
    if hidden.dtype != weight.dtype or hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("CCE requires matching float32, bfloat16 or float16 hidden and weight")
    if labels.dtype != torch.long:
        raise ValueError("CCE labels must have dtype int64")
    return _CutLogprobs.apply(
        hidden.contiguous(),
        weight.contiguous(),
        labels.contiguous(),
        float(softcap),
        int(vocab_start),
        group,
        int(world_size),
    )

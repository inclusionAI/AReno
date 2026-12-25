"""Selected next-token logprob computation under vocab-parallel TP.

Both training and rollout need to score targets against a vocabulary that is
sharded across TP ranks. A naive implementation would all-gather the full
logits and then call `log_softmax` and `gather`, which is bandwidth-heavy and
recomputes work each rank already did locally. The kernel here instead
reduces only three scalars per position (per-row max, exp-sum, target logit),
so the all-reduce volume scales with the number of positions, not the vocab.

The autograd version saves local logits and row statistics. Backward
recomputes probabilities in chunks without retaining an FP32 probability
matrix for the full shard.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from areno.engine.parallel.context import get_tp_context


def next_token_logprobs(
    logits_shard: torch.Tensor,
    tokens: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute selected next-token logprobs for padded train rows."""

    # For each row, the prediction at position `t` targets `tokens[:, t+1]`.
    # We process in chunks along the time axis to bound peak memory used by
    # the per-chunk all-reduce in `vocab_parallel_selected_logprobs`.
    steps = max(logits_shard.shape[1] - 1, 0)
    selected = torch.empty(logits_shard.shape[0], steps, device=logits_shard.device, dtype=torch.float32)
    for start in range(0, steps, chunk_size):
        end = min(start + chunk_size, steps)
        targets = tokens[:, start + 1 : end + 1]
        local_logits = logits_shard[:, start:end].reshape(-1, logits_shard.shape[-1])
        selected[:, start:end] = vocab_parallel_selected_logprobs(local_logits, targets.reshape(-1)).view_as(targets)
    return selected


def packed_next_token_logprobs(
    logits_shard: torch.Tensor,
    tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute selected next-token logprobs for packed varlen train rows."""

    # Packed layout: `tokens` is a flat sequence of all concatenated rows and
    # `cu_seqlens` marks per-row boundaries. We materialize a flat `positions`
    # tensor pointing at each prediction site and a matching `labels` tensor
    # of the next token, then run the same TP kernel over those.
    flat_tokens = tokens.reshape(-1)
    cu_seqlens = cu_seqlens.to(device=tokens.device, dtype=torch.long)
    # Training packs every row with at least one token, so the number of
    # next-token action sites is total_tokens minus one tail token per row.
    # Keep this as shape arithmetic to avoid a GPU sync from `.item()`.
    action_count = max(flat_tokens.numel() - (cu_seqlens.numel() - 1), 0)
    selected = torch.empty(action_count, device=logits_shard.device, dtype=torch.float32)
    if action_count == 0:
        return selected

    # `positions[k]` is the packed index whose logits predict `labels[k]`.
    # Drop each sequence tail because it has no next-token target.
    positions = torch.arange(flat_tokens.numel(), device=tokens.device)
    keep = torch.ones(flat_tokens.numel(), device=tokens.device, dtype=torch.bool)
    keep[cu_seqlens[1:] - 1] = False
    positions = positions[keep]
    labels = flat_tokens[positions + 1]

    for start in range(0, action_count, chunk_size):
        end = min(start + chunk_size, action_count)
        local_logits = logits_shard[:, positions[start:end]].squeeze(0)
        selected[start:end] = vocab_parallel_selected_logprobs(local_logits, labels[start:end])
    return selected


def packed_next_token_logprobs_from_hidden(
    hidden_states: torch.Tensor,
    tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lm_head,
    *,
    logit_softcap: float | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Score packed tokens while checkpointing the vocabulary projection.

    Long multimodal rows make the ``[tokens, vocab]`` LM-head output several
    gigabytes even in BF16. Checkpoint each position chunk so its logits are
    recomputed during backward instead of retained for the entire loss graph.
    """

    flat_tokens = tokens.reshape(-1)
    cu_seqlens = cu_seqlens.to(device=tokens.device, dtype=torch.long)
    action_count = max(flat_tokens.numel() - (cu_seqlens.numel() - 1), 0)
    selected = torch.empty(action_count, device=hidden_states.device, dtype=torch.float32)
    if action_count == 0:
        return selected

    positions = torch.arange(flat_tokens.numel(), device=tokens.device)
    keep = torch.ones(flat_tokens.numel(), device=tokens.device, dtype=torch.bool)
    keep[cu_seqlens[1:] - 1] = False
    positions = positions[keep]
    labels = flat_tokens[positions + 1]
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    cap = float(logit_softcap or 0.0)

    def score_chunk(chunk_hidden: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
        logits = lm_head(chunk_hidden)
        if cap:
            logits = cap * torch.tanh(logits / cap)
        return vocab_parallel_selected_logprobs(logits, chunk_labels)

    for start in range(0, action_count, chunk_size):
        end = min(start + chunk_size, action_count)
        chunk_hidden = flat_hidden.index_select(0, positions[start:end])
        selected[start:end] = checkpoint(
            score_chunk,
            chunk_hidden,
            labels[start:end],
            use_reentrant=False,
        )
    return selected


def vocab_parallel_selected_logprobs(logits_shard: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Select label logprobs without gathering full vocabulary logits.

    Tensor parallel ranks each hold a vocab shard. This computes the same
    selected log-softmax values as a full-vocab `log_softmax(...).gather(...)`
    by reducing only row maxima, denominator sums, and target logits.
    """

    if logits_shard.numel() == 0:
        return torch.empty(labels.shape, device=logits_shard.device, dtype=torch.float32)
    ctx = get_tp_context()
    vocab_start = ctx.rank * logits_shard.shape[-1]
    # Use the autograd-aware path only when grad is required. Inference and
    # forward-only scoring paths get the cheaper functional implementation.
    if not torch.is_grad_enabled() or not logits_shard.requires_grad:
        return _vocab_parallel_selected_logprobs_forward(logits_shard, labels, vocab_start, ctx.group, ctx.world_size)
    return _VocabParallelSelectedLogprobs.apply(logits_shard, labels, vocab_start, ctx.group, ctx.world_size)


def _vocab_parallel_selected_logprobs_forward(
    logits_shard: torch.Tensor,
    labels: torch.Tensor,
    vocab_start: int,
    group,
    world_size: int,
) -> torch.Tensor:
    return _selected_logprobs_components_forward(logits_shard, labels, vocab_start, group, world_size)


def _selected_logprobs_components_forward(
    logits_shard: torch.Tensor,
    labels: torch.Tensor,
    vocab_start: int,
    group,
    world_size: int,
    *,
    vocab_chunk_size: int | None = None,
) -> torch.Tensor:
    """Score without saving probabilities. An explicit chunk size forces vocabulary tiling."""

    return _selected_logprobs_components(
        logits_shard, labels, vocab_start, group, world_size, vocab_chunk_size=vocab_chunk_size
    )[0]


_VOCAB_CHUNK_SIZE = 8192
_LOCAL_BLOCK_ELEMENTS = 2**22  # 16 MiB in FP32


def _local_log_denom(logits: torch.Tensor, max_indices: torch.Tensor) -> torch.Tensor:
    """Compute the shifted log denominator in bounded batches of complete rows."""
    n, vocab = logits.shape
    # Match the two FP32 temporaries of a vocabulary tile, with a one-row
    # minimum. Never normalize the caller's logits in place.
    budget = min(_LOCAL_BLOCK_ELEMENTS, 2 * n * _VOCAB_CHUNK_SIZE)
    size = min(n, max(1, budget // vocab))
    scratch = torch.empty((size, vocab), device=logits.device, dtype=torch.float32)
    result = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
    for rows, indices, dest in zip(
        logits.split(size), max_indices[:, None].split(size), result.split(size), strict=True
    ):
        block = scratch[: rows.shape[0]]
        block.copy_(rows)
        torch.log_softmax(block, dim=-1, out=block)
        # At an argmax, log_softmax = 0 - log(sum(exp(z - max))).
        torch.gather(block, 1, indices, out=dest)
    return result.squeeze(1).neg_()


def _selected_logprobs_components(
    logits_shard: torch.Tensor,
    labels: torch.Tensor,
    vocab_start: int,
    group,
    world_size: int,
    *,
    vocab_chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Distributed log-softmax over a vocab shard, selecting label probabilities.

    The single-rank matrix path can reduce complete rows in a bounded buffer.
    Otherwise each cross-rank step below is one TP all-reduce:
    1. Row-wise max within this rank, then MAX-reduce to a global per-row max
       used to shift logits for numerical stability.
    2. Compute `exp(logits - global_max)` locally and SUM-reduce row sums to
       get the denominator for the shifted logits.
    3. Each rank fills in target logits only for labels inside its shard,
       SUM-reduce to combine into the full per-row target logit.
    Return the selected log-softmax, maximum, shifted log denominator,
    safe local indices and target ownership mask.
    """
    labels = labels.to(device=logits_shard.device, dtype=torch.long)
    local_vocab = logits_shard.shape[-1]
    local_labels = labels - int(vocab_start)
    local_mask = (local_labels >= 0) & (local_labels < local_vocab)

    maximum, max_indices = logits_shard.max(dim=-1)
    global_max = maximum.float()
    if world_size > 1:
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)

    # Keep the shift separate. Adding a small log normalizer to a large
    # maximum can erase the residual of a high-confidence target.
    # Splitting the exponential sum can change the gradient by more than
    # the residual itself. Use native FP32 row reduction where it fits.
    if world_size == 1 and logits_shard.ndim == 2 and vocab_chunk_size is None and local_vocab <= _LOCAL_BLOCK_ELEMENTS:
        log_denom = _local_log_denom(logits_shard, max_indices)
    else:
        width = _VOCAB_CHUNK_SIZE if vocab_chunk_size is None else vocab_chunk_size
        exp_sum = torch.zeros_like(global_max, dtype=torch.float32)
        for start in range(0, local_vocab, width):
            end = min(start + width, local_vocab)
            exp_sum += torch.exp(logits_shard[..., start:end].float() - global_max.unsqueeze(-1)).sum(dim=-1)
        if world_size > 1:
            dist.all_reduce(exp_sum, op=dist.ReduceOp.SUM, group=group)
        log_denom = exp_sum.log()

    # Off-shard label indices are clamped to a valid local position; the
    # resulting target value is zeroed via `local_mask` so the SUM-reduce
    # picks the correct rank's contribution.
    safe_labels = local_labels.clamp(min=0, max=max(local_vocab - 1, 0))
    target = logits_shard.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1).float()
    target = target.masked_fill(~local_mask, 0.0)
    if world_size > 1:
        dist.all_reduce(target, op=dist.ReduceOp.SUM, group=group)
    return (target - global_max) - log_denom, global_max, log_denom, safe_labels, local_mask


class _VocabParallelSelectedLogprobs(torch.autograd.Function):
    """Autograd function for vocab-parallel selected logprobs.

    Forward computes distributed log-softmax only for target labels. Backward
    returns the local shard gradient equivalent to full-vocab cross entropy,
    avoiding a large all-gather on the training path.
    """

    @staticmethod
    def forward(
        ctx, logits_shard: torch.Tensor, labels: torch.Tensor, vocab_start: int, group, world_size: int
    ) -> torch.Tensor:
        out, maximum, log_denom, safe_labels, local_mask = _selected_logprobs_components(
            logits_shard,
            labels,
            vocab_start,
            group,
            world_size,
        )
        ctx.save_for_backward(logits_shard, maximum, log_denom, out, safe_labels, local_mask)
        ctx.vocab_chunk_size = _VOCAB_CHUNK_SIZE
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Selected log-softmax gradient: `onehot(label) - softmax(logits)`,
        # multiplied by upstream `grad_output`. Recompute softmax in vocabulary
        # chunks so long multimodal rows do not retain a full FP32 probability
        # tensor between forward and backward.
        logits_shard, maximum, log_denom, out, safe_labels, local_mask = ctx.saved_tensors
        grad = torch.empty_like(logits_shard)
        scale = -grad_output.float().unsqueeze(-1)
        local_vocab = logits_shard.shape[-1]
        for start in range(0, local_vocab, ctx.vocab_chunk_size):
            end = min(start + ctx.vocab_chunk_size, local_vocab)
            grad[..., start:end] = (
                torch.exp(logits_shard[..., start:end].float() - maximum.unsqueeze(-1) - log_denom.unsqueeze(-1))
                * scale
            )
        # Rounding -p*g and g separately can zero the target gradient in
        # BF16. Form the residual in FP32 and only overwrite owned labels.
        index = safe_labels.unsqueeze(-1)
        upstream = grad_output.float()
        prob = out.exp()
        # Match native log_softmax backward for non-binary upstream weights.
        # CPU addcmul follows the local vector kernel's multiply-subtract
        # rounding. On CUDA avoid rounding prob * upstream before cancellation.
        if upstream.is_cpu:
            target_grad = torch.addcmul(upstream, upstream, prob, value=-1)
        else:
            target_grad = (1.0 - prob) * upstream
        values = torch.where(local_mask, target_grad.to(grad.dtype), grad.gather(-1, index).squeeze(-1))
        grad.scatter_(-1, index, values.unsqueeze(-1))
        return grad, None, None, None, None

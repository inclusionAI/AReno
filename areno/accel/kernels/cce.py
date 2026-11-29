"""Triton vocabulary projection and log-sum-exp tiles."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["N"])
def project_reduce(
    X,
    W,
    Labels,
    Partial,
    Target,
    Normalizer,
    Upstream,
    Grad,
    N,
    H: tl.constexpr,
    V: tl.constexpr,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
    TILES: tl.constexpr,
    BACKWARD: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 32,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    vocab = START + cols
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(triton.cdiv(H, BK)):
        features = k * BK + ks
        x = tl.load(X + rows[:, None] * H + features[None, :], (rows[:, None] < N) & (features[None, :] < H), 0)
        w = tl.load(W + vocab[None, :] * H + features[:, None], (cols[None, :] < WIDTH) & (features[:, None] < H), 0)
        acc += tl.dot(x, w, input_precision="tf32x3")
    logits = acc.to(X.dtype.element_ty).to(tl.float32)
    labels = tl.load(Labels + rows, rows < N, -1)
    valid = (rows[:, None] < N) & (cols[None, :] < WIDTH)
    if BACKWARD:
        maximum = tl.load(Normalizer + rows * 2, rows < N, 0)
        log_sum = tl.load(Normalizer + rows * 2 + 1, rows < N, 0)
        upstream = tl.load(Upstream + rows, rows < N, 0)
        probability = libdevice.exp((logits - maximum[:, None]) - log_sum[:, None])
        grad = ((labels[:, None] == vocab[None, :]).to(tl.float32) - probability) * upstream[:, None]
        tl.store(Grad + rows[:, None] * WIDTH + cols[None, :], grad, valid)
    else:
        logits = tl.where(cols[None, :] < WIDTH, logits, -float("inf"))
        maximum = tl.max(logits, 1)
        exp_sum = tl.sum(tl.exp(logits - maximum[:, None]), 1)
        offset = (rows * TILES + tl.program_id(1)) * 2
        tl.store(Partial + offset, maximum, rows < N)
        tl.store(Partial + offset + 1, exp_sum, rows < N)
        target = tl.sum(tl.where(labels[:, None] == vocab[None, :], logits, 0), 1)
        owns_label = (labels >= START + tl.program_id(1) * BN) & (
            labels < START + tl.minimum((tl.program_id(1) + 1) * BN, WIDTH)
        )
        tl.store(Target + rows, target, (rows < N) & owns_label)


@triton.jit
def merge_lse(Partial, Target, Normalizer, Out, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    offset = (row * TILES + cols) * 2
    partial = tl.load(Partial + offset, cols < TILES, -float("inf"))
    sums = tl.load(Partial + offset + 1, cols < TILES, 0)
    maximum = tl.max(partial, 0)
    log_sum = tl.log(tl.sum(sums * tl.exp(partial - maximum), 0))
    target = tl.load(Target + row)
    # Keep the shift separate to preserve small high-confidence residuals.
    tl.store(Normalizer + row * 2, maximum)
    tl.store(Normalizer + row * 2 + 1, log_sum)
    tl.store(Out + row, (target - maximum) - log_sum)

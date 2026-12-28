"""Tiled vocabulary projection and selected log-softmax, without logits in DRAM.

No gradient filtering: every vocabulary tile participates in both passes.
FP32 accumulation and projection-dtype rounding match a materialized head.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _scores(
    X,
    W,
    rows,
    cols,
    N: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    CAP: tl.constexpr,
):
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BV), 0, tl.float32)
    for k in range(triton.cdiv(D, BK)):
        dims = k * BK + ks
        x = tl.load(X + rows[:, None] * D + dims[None, :], (rows[:, None] < N) & (dims[None, :] < D), other=0)
        w = tl.load(W + cols[None, :] * D + dims[:, None], (cols[None, :] < V) & (dims[:, None] < D), other=0)
        acc += tl.dot(x, w, input_precision="tf32x3")
    raw = acc.to(X.dtype.element_ty).to(tl.float32)
    tanh = tl.full((BM, BV), 0, tl.float32)
    if CAP > 0:
        scaled = (raw / CAP).to(X.dtype.element_ty).to(tl.float32)
        tanh = libdevice.tanh(scaled).to(X.dtype.element_ty).to(tl.float32)
        raw = (CAP * tanh).to(X.dtype.element_ty).to(tl.float32)
    return raw, tanh


@triton.jit
def forward_kernel(
    X,
    W,
    Labels,
    Partial,
    TileMax,
    Target,
    N: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    START: tl.constexpr,
    BM: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    CAP: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BV + tl.arange(0, BV)
    logits, _ = _scores(X, W, rows, cols, N, V, D, BM, BV, BK, CAP)
    logits = tl.where(cols[None, :] < V, logits, -float("inf"))
    maximum = tl.max(logits, axis=1)
    offsets = tl.program_id(1) * N + rows
    if TileMax is not None:
        tl.store(TileMax + offsets, maximum, rows < N)
        partial = tl.sum(libdevice.exp(logits - maximum[:, None]), axis=1)
    else:
        partial = maximum + tl.log(tl.sum(tl.exp(logits - maximum[:, None]), axis=1))
    tl.store(Partial + offsets, partial, rows < N)
    labels = tl.load(Labels + rows, rows < N, other=-1) - START
    target = tl.sum(tl.where(cols[None, :] == labels[:, None], logits, 0.0), axis=1)
    owns = (labels >= tl.program_id(1) * BV) & (labels < tl.minimum((tl.program_id(1) + 1) * BV, V))
    tl.store(Target + rows, target, (rows < N) & owns)


@triton.jit
def _warp_sum(x):
    # Reduce the high lane bit first, independently of the compiler's layout.
    a, b = tl.split(tl.permute(tl.reshape(x, (32, 2, 16)), (0, 2, 1)))
    c, d = tl.split(tl.permute(tl.reshape(a + b, (32, 2, 8)), (0, 2, 1)))
    e, f = tl.split(tl.permute(tl.reshape(c + d, (32, 2, 4)), (0, 2, 1)))
    g, h = tl.split(tl.permute(tl.reshape(e + f, (32, 2, 2)), (0, 2, 1)))
    i, j = tl.split(g + h)
    return i + j


@triton.jit
def replay_normalizer(X, W, Max, LSE, Sums, N: tl.constexpr, V: tl.constexpr, D: tl.constexpr, CAP: tl.constexpr):
    # Match the wide, aligned CUDA log_softmax reduction (PyTorch 2.9).
    # Each program handles one of 32 groups of 32 lanes. Only blocks
    # containing a near-unit probability need another projection.
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    group = tl.program_id(1)
    log_sum = tl.load(LSE + rows, rows < N, other=float("inf"))
    if tl.min(log_sum, 0) < 0.125:
        maximum = tl.load(Max + rows, rows < N, other=0)
        total = tl.full((32, 32), 0, tl.float32)
        for start in range(0, V // 4096):
            cols = start * 4096 + group * 128 + tl.arange(0, 128)
            logits, _ = _scores(X, W, rows, cols, N, V, D, 32, 128, 64, CAP)
            terms = libdevice.exp(logits - maximum[:, None])
            even, odd = tl.split(tl.reshape(terms, (32, 32, 2, 2)))
            a, c = tl.split(even)
            b, d = tl.split(odd)
            total = (((total + a) + b) + c) + d
        # The final incomplete vector batch is traversed one scalar per lane.
        for start in range(V // 4096 * 4096, V, 1024):
            cols = start + group * 32 + tl.arange(0, 32)
            logits, _ = _scores(X, W, rows, cols, N, V, D, 32, 32, 64, CAP)
            total += tl.where(cols[None, :] < V, libdevice.exp(logits - maximum[:, None]), 0.0)
        tl.store(Sums + rows * 32 + group, _warp_sum(total), rows < N)


@triton.jit
def finish_normalizer(LSE, Sums, N: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    log_sum = tl.load(LSE + rows, rows < N, other=float("inf"))
    if tl.min(log_sum, 0) < 0.125:
        parts = tl.load(Sums + rows[:, None] * 32 + tl.arange(0, 32)[None, :], rows[:, None] < N, other=0.0)
        tl.store(LSE + rows, libdevice.log(_warp_sum(parts)), log_sum < 0.125)


@triton.jit
def backward_kernel(
    X,
    W,
    Labels,
    LSE,
    RowMax,
    Grad,
    DX,
    DW,
    N: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    START: tl.constexpr,
    BM: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    CAP: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BV + tl.arange(0, BV)
    logits, tanh = _scores(X, W, rows, cols, N, V, D, BM, BV, BK, CAP)
    lse = tl.load(LSE + rows, rows < N, other=0)
    grad = tl.load(Grad + rows, rows < N, other=0)
    labels = tl.load(Labels + rows, rows < N, other=-1) - START
    if RowMax is not None:
        maximum = tl.load(RowMax + rows, rows < N, other=0)
        # Approximate exp can lose a significant part of 1 - p near p = 1.
        probs = libdevice.exp((logits - maximum[:, None]) - lse[:, None])
    else:
        probs = tl.exp(logits - lse[:, None])
    target = (cols[None, :] == labels[:, None]).to(tl.float32)
    # Form the residual in FP32 before rounding the gradient for the matmuls.
    dl = ((target - probs) * grad[:, None]).to(X.dtype.element_ty)
    if CAP > 0:
        dl = (dl.to(tl.float32) * CAP).to(X.dtype.element_ty)
        dl = (dl.to(tl.float32) * (1.0 - tanh * tanh)).to(X.dtype.element_ty)
        dl = (dl.to(tl.float32) / CAP).to(X.dtype.element_ty)
    dl = tl.where((rows[:, None] < N) & (cols[None, :] < V), dl, 0.0)
    ks = tl.arange(0, BK)
    for k in range(triton.cdiv(D, BK)):
        dims = k * BK + ks
        if NEED_X:
            w = tl.load(W + cols[:, None] * D + dims[None, :], (cols[:, None] < V) & (dims[None, :] < D), other=0)
            dx = tl.dot(dl, w, input_precision="tf32x3")
            tl.atomic_add(
                DX + rows[:, None] * D + dims[None, :], dx, (rows[:, None] < N) & (dims[None, :] < D), sem="relaxed"
            )
        if NEED_W:
            x = tl.load(X + rows[:, None] * D + dims[None, :], (rows[:, None] < N) & (dims[None, :] < D), other=0)
            dw = tl.dot(tl.trans(dl), x, input_precision="tf32x3")
            tl.atomic_add(
                DW + cols[:, None] * D + dims[None, :], dw, (cols[:, None] < V) & (dims[None, :] < D), sem="relaxed"
            )

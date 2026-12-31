"""CPU contracts for CCE configuration, normalization and packed loss alignment."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from areno.api.trainer_config import PolicyTrainerConfig, TrainerConfig
from areno.engine.config import RuntimeConfig
from areno.engine.runtime.logprobs import packed_cut_logprobs
from tests.helpers import single_tp_context


def test_cce_bf16_centered_tile_reduction():
    from areno.accel.cce import _CutLogprobs

    # Supply the two tiles' local statistics without importing Triton on CPU.
    def summarize(x, w, labels, partial, maxima, target, *args, **kwargs):
        logits = F.linear(x, w).float()
        target.copy_(logits[:, -1])
        for i, tile in enumerate(logits.split(128, dim=1)):
            maxima[i] = tile.amax(dim=1)
            partial[i] = (tile - maxima[i, :, None]).exp().sum(dim=1)

    x = torch.ones(1, 1, dtype=torch.bfloat16)
    w = torch.zeros(129, 1, dtype=x.dtype)
    w[-2, 0], w[-1, 0] = 20, 32
    kernels = SimpleNamespace(forward_kernel={(1, 2): summarize})
    with patch.dict(sys.modules, {"areno.accel.kernels.cce": kernels}):
        got = _CutLogprobs.apply(x, w, torch.tensor([128]), 0.0, 0, None, 1)
    ref = F.linear(x, w).float().log_softmax(-1)[:, -1]
    torch.testing.assert_close(got, ref, atol=1e-7, rtol=1e-5)


def test_cce_fp32_replay_workspace_and_tail():
    from areno.accel.cce import _CutLogprobs

    sizes = []

    def project(x, w, labels, partial, maxima, target, *args, **kwargs):
        maxima.zero_()
        partial.fill_(128)

    def replay(x, w, maximum, lse, sums, n, *args, **kwargs):
        sizes.append((n, sums.shape))
        assert lse.shape == maximum.shape == (n,)
        sums[:n].fill_(512)

    def finish(lse, sums, n, **kwargs):
        lse.copy_(sums[:n].sum(1).log())

    kernels = SimpleNamespace(
        forward_kernel={(32, 128): project, (1, 128): project},
        replay_normalizer={(32, 32): replay, (1, 32): replay},
        finish_normalizer={(32,): finish, (1,): finish},
    )
    x = torch.zeros(1025, 1)
    w = torch.zeros(16384, 1)
    with patch.dict(sys.modules, {"areno.accel.kernels.cce": kernels}):
        got = _CutLogprobs.apply(x, w, torch.zeros(1025, dtype=torch.long), 0.0, 0, None, 1)
    assert sizes == [(1024, (1024, 32)), (1, (1024, 32))]
    torch.testing.assert_close(got, -torch.full_like(got, 16384).log())


def test_cce_default_and_backend_propagation():
    assert RuntimeConfig().cce
    for cls in (TrainerConfig, PolicyTrainerConfig):
        for enabled in (True, False):
            config = cls(
                backend="cuda", algo="gspo", ckpt="dummy", dataset_path="dummy", cce=enabled, world_size=1, tp_size=1
            )
            assert config.backend_config().runtime["cce"] is enabled


@pytest.mark.parametrize("cap", [0.0, 3.0])
def test_cce_packed_boundaries_and_gradient_mask(cap):
    torch.manual_seed(1)
    x = torch.randn(1, 8, 5, requires_grad=True)
    w = torch.randn(11, 5, requires_grad=True)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    cu = torch.tensor([0, 3, 4, 8])
    positions = torch.tensor([0, 1, 4, 5, 6])
    labels = tokens.flatten()[positions + 1]
    logits = F.linear(x[0, positions], w)
    if cap:
        logits = cap * (logits / cap).tanh()
    expected = logits.log_softmax(-1).gather(1, labels[:, None]).flatten()

    def reference(hidden, weight, selected, **kwargs):
        z = F.linear(hidden, weight)
        if kwargs["softcap"]:
            z = kwargs["softcap"] * (z / kwargs["softcap"]).tanh()
        return z.log_softmax(-1).gather(1, selected[:, None]).flatten()

    with (
        patch("areno.accel.cce.cut_logprobs", reference),
        patch("areno.engine.runtime.logprobs.get_tp_context", single_tp_context),
    ):
        actual = packed_cut_logprobs(x, tokens, cu, SimpleNamespace(weight=w, vocab_start=0), logit_softcap=cap)
    torch.testing.assert_close(actual, expected)
    scale = torch.tensor([1.0, 0.0, -0.5, 0.0, 2.0])
    ref = torch.autograd.grad((expected * scale).sum(), (x, w))
    got = torch.autograd.grad((actual * scale).sum(), (x, w))
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b)

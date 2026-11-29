"""CCE opt-in and packed sequence dispatch checks."""

from types import SimpleNamespace

import pytest
import torch

from areno.engine.runtime.logprobs import packed_cce_logprobs
from areno.engine.training import _use_cce


def test_cce_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ARENO_CCE", raising=False)
    assert not _use_cce(None, None, {}, None)


def test_unsupported_cce_falls_back(monkeypatch):
    monkeypatch.setenv("ARENO_CCE", "1")
    worker = SimpleNamespace(config=SimpleNamespace(model=SimpleNamespace(model_type="other")))
    with pytest.warns(UserWarning, match="unsupported"):
        assert not _use_cce(worker, SimpleNamespace(world_size=1), {}, object())


def test_packed_cce_skips_sequence_tails(monkeypatch):
    def score(hidden, weight, labels):
        return hidden[:, 0] + labels

    monkeypatch.setattr("areno.accel.cce.linear_selected_logprobs", score)
    hidden = torch.arange(7, dtype=torch.float32).reshape(1, 7, 1)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    cu = torch.tensor([0, 3, 4, 7], dtype=torch.int32)
    actual = packed_cce_logprobs(hidden, tokens, cu, None)
    torch.testing.assert_close(actual, torch.tensor([2.0, 4.0, 10.0, 12.0]))

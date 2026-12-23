"""Negative controls for the projection audit. No candidate kernel or GPU required."""

import pytest
import torch

from scripts.audit_projection import compare, confidence_case, materialized, random_case, tied_case


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_common_shift_exposes_gradient_error_despite_close_logp(dtype):
    def unstable(x, w, labels):
        logits = (x @ w.T).float()
        return logits.gather(1, labels[:, None]).squeeze(1) - torch.logsumexp(logits, dim=-1)

    centered = confidence_case(0, dtype, "cpu")
    shifted = confidence_case(32, dtype, "cpu")
    assert compare(centered, unstable)["passed"]
    assert compare(shifted, materialized)["passed"]
    error = compare(shifted, unstable)
    assert error["logp_max_abs"] < 1e-5
    assert error["dw_rel_l2"] > 0.1
    assert not error["passed"]


def test_tied_weight_checks_both_gradient_paths():
    def wrong_gradient(x, w, labels):
        return materialized(x, w.detach(), labels)

    case = tied_case(torch.float32, "cpu")
    assert not case.weight.is_contiguous()
    assert compare(case, materialized)["passed"]
    error = compare(case, wrong_gradient)
    assert error["logp_max_abs"] == error["dx_rel_l2"] == 0
    assert error["dw_rel_l2"] > 0.1
    assert not error["passed"]


def test_zero_upstream_and_frozen_head():
    case = random_case((3, 5, 7), torch.float32, "cpu", frozen=True)
    case.upstream.zero_()
    result = compare(case, materialized)
    assert result["passed"]
    assert result["dx_abs_l2"] == 0
    assert result["dx_rel_l2"] is None
    assert "dw_rel_l2" not in result


def test_reject_nonfinite_output():
    case = random_case((3, 5, 7), torch.float32, "cpu")
    with pytest.raises(ValueError, match="Non-finite"):
        compare(case, lambda *args: materialized(*args) * torch.nan)


def test_packed_gradient_drops_each_sequence_tail(monkeypatch):
    from areno.engine.runtime import logprobs
    from tests.helpers import single_tp_context

    monkeypatch.setattr(logprobs, "get_tp_context", single_tp_context)

    # Rows have lengths 1, 3 and 2. No next-token prediction may cross a row boundary.
    tokens = torch.tensor([[5, 6, 2, 4, 1, 0]])
    cu = torch.tensor([0, 1, 4, 6], dtype=torch.int32)
    case = random_case((6, 5, 7), torch.float32, "cpu")
    case.labels = torch.tensor([2, 4, 0])
    case.upstream = torch.tensor([-0.7, 0.0, 0.13])

    def reference(x, w, labels):
        return materialized(x[[1, 2, 4]], w, labels)

    def packed(x, w, labels):
        return logprobs.packed_next_token_logprobs((x @ w.T)[None], tokens, cu, chunk_size=2)

    assert compare(case, packed, reference=reference)["passed"]
    grads = case.evaluate(packed)["dx"]
    assert grads[[0, 2, 3, 5]].count_nonzero() == 0

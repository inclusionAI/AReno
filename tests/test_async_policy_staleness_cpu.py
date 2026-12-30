"""CPU tests for async policy-version staleness admission."""

from __future__ import annotations

import pytest

from areno.api.backend.common import group_rollout_sequences
from areno.api.models import RolloutSequence, TrainSequence
from areno.experimental.async_policy import (
    AsyncTrainBatch,
    StaleBatchError,
    StalenessGuard,
    policy_staleness,
)


def _batch(version: int) -> AsyncTrainBatch:
    return AsyncTrainBatch(batch_id=7, epoch=0, train_sequences=[TrainSequence()], rollout_policy_version=version)


def test_staleness_is_train_version_minus_rollout_version():
    assert policy_staleness(5, 3) == 2


def test_grouped_rollout_results_keep_the_sampling_policy_version():
    results = group_rollout_sequences(
        [RolloutSequence(resp_tokens=[1]), RolloutSequence(resp_tokens=[2])],
        prompt_count=1,
        n_samples=2,
        policy_version=4,
    )

    assert results[0].policy_version == 4


def test_guard_admits_batches_at_the_bound_and_drops_older_batches():
    guard = StalenessGuard(max_staleness=1, stale_policy="drop")

    assert guard.admit(_batch(4), train_policy_version=5)
    assert not guard.admit(_batch(3), train_policy_version=5)
    assert guard.stats() == {"stale_batches": 1, "dropped_batches": 1}


def test_error_policy_reports_batch_and_versions():
    guard = StalenessGuard(max_staleness=0, stale_policy="error")

    with pytest.raises(StaleBatchError, match="batch 7 has policy staleness 1; maximum is 0"):
        guard.admit(_batch(2), train_policy_version=3)
    assert guard.stats() == {"stale_batches": 1, "dropped_batches": 0}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_staleness": -1, "stale_policy": "drop"},
        {"max_staleness": 0, "stale_policy": "ignore"},
    ],
)
def test_guard_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        StalenessGuard(**kwargs)

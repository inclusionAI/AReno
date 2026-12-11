"""Policy-version admission for materialized asynchronous training batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from areno.experimental.async_policy.queue import AsyncTrainBatch

StaleBatchPolicy = Literal["drop", "error"]


class StaleBatchError(RuntimeError):
    """Raised when a stale batch is rejected under the error policy."""


def policy_staleness(train_policy_version: int, rollout_policy_version: int) -> int:
    """Return the number of optimizer versions separating train and rollout."""

    return train_policy_version - rollout_policy_version


@dataclass(slots=True)
class StalenessGuard:
    """Apply one configured staleness policy and count rejected batches."""

    max_staleness: int
    stale_policy: StaleBatchPolicy
    _stale_batches: int = field(default=0, init=False)
    _dropped_batches: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.max_staleness < 0:
            raise ValueError("max_staleness must be non-negative")
        if self.stale_policy not in {"drop", "error"}:
            raise ValueError("stale_policy must be 'drop' or 'error'")

    def admit(self, batch: AsyncTrainBatch, *, train_policy_version: int) -> bool:
        """Return whether the consumer should train this batch."""

        staleness = policy_staleness(train_policy_version, batch.rollout_policy_version)
        if staleness <= self.max_staleness:
            return True
        self._stale_batches += 1
        if self.stale_policy == "drop":
            self._dropped_batches += 1
            return False
        raise StaleBatchError(
            f"batch {batch.batch_id} has policy staleness {staleness}; maximum is {self.max_staleness}"
        )

    def stats(self) -> dict[str, int]:
        """Return cumulative stale and dropped batch counts."""

        return {
            "stale_batches": self._stale_batches,
            "dropped_batches": self._dropped_batches,
        }

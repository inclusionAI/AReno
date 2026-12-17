"""Bounded handoff from rollout materialization to policy training."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

from areno.api.models import TrainSequence


@dataclass(slots=True)
class AsyncTrainBatch:
    """One fully materialized training batch sampled from one policy version."""

    batch_id: int
    epoch: int
    train_sequences: list[TrainSequence]
    rollout_policy_version: int


class QueueClosed(RuntimeError):
    """Raised when no more batches can pass through the queue."""


class AsyncTrainBatchQueue:
    """Bounded FIFO with close and failure propagation for one producer/consumer pair."""

    def __init__(self, capacity: int, timeout_s: float, *, max_batches: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._capacity = capacity
        self._timeout_s = timeout_s
        self._remaining_batches = max_batches
        self._items: deque[AsyncTrainBatch] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._error: BaseException | None = None
        self._put_wait_s = 0.0
        self._get_wait_s = 0.0
        self._discarded = 0

    def wait_for_rollout_slot(self) -> None:
        """Gate sampling on queue space and the remaining training budget."""

        with self._condition:
            self._wait_for_put_slot()

    def put(self, batch: AsyncTrainBatch) -> None:
        """Append a batch; the single producer cannot lose its rollout slot."""

        with self._condition:
            self._wait_for_put_slot(rejected=True)
            self._items.append(batch)
            if self._remaining_batches is not None:
                self._remaining_batches -= 1
            self._condition.notify_all()

    def refund_rollout_slot(self) -> None:
        """Replace a dequeued batch that was dropped instead of trained."""

        with self._condition:
            if self._remaining_batches is not None:
                self._remaining_batches += 1
                self._condition.notify_all()

    def _wait_for_put_slot(self, *, rejected: bool = False) -> None:
        def ready() -> bool:
            return self._closed or (len(self._items) < self._capacity and self._remaining_batches != 0)

        if not ready():
            started = time.monotonic()
            available = self._condition.wait_for(ready, timeout=self._timeout_s)
            self._put_wait_s += time.monotonic() - started
            if not available:
                raise TimeoutError("put timed out")
        self._raise_terminal(rejected=rejected)

    def get(self) -> AsyncTrainBatch:
        """Return the oldest batch, draining queued work after a normal close."""

        with self._condition:
            if not self._items and not self._closed and self._error is None:
                started = time.monotonic()
                ready = self._condition.wait_for(
                    lambda: bool(self._items) or self._closed or self._error is not None,
                    timeout=self._timeout_s,
                )
                self._get_wait_s += time.monotonic() - started
                if not ready:
                    raise TimeoutError("get timed out")
            if self._error is not None:
                raise self._error
            if not self._items:
                raise QueueClosed("queue is closed")
            batch = self._items.popleft()
            self._condition.notify_all()
            return batch

    def close(self, *, discard: bool = False) -> None:
        """Stop producers and optionally discard work that will not be trained."""

        with self._condition:
            self._closed = True
            if discard:
                self._discarded += len(self._items)
                self._items.clear()
            self._condition.notify_all()

    def fail(self, error: BaseException) -> None:
        """Preserve the first worker failure and wake both sides."""

        with self._condition:
            if self._error is None:
                self._error = error
                self._discarded += len(self._items)
                self._items.clear()
            self._closed = True
            self._condition.notify_all()

    def stats(self) -> dict[str, int | float | bool]:
        """Return queue state and cumulative blocking time."""

        with self._condition:
            return {
                "capacity": self._capacity,
                "depth": len(self._items),
                "closed": self._closed,
                "put_wait_s": self._put_wait_s,
                "get_wait_s": self._get_wait_s,
                "discarded": self._discarded,
            }

    def _raise_terminal(self, *, rejected: bool = False) -> None:
        if rejected and (self._error is not None or self._closed):
            self._discarded += 1
        if self._error is not None:
            raise self._error
        if self._closed:
            raise QueueClosed("queue is closed")

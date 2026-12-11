"""Configuration for the experimental asynchronous policy trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from areno.api.trainer_config import PolicyTrainerConfig


@dataclass(slots=True)
class AsyncPolicyTrainerConfig(PolicyTrainerConfig):
    """Single-node CUDA configuration for one rollout producer and one train consumer."""

    queue_capacity: int = 1
    queue_timeout_s: float = 1.0
    shutdown_timeout_s: float = 30.0
    policy_sync_timeout_s: float = 30.0
    max_staleness: int = 1
    stale_policy: Literal["drop", "error"] = "drop"

    def __post_init__(self) -> None:
        PolicyTrainerConfig.__post_init__(self)
        if self.queue_capacity < 1:
            raise ValueError("queue_capacity must be positive")
        if self.queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be positive")
        if self.shutdown_timeout_s <= 0:
            raise ValueError("shutdown_timeout_s must be positive")
        if self.policy_sync_timeout_s <= 0:
            raise ValueError("policy_sync_timeout_s must be positive")
        if self.max_staleness < 0:
            raise ValueError("max_staleness must be non-negative")
        if self.stale_policy not in {"drop", "error"}:
            raise ValueError("stale_policy must be 'drop' or 'error'")
        if self.backend != "cuda":
            raise ValueError("async policy training currently requires backend='cuda'")
        if self.train_devices is None or self.rollout_devices is None:
            raise ValueError("async policy training requires explicit train_devices and rollout_devices")
        if set(self.train_devices) & set(self.rollout_devices):
            raise ValueError("async policy training requires disjoint train_devices and rollout_devices")

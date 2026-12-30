"""Experimental asynchronous policy training primitives."""

from areno.api.algorithms import AlgorithmSpec, get_algorithm, register_algorithm
from areno.experimental.async_policy.config import AsyncPolicyTrainerConfig
from areno.experimental.async_policy.queue import AsyncTrainBatch, AsyncTrainBatchQueue, QueueClosed
from areno.experimental.async_policy.staleness import (
    StaleBatchError,
    StalenessGuard,
    policy_staleness,
)
from areno.experimental.async_policy.trainer import AsyncPolicyTrainer


_grpo = get_algorithm("grpo")
register_algorithm(
    AlgorithmSpec(
        name="async-grpo",
        trainer_cls=AsyncPolicyTrainer,
        default_loss_fn=_grpo.default_loss_fn,
        requires_rollout=True,
        loss_fn_factory=_grpo.loss_fn_factory,
        experimental=True,
        requires_reward=True,
    )
)

__all__ = [
    "AsyncPolicyTrainer",
    "AsyncPolicyTrainerConfig",
    "AsyncTrainBatch",
    "AsyncTrainBatchQueue",
    "QueueClosed",
    "StaleBatchError",
    "StalenessGuard",
    "policy_staleness",
]

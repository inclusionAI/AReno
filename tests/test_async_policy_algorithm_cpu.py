"""CPU registration tests for experimental async GRPO."""

from __future__ import annotations

import functools

from areno.api.algorithms import get_algorithm, list_algorithms
from areno.api.trainer_factory import build_trainer
from areno.api.trainers.policy_only import PolicyOnlyTrainer
from areno.experimental.async_policy import AsyncPolicyTrainer, AsyncPolicyTrainerConfig


def _config() -> AsyncPolicyTrainerConfig:
    return AsyncPolicyTrainerConfig(
        algo="async-grpo",
        ckpt="model",
        dataset_path="data",
        backend="cuda",
        world_size=1,
        tp_size=1,
        train_devices=[0],
        rollout_devices=[1],
        grpo_clip_eps=0.123,
    )


def test_async_grpo_registry_reuses_canonical_grpo_loss_and_materialization():
    stable = get_algorithm("grpo")
    experimental = get_algorithm("async-grpo")

    assert experimental.experimental
    assert experimental.requires_rollout
    assert experimental.default_loss_fn is stable.default_loss_fn
    assert experimental.loss_fn_factory is stable.loss_fn_factory
    assert AsyncPolicyTrainer._materialize_train_batch is PolicyOnlyTrainer._materialize_train_batch

    loss_fn = experimental.make_loss_fn(_config())
    assert isinstance(loss_fn, functools.partial)
    assert loss_fn.func is stable.default_loss_fn
    assert loss_fn.keywords == {"clip_eps": 0.123}


def test_async_grpo_factory_selects_experimental_trainer_without_changing_stable_registry():
    config = _config()
    loss_fn = get_algorithm(config.algo).make_loss_fn(config)

    trainer = build_trainer(config, instance=object(), dataset=[], reward_fn=None, loss_fn=loss_fn)

    assert isinstance(trainer, AsyncPolicyTrainer)
    assert "async-grpo" in list_algorithms()
    assert "async-grpo" not in list_algorithms(include_experimental=False)
    assert get_algorithm("grpo").resolve_trainer_cls() is PolicyOnlyTrainer
    assert get_algorithm("gspo").resolve_trainer_cls() is PolicyOnlyTrainer

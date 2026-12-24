"""CPU lifecycle tests for the experimental asynchronous policy trainer."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from areno.api.models import TrainSequence
from areno.experimental.async_policy.config import AsyncPolicyTrainerConfig
from areno.experimental.async_policy.queue import AsyncTrainBatch, AsyncTrainBatchQueue, QueueClosed
from areno.experimental.async_policy.staleness import StalenessGuard
from areno.experimental.async_policy.trainer import AsyncPolicyTrainer


class _Areno:
    def __init__(self) -> None:
        self.trained: list[int] = []
        self.version = 0
        self.close_calls = 0
        self.events: list[tuple[str, dict]] = []

    def train_policy_version(self) -> int:
        return self.version

    def train(self, rows, loss_fn, *, mini_bs, gradient_accumulation_steps):
        del loss_fn, mini_bs, gradient_accumulation_steps
        self.trained.append(rows[0].tokens[0])
        self.version += 1
        return {"loss": 0.0}

    def close(self) -> None:
        self.close_calls += 1

    def record_agent_event(self, kind, **data) -> None:
        self.events.append((kind, data))


def _config(*, max_steps=None, shutdown_timeout_s=0.1):
    return SimpleNamespace(
        epochs=1,
        batch_size=1,
        max_prompt_tokens=16,
        max_steps=max_steps,
        shutdown_timeout_s=shutdown_timeout_s,
        mini_bs=1,
        gradient_accumulation_steps=None,
        save_path=None,
        save_interval=10,
    )


def _batch(batch_id: int, *, version: int = 0) -> AsyncTrainBatch:
    return AsyncTrainBatch(
        batch_id=batch_id,
        epoch=0,
        train_sequences=[TrainSequence(tokens=[batch_id])],
        rollout_policy_version=version,
    )


def _trainer(*, max_steps=None, shutdown_timeout_s=0.1, trainer_cls=AsyncPolicyTrainer):
    areno = _Areno()
    trainer = trainer_cls(
        _config(max_steps=max_steps, shutdown_timeout_s=shutdown_timeout_s),
        instance=areno,
        dataset=[],
        reward_fn=None,
        loss_fn=lambda *_args: None,
    )
    return trainer, areno


def test_pipeline_drains_normal_producer_completion_without_background_thread():
    class _TwoBatchTrainer(AsyncPolicyTrainer):
        def _produce(self, tokenizer, sampling_params, queue, stop):
            del tokenizer, sampling_params, stop
            queue.put(_batch(0))
            queue.put(_batch(1))

    trainer, areno = _trainer(trainer_cls=_TwoBatchTrainer)
    queue = AsyncTrainBatchQueue(capacity=2, timeout_s=0.1)

    trainer._run_pipeline(None, None, queue, StalenessGuard(2, "drop"))

    assert areno.trained == [0, 1]
    train_events = [data for kind, data in areno.events if kind == "async_stage" and data["stage"] == "train"]
    summary = next(data for kind, data in areno.events if kind == "async_summary")
    assert [event["batch"] for event in train_events] == [0, 1]
    assert summary["reason"] == "data_exhausted"
    assert summary["trained_batches"] == 2
    assert summary["trained_samples"] == 2
    assert summary["trained_tokens"] == 2
    assert not any(thread.name == "areno-async-rollout" for thread in threading.enumerate())


def test_producer_records_rollout_materialization_interval():
    class _RolloutAreno(_Areno):
        def load_prompt_batches(self, dataset, *, batch_size, max_prompt_tokens):
            del dataset, batch_size, max_prompt_tokens
            return [SimpleNamespace()]

    class _RolloutTrainer(AsyncPolicyTrainer):
        async def _run_prompt_rollout(self, sampling_params, prompt_batch):
            del sampling_params, prompt_batch
            return [SimpleNamespace(policy_version=7)]

        def _record_sample_completions(self, *args):
            del args

        def _materialize_train_batch(self, tokenizer, prompt_batch, rollout_results):
            del tokenizer, prompt_batch, rollout_results
            return [TrainSequence(tokens=[1, 2], prompt_len=1, reward=1.0)], [1.0], []

    areno = _RolloutAreno()
    trainer = _RolloutTrainer(
        _config(),
        instance=areno,
        dataset=[],
        reward_fn=None,
        loss_fn=lambda *_args: None,
    )
    queue = AsyncTrainBatchQueue(capacity=1, timeout_s=0.1)

    trainer._produce(None, None, queue, threading.Event())

    event = next(data for kind, data in areno.events if kind == "async_stage")
    assert event["stage"] == "rollout_materialize"
    assert event["policy_version"] == 7
    assert event["samples"] == 1
    assert event["tokens"] == 1
    assert event["reward_mean"] == 1.0
    assert queue.get().rollout_policy_version == 7


@pytest.mark.parametrize("drop_first", [False, True])
def test_pipeline_prefetches_one_batch_without_sampling_past_max_steps(monkeypatch, drop_first):
    trainer, areno = _trainer(max_steps=2)
    sampled: list[int] = []
    first_good_batch = int(drop_first)
    next_rollout = threading.Event()
    final_budget_blocked = threading.Event()

    class _TrackingQueue(AsyncTrainBatchQueue):
        def wait_for_rollout_slot(self):
            try:
                super().wait_for_rollout_slot()
            except TimeoutError:
                if len(sampled) == first_good_batch + 2:
                    final_budget_blocked.set()
                raise

    async def rollout(_params, prompt_batch):
        sampled.append(prompt_batch)
        if prompt_batch == first_good_batch + 1:
            next_rollout.set()
        version = -2 if prompt_batch < first_good_batch else 0
        return [SimpleNamespace(policy_version=version)]

    train = areno.train

    def train_with_overlap_check(*args, **kwargs):
        if not areno.trained:
            assert next_rollout.wait(1.0)
        else:
            assert final_budget_blocked.wait(1.0)
        return train(*args, **kwargs)

    monkeypatch.setattr(areno, "load_prompt_batches", lambda *_args, **_kwargs: range(5), raising=False)
    monkeypatch.setattr(areno, "train", train_with_overlap_check)
    monkeypatch.setattr(trainer, "_run_prompt_rollout", rollout)
    monkeypatch.setattr(trainer, "_record_sample_completions", lambda *_args: None)
    monkeypatch.setattr(
        trainer,
        "_materialize_train_batch",
        lambda _tokenizer, prompt_batch, _rollout: (_batch(prompt_batch).train_sequences, [], []),
    )
    queue = _TrackingQueue(capacity=1, timeout_s=0.01, max_batches=2)

    trainer._run_pipeline(None, None, queue, StalenessGuard(1, "drop"))

    assert sampled == list(range(first_good_batch + 2))
    assert areno.trained == [first_good_batch, first_good_batch + 1]
    assert queue.stats()["discarded"] == 0


def test_max_steps_discards_queued_work_after_completed_optimizer_update():
    trainer, areno = _trainer(max_steps=1)
    queue = AsyncTrainBatchQueue(capacity=3, timeout_s=0.1)
    queue.put(_batch(0))
    queue.put(_batch(1))
    queue.put(_batch(2))
    queue.close()

    trainer._consume(queue, StalenessGuard(2, "drop"), threading.Event(), time.time())

    assert areno.trained == [0]
    assert queue.stats()["discarded"] == 2
    summary = next(data for kind, data in areno.events if kind == "async_summary")
    assert summary["reason"] == "max_steps"


def test_producer_failure_reaches_consumer_as_the_original_error():
    failure = RuntimeError("rollout failed")

    class _FailingProducer(AsyncPolicyTrainer):
        def _produce(self, tokenizer, sampling_params, queue, stop):
            del tokenizer, sampling_params, queue, stop
            raise failure

    trainer, _ = _trainer(trainer_cls=_FailingProducer)

    with pytest.raises(RuntimeError) as raised:
        trainer._run_pipeline(
            None,
            None,
            AsyncTrainBatchQueue(capacity=1, timeout_s=0.1),
            StalenessGuard(1, "drop"),
        )

    assert raised.value is failure


def test_consumer_failure_stops_and_joins_the_producer():
    failure = RuntimeError("train failed")

    class _FailingConsumer(AsyncPolicyTrainer):
        def _produce(self, tokenizer, sampling_params, queue, stop):
            del tokenizer, sampling_params, queue
            stop.wait(1.0)

        def _consume(self, queue, guard, stop, pipeline_started_at_s):
            del queue, guard, stop, pipeline_started_at_s
            raise failure

    trainer, _ = _trainer(trainer_cls=_FailingConsumer)

    with pytest.raises(RuntimeError) as raised:
        trainer._run_pipeline(
            None,
            None,
            AsyncTrainBatchQueue(capacity=1, timeout_s=0.1),
            StalenessGuard(1, "drop"),
        )

    assert raised.value is failure
    assert not any(thread.name == "areno-async-rollout" for thread in threading.enumerate())


def test_shutdown_timeout_closes_backend_and_reaps_the_producer():
    released = threading.Event()

    class _BlockingAreno(_Areno):
        def close(self):
            super().close()
            released.set()

    class _BlockingProducer(AsyncPolicyTrainer):
        def _produce(self, tokenizer, sampling_params, queue, stop):
            del tokenizer, sampling_params, queue, stop
            released.wait(1.0)

        def _consume(self, queue, guard, stop, pipeline_started_at_s):
            del queue, guard, stop, pipeline_started_at_s

    areno = _BlockingAreno()
    trainer = _BlockingProducer(
        _config(shutdown_timeout_s=0.01),
        instance=areno,
        dataset=[],
        reward_fn=None,
        loss_fn=lambda *_args: None,
    )

    with pytest.raises(TimeoutError, match="rollout producer did not stop"):
        trainer._run_pipeline(
            None,
            None,
            AsyncTrainBatchQueue(capacity=1, timeout_s=0.1),
            StalenessGuard(1, "drop"),
        )

    assert areno.close_calls == 1
    assert not any(thread.name == "areno-async-rollout" for thread in threading.enumerate())


def test_partial_initialization_failure_still_closes_backend():
    failure = RuntimeError("initialization failed")

    class _InitFailureAreno(_Areno):
        def init(self):
            raise failure

    areno = _InitFailureAreno()
    trainer = AsyncPolicyTrainer(
        _config(),
        instance=areno,
        dataset=[],
        reward_fn=None,
        loss_fn=lambda *_args: None,
    )

    with pytest.raises(RuntimeError) as raised:
        trainer.fit()

    assert raised.value is failure
    assert areno.close_calls == 1


def test_async_config_requires_disjoint_explicit_cuda_devices():
    config = AsyncPolicyTrainerConfig(
        algo="async-grpo",
        ckpt="model",
        dataset_path="data",
        backend="cuda",
        world_size=1,
        tp_size=1,
        train_devices=[0],
        rollout_devices=[1],
    )
    assert config.queue_capacity == 1
    assert config.policy_sync_timeout_s == 30.0

    with pytest.raises(ValueError, match="disjoint"):
        AsyncPolicyTrainerConfig(
            algo="async-grpo",
            ckpt="model",
            dataset_path="data",
            backend="cuda",
            world_size=1,
            tp_size=1,
            train_devices=[0],
            rollout_devices=[0],
        )

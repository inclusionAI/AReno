from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from areno.api.backend.cuda.backend import CudaBackend
from areno.api.models import SamplingParams, TrainSequence
from areno.engine.policy_sync import PolicyTensorMeta
from areno.engine.protocol import Op


class _Handle:
    def __init__(self, result=None, error: Exception | None = None, *, times_out: bool = False):
        self._result = result
        self._error = error
        self._times_out = times_out

    def result(self, timeout=None):
        if self._times_out:
            assert timeout is not None
            raise TimeoutError("sync timed out")
        if self._error is not None:
            raise self._error
        return self._result


class _Cluster:
    def __init__(self, plan, *, sync_error: Exception | None = None, sync_timeout: bool = False):
        self.plan = plan
        self.sync_error = sync_error
        self.sync_timeout = sync_timeout
        self.calls = []

    def submit(self, op, payload=None):
        self.calls.append((op, payload))
        if op is Op.POLICY_SYNC_PLAN:
            return _Handle([self.plan])
        if self.sync_error is not None:
            return _Handle(error=self.sync_error)
        if self.sync_timeout:
            return _Handle(times_out=True)
        return _Handle(
            [
                {
                    "version": payload.version,
                    "bytes": 16,
                    "tensors": 1,
                    "elapsed_s": 0.01,
                }
            ]
        )


class _Engine:
    def __init__(
        self,
        name,
        plan,
        *,
        sync_error: Exception | None = None,
        sync_timeout: bool = False,
    ):
        self.name = name
        self.cluster = _Cluster(plan, sync_error=sync_error, sync_timeout=sync_timeout)
        self.config = SimpleNamespace(
            dp_size=1,
            tp_size=1,
            model=SimpleNamespace(max_position_embeddings=128, model_type="qwen3"),
            runtime=SimpleNamespace(decision_head=None),
        )
        self.events = []

    def begin_rollout_session(self):
        self.events.append("begin")

    async def begin_rollout_session_async(self):
        self.events.append("begin_async")

    def end_rollout_session(self):
        self.events.append("end")

    async def end_rollout_session_async(self):
        self.events.append("end_async")

    def save_checkpoint(self, path):
        self.events.append(("save", path))
        return path

    def close(self):
        self.events.append("close")


def _backend(
    *,
    train_error: Exception | None = None,
    rollout_error: Exception | None = None,
    rollout_timeout: bool = False,
) -> tuple[CudaBackend, _Engine, _Engine]:
    plan = (PolicyTensorMeta("weight", (4,), "float32", 16),)
    train = _Engine("train", plan, sync_error=train_error)
    rollout = _Engine("rollout", plan, sync_error=rollout_error, sync_timeout=rollout_timeout)
    backend = CudaBackend()
    backend._train_engine = train
    backend._rollout_engine = rollout
    backend._separate_rollout = True
    backend._policy_sync_bucket_bytes = 1024
    return backend, train, rollout


def test_dual_backend_routes_rollout_lifecycle_and_checkpoint() -> None:
    backend, train, rollout = _backend()

    backend.begin_rollout_session(None)
    backend.end_rollout_session(None)
    assert backend.save_checkpoint(None, "checkpoint") == "checkpoint"

    assert rollout.events == ["begin", "end"]
    assert train.events == [("save", "checkpoint")]


def test_policy_sync_runs_once_for_each_new_train_version() -> None:
    backend, train, rollout = _backend()
    backend._train_policy_version = 2

    backend._sync_policy_if_needed()
    backend._sync_policy_if_needed()

    assert backend._rollout_policy_version == 2
    assert [op for op, _ in train.cluster.calls] == [Op.POLICY_SYNC_PLAN, Op.POLICY_SYNC_PUBLISH]
    assert [op for op, _ in rollout.cluster.calls] == [Op.POLICY_SYNC_PLAN, Op.POLICY_SYNC_RECEIVE]
    assert backend._pending_policy_sync_metrics["policy_sync_transfer_time_s"] == pytest.approx(0.01)
    assert backend._pending_policy_sync_metrics["policy_sync_bytes"] == 16.0
    assert backend._pending_policy_sync_metrics["policy_sync_tensors"] == 1.0
    assert backend._pending_policy_sync_metrics["policy_sync_throughput_gbps"] == pytest.approx(0.0000128)
    assert 0.0 < backend._pending_policy_sync_metrics["policy_sync_plan_time_s"]
    assert backend._pending_policy_sync_metrics["policy_sync_time_s"] > 0.0
    assert backend._pending_policy_sync_metrics["policy_sync_source_version"] == 2.0
    assert backend._pending_policy_sync_metrics["policy_sync_destination_version"] == 2.0
    assert (
        backend._pending_policy_sync_metrics["policy_sync_finished_at_s"]
        >= backend._pending_policy_sync_metrics["policy_sync_started_at_s"]
    )


def test_policy_receive_failure_does_not_advance_rollout_version(caplog) -> None:
    backend, _, _ = _backend(rollout_error=RuntimeError("receive failed"))
    backend._train_policy_version = 1

    with pytest.raises(RuntimeError, match="receive failed"):
        backend._sync_policy_if_needed()

    assert backend._rollout_policy_version == 0
    assert "failure_reason=RuntimeError: receive failed" in caplog.text


def test_policy_publish_failure_does_not_advance_rollout_version(caplog) -> None:
    backend, _, _ = _backend(train_error=RuntimeError("publish failed"))
    backend._train_policy_version = 1

    with pytest.raises(RuntimeError, match="publish failed"):
        backend._sync_policy_if_needed()

    assert backend._rollout_policy_version == 0
    assert "failure_reason=RuntimeError: publish failed" in caplog.text


def test_policy_sync_timeout_does_not_advance_rollout_version(caplog) -> None:
    backend, _, _ = _backend(rollout_timeout=True)
    backend._train_policy_version = 1
    backend.enable_async_overlap(policy_sync_timeout_s=0.01)

    with pytest.raises(TimeoutError, match="sync timed out"):
        backend._sync_policy_if_needed()

    assert backend._rollout_policy_version == 0
    assert "failure_reason=TimeoutError: sync timed out" in caplog.text


def test_optimizer_step_and_policy_sync_are_mutually_exclusive() -> None:
    backend, train, rollout = _backend()
    backend._train_policy_version = 1
    backend.enable_async_overlap(policy_sync_timeout_s=1.0)
    step_started = threading.Event()
    sync_started = threading.Event()
    release_step = threading.Event()
    errors: list[BaseException] = []

    def step(packs, *, gradient_accumulation_steps):
        del packs, gradient_accumulation_steps
        step_started.set()
        assert release_step.wait(1.0)
        return [SimpleNamespace(stepped=True, adapter_version=None, loss=0.0, metrics={})]

    train.step = step

    def run_train() -> None:
        try:
            backend.train(
                SimpleNamespace(global_step=0),
                [TrainSequence(tokens=[1, 2], logprobs=[0.0, 0.0], prompt_len=1, scalar_advantage=0.0)],
                lambda *_args: None,
                mini_bs=1,
            )
        except BaseException as error:
            errors.append(error)

    def run_sync() -> None:
        try:
            sync_started.set()
            backend._sync_policy_if_needed()
        except BaseException as error:
            errors.append(error)

    training = threading.Thread(target=run_train)
    sync = threading.Thread(target=run_sync)
    training.start()
    assert step_started.wait(1.0)
    sync.start()
    assert sync_started.wait(1.0)
    assert sync.is_alive()
    assert rollout.cluster.calls == []
    release_step.set()
    training.join(1.0)
    sync.join(1.0)

    assert not errors
    assert not training.is_alive()
    assert not sync.is_alive()
    assert backend._train_policy_version == 2
    assert backend._rollout_policy_version == 2


def test_rollout_result_carries_version_used_at_sampling_start(monkeypatch) -> None:
    backend, _, rollout = _backend()
    backend._rollout_session_active = True
    backend._rollout_policy_version = 3

    class _Logprobs:
        def __getitem__(self, key):
            return self

        def tolist(self):
            return [-0.5]

    def generate_rollout(*args, **kwargs):
        backend._rollout_policy_version = 4
        return SimpleNamespace(
            response_ids=[[11]],
            logprobs=_Logprobs(),
            routed_experts=None,
            adapter_version=None,
        )

    rollout.generate_rollout = generate_rollout
    monkeypatch.setattr(
        "areno.api.backend.cuda.backend.rollout_options",
        lambda ctx, params: {
            "max_running_prompts": 1,
            "max_prompt_len": 8,
            "eos_token_id": (2,),
            "decode_progress_interval_s": None,
            "sampling_params": object(),
        },
    )

    results = backend.rollout_batch(None, [[1]], 1, SamplingParams(max_new_tokens=1))

    assert results[0].policy_version == 3


def test_policy_plan_mismatch_fails_before_collectives(caplog) -> None:
    backend, train, rollout = _backend()
    rollout.cluster.plan = (PolicyTensorMeta("other", (4,), "float32", 16),)
    backend._train_policy_version = 1

    with pytest.raises(RuntimeError, match="layouts do not match"):
        backend._sync_policy_if_needed()

    assert [op for op, _ in train.cluster.calls] == [Op.POLICY_SYNC_PLAN]
    assert [op for op, _ in rollout.cluster.calls] == [Op.POLICY_SYNC_PLAN]
    assert backend._rollout_policy_version == 0
    assert "failure_reason=RuntimeError: train and rollout policy synchronization layouts do not match" in caplog.text


def test_close_releases_both_engines() -> None:
    backend, train, rollout = _backend()

    backend.close()

    assert rollout.events == ["close"]
    assert train.events == ["close"]

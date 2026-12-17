from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

import areno.engine.inference as inference_mod
import areno.engine.worker as worker_mod
from areno.engine.api import ArenoEngine, _merge_async_dp_rollouts
from areno.engine.config import ModelConfig
from areno.engine.data import SamplingParams
from areno.engine.data.rollout_state import InferenceBatchState
from areno.engine.inference import InferCacheSpec, InferenceManager
from areno.engine.protocol import Command, Op, RolloutPayload
from areno.engine.runtime.rollout import _build_rollout_from_rows
from tests.helpers import PatchedContext


class _FakeInferenceManager(InferenceManager):
    """CPU-only manager that exercises rollout scheduling without a model."""

    def __init__(self):
        super().__init__(SimpleNamespace())
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            runtime=SimpleNamespace(speculative_draft_tokens=0), model=SimpleNamespace(vocab_size=8)
        )
        self.prefill_only_chunks = 0
        self.ops = []

    def _infer_next_token_tensor(self, payload):
        count = int(payload.sample_indices.numel())
        self.ops.append(("sample_prefill", count))
        return torch.ones(count, dtype=torch.long), torch.zeros(count, dtype=torch.float32)

    def _run_prefill_payload(self, payload):
        assert int(payload.sample_indices.numel()) == 0
        self.prefill_only_chunks += 1
        self.ops.append(("prefill_chunk", int(payload.input_ids.numel())))

    def _infer_decode_next_token_tensor(
        self,
        next_tokens,
        position_ids,
        cache_seqlens,
        block_table,
        recurrent_slots,
        active_count,
        sampling_params,
        sample_generator,
        *,
        sample_step,
        eos_token_id,
    ):
        del (
            position_ids,
            cache_seqlens,
            block_table,
            recurrent_slots,
            active_count,
            sampling_params,
            sample_generator,
            eos_token_id,
        )
        self.ops.append(("decode", int(next_tokens.numel())))
        return next_tokens + 1, torch.zeros_like(next_tokens, dtype=torch.float32) - float(sample_step)


@pytest.mark.parametrize("preselect", [False, True])
def test_prefill_head_selection_reaches_sampling_and_cache_only_paths(preselect):
    class Model:
        supports_prefill_logits_indices = preselect

        def __call__(self, input_ids, **kwargs):
            if kwargs.get("defer_lm_head"):
                assert preselect
                return SimpleNamespace(logits_shard=None)
            logits = torch.nn.functional.one_hot(input_ids, num_classes=8).float()
            if preselect:
                logits = logits[:, kwargs["logits_indices"]]
            return SimpleNamespace(logits_shard=logits)

    worker = SimpleNamespace(
        model=Model(),
        device=torch.device("cpu"),
        config=SimpleNamespace(
            runtime=SimpleNamespace(rollout_routing_replay=False), model=SimpleNamespace(vocab_size=8), tp_size=1
        ),
    )
    manager = InferenceManager(worker)
    payload = SimpleNamespace(
        input_ids=torch.tensor([1, 3, 6, 2]),
        position_ids=torch.arange(4),
        raw={},
        next_input_ids=None,
        infer_meta=SimpleNamespace(captured_routing=None),
        sample_indices=torch.tensor([1, 3]),
        sampling_params=SamplingParams(temperature=0.0),
        return_logprobs=True,
        eos_token_id=None,
        sample_step=0,
    )
    tokens, logprobs = manager._infer_next_token_tensor(payload)
    assert tokens.tolist() == [3, 2]
    assert torch.isfinite(logprobs).all()
    payload.sample_indices = torch.empty(0, dtype=torch.long)
    manager._run_prefill_payload(payload)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_long_prompt_prefill_is_bounded_without_shortening_rows(asynchronous):
    """Keep long-context activations bounded while consuming every prompt token."""

    class Manager(_FakeInferenceManager):
        def __init__(self):
            super().__init__()
            self.widths = []

        def _run_prefill_payload(self, payload):
            self.widths.append(payload.input_ids.numel())
            return super()._run_prefill_payload(payload)

        def _infer_next_token_tensor(self, payload):
            self.widths.append(payload.input_ids.numel())
            return super()._infer_next_token_tensor(payload)

    manager = Manager()
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    class Cluster:
        def call(self, op, payload):
            assert op is Op.INFER_ROLLOUT
            assert payload.max_running_seqs == 4
            state = InferenceBatchState(
                payload.prompts_by_dp[0],
                payload.max_new_tokens,
                max_running_seqs=payload.max_running_seqs,
                max_cache_len=payload.max_cache_len,
                max_prefill_tokens=payload.max_prefill_tokens,
                kv_block_size=payload.block_size,
                num_cache_blocks=payload.num_blocks,
            )
            with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
                manager._generate_rollout_tokens_no_sync(state, SamplingParams(), None, prompt_indices=[0, 1, 2, 3])
            return [state.to_rollout()]

        async def call_async(self, op, payload, **kwargs):
            return self.call(op, payload)

    engine = object.__new__(ArenoEngine)
    engine.cluster = Cluster()
    engine.config = SimpleNamespace(
        model=ModelConfig(), tp_size=1, dp_size=1, runtime=SimpleNamespace(kv_block_size=256)
    )
    prompts = [[index] * 32769 for index in range(4)]
    kwargs = dict(max_new_tokens=1, max_running_prompts=4)
    result = (
        asyncio.run(engine._generate_rollout_async_once(prompts, **kwargs))
        if asynchronous
        else engine.generate_rollout(prompts, **kwargs)
    )
    assert result.prompt_ids == prompts
    assert result.response_ids == [[1]] * 4
    assert manager.prefill_only_chunks > 0
    assert sum(manager.widths) == sum(map(len, prompts))
    assert max(manager.widths) <= 8192


def test_drop_rollout_state_is_deferred_until_agentic_session_end():
    worker = object.__new__(worker_mod.ArenoWorker)
    worker.config = SimpleNamespace(
        role="rollout",
        runtime=SimpleNamespace(keep_rollout_state=False),
    )
    worker.device = torch.device("cpu")
    worker._rollout_session_active = False
    worker._rollout_session_infer_weights_ready = False
    events = []
    worker._prepare_actor_onloaded = lambda: events.append("prepare")
    worker._drop_rollout_hbm = lambda: events.append("drop")

    worker.rollout_session_begin(None)
    assert worker._rollout_session_active
    assert not worker._can_reuse_rollout_session_infer_weights()
    assert events == ["prepare"]

    worker._mark_rollout_session_infer_weights_ready()
    assert worker._can_reuse_rollout_session_infer_weights()

    # InferenceManager's per-call finally guard must retain state between
    # agentic turns while the explicit rollout session is active.
    assert not worker._should_drop_rollout_hbm_after_infer()
    assert events == ["prepare"]

    worker.rollout_session_end(None)
    assert not worker._rollout_session_active
    assert not worker._can_reuse_rollout_session_infer_weights()
    assert events == ["prepare", "drop"]

    assert worker._should_drop_rollout_hbm_after_infer()


def test_drop_rollout_state_discards_cache_storage_and_invalidates_reuse():
    """CPU cache copies still consume unified RAM after rollout has ended."""

    model = SimpleNamespace(cache=torch.ones(1024), clear_infer_weights=lambda: None)
    copies = []

    def offload():
        copies.append(model.cache.numel())
        model.cache = model.cache.clone()

    def clear():
        model.cache = torch.empty(0)

    model.offload_kv_caches = offload
    model.clear_kv_caches = clear
    worker = object.__new__(worker_mod.ArenoWorker)
    worker.model = model
    worker.device = torch.device("cpu")
    worker._infer_cache_spec = (4, 8, 4, 16, 4)
    worker._train_state_ready = True
    worker._release_decode_graphs = lambda: None

    worker._drop_rollout_hbm()

    assert model.cache.numel() == 0
    assert copies == []
    assert worker._infer_cache_spec is None
    assert not worker._train_state_ready


def test_infer_cache_reuse_skips_weight_conversion_within_agentic_session():
    calls = []
    model = SimpleNamespace(
        onload_kv_caches=lambda device: calls.append(("onload_kv", device.type)),
        reset_kv_caches=lambda: calls.append(("reset_kv",)),
        allocate_kv_caches=lambda blocks, block_size, device: (
            calls.append(("allocate_kv", blocks, block_size, device.type)) or []
        ),
        set_kv_caches=lambda caches, num_slots: calls.append(("set_kv", len(caches), num_slots)),
        onload_train_weights=lambda device: calls.append(("onload_weights", device.type)),
        prepare_infer_weights=lambda: calls.append(("prepare_weights",)),
        offload_train_weights=lambda: calls.append(("offload_weights",)),
    )
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        model=model,
        config=SimpleNamespace(runtime=SimpleNamespace(speculative_draft_tokens=0, kv_cache_dtype="auto")),
        _infer_cache_spec=(4, 8, 4, 16, 4),
        _infer_batch_size=4,
        _infer_cache_blocks=9,
        _max_cache_len=16,
        _max_blocks_per_seq=4,
        _train_state_ready=False,
        _decode_graphs={},
        _verify_graphs={},
        _draft_graphs={},
        _decode_graph_skipped_buckets=set(),
        _decode_graph_init_attempted=False,
        _prepare_actor_onloaded=lambda: calls.append(("prepare_actor",)),
        _can_reuse_rollout_session_infer_weights=lambda: True,
        _mark_rollout_session_infer_weights_ready=lambda: calls.append(("mark_ready",)),
    )
    manager = InferenceManager(worker)

    manager._init_infer_cache(
        InferCacheSpec(max_running_seqs=4, num_blocks=8, block_size=4, max_cache_len=16, max_blocks_per_seq=4)
    )

    assert calls == [("prepare_actor",), ("onload_kv", "cpu"), ("reset_kv",)]

    calls.clear()
    manager._init_infer_cache(
        InferCacheSpec(max_running_seqs=4, num_blocks=12, block_size=4, max_cache_len=20, max_blocks_per_seq=5)
    )

    assert calls == [
        ("prepare_actor",),
        ("allocate_kv", 13, 4, "cpu"),
        ("set_kv", 0, 5),
    ]


def test_no_sync_rollout_continues_pending_prompts_beyond_running_slots():
    """A single rollout call should drain pending rows while respecting slot limits."""

    manager = _FakeInferenceManager()
    state = InferenceBatchState(
        prompts=[[10], [11], [12], [13]],
        max_new_tokens=3,
        max_running_seqs=2,
        max_cache_len=8,
        max_prefill_tokens=8,
        kv_block_size=4,
        num_cache_blocks=4,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=[0, 1, 2, 3],
        )

    assert state.generated == [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]]
    assert state.finish_reason == ["length", "length", "length", "length"]


def test_no_sync_rollout_drains_pending_prompts_when_first_token_hits_length_cap():
    """Rows with max_new_tokens=1 should finish during prefill and free slots."""

    manager = _FakeInferenceManager()
    state = InferenceBatchState(
        prompts=[[10], [11], [12], [13]],
        max_new_tokens=1,
        max_running_seqs=2,
        max_cache_len=4,
        max_prefill_tokens=8,
        kv_block_size=4,
        num_cache_blocks=2,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=[0, 1, 2, 3],
        )

    assert state.generated == [[1], [1], [1], [1]]
    assert state.finish_reason == ["length", "length", "length", "length"]


def test_chunked_prefill_runs_intermediate_chunks_without_sampling():
    """Long prompts should fill paged KV in chunks and only sample on final chunk."""

    manager = _FakeInferenceManager()
    state = InferenceBatchState(
        prompts=[[10, 11, 12, 13, 14]],
        max_new_tokens=1,
        max_running_seqs=1,
        max_cache_len=8,
        max_prefill_tokens=2,
        kv_block_size=4,
        num_cache_blocks=2,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=[0],
        )

    assert manager.prefill_only_chunks == 2
    assert state.generated == [[1]]
    assert state.finish_reason == ["length"]


def test_cached_generation_reprefills_at_model_declared_cache_boundary():
    """The generic scheduler replaces a stale cache with a full prefill before decode."""

    class RePrefillManager(_FakeInferenceManager):
        def __init__(self):
            super().__init__()
            self.reprefill_payload = None

        def _infer_next_token_tensor(self, payload):
            if int(payload.input_ids.numel()) == 33:
                self.reprefill_payload = payload
            return super()._infer_next_token_tensor(payload)

    manager = RePrefillManager()
    manager.worker.model = SimpleNamespace(cache_reprefill_required=lambda lengths: lengths.eq(32))
    state = InferenceBatchState(
        prompts=[list(range(32))],
        max_new_tokens=2,
        max_running_seqs=1,
        max_cache_len=40,
        max_prefill_tokens=64,
        kv_block_size=8,
        num_cache_blocks=5,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=[0],
        )

    assert state.generated == [[1, 1]]
    assert manager.reprefill_payload is not None
    assert manager.reprefill_payload.input_ids.tolist() == [*range(32), 1]
    assert manager.ops == [("sample_prefill", 1), ("sample_prefill", 1)]


def test_prefill_reserves_prompt_blocks_without_max_new_token_overreservation():
    """Paged KV should grow for decode instead of reserving full response length upfront."""

    state = InferenceBatchState(
        prompts=[[1, 2]],
        max_new_tokens=100,
        max_running_seqs=1,
        max_cache_len=128,
        max_prefill_tokens=8,
        kv_block_size=4,
        num_cache_blocks=2,
    )

    payload = state.build_prefill_payload()

    assert payload is not None
    assert state._seq_to_blocks == {0: [0]}
    assert state._free_blocks == [1]
    state.ensure_decode_blocks([0], [4])
    assert state._seq_to_blocks == {0: [0, 1]}


def test_finished_row_resets_and_reuses_recurrent_slot():
    """Dense recurrent slots must be cleared before a later request reuses them."""

    class ModelStub:
        def __init__(self):
            self.reset_slots = []

        def reset_recurrent_cache_slots(self, slots):
            self.reset_slots.append(slots.tolist())

    manager = _FakeInferenceManager()
    manager.worker.model = ModelStub()
    state = InferenceBatchState(
        prompts=[[10], [20]],
        max_new_tokens=1,
        max_running_seqs=1,
        max_cache_len=4,
        kv_block_size=4,
        num_cache_blocks=1,
    )

    first = state.build_prefill_payload()
    assert first is not None
    assert first["recurrent_slots"].tolist() == [0]

    manager._free_rollout_rows(state, torch.tensor([0], dtype=torch.long))
    second = state.build_prefill_payload()

    assert manager.worker.model.reset_slots == [[0]]
    assert second is not None
    assert second["recurrent_slots"].tolist() == [0]


def test_chunked_prefill_interleaves_with_active_decode():
    """A pending long prompt should not run all prefill chunks before active rows decode."""

    manager = _FakeInferenceManager()
    state = InferenceBatchState(
        prompts=[[10], [20, 21, 22, 23, 24]],
        max_new_tokens=3,
        max_running_seqs=2,
        max_cache_len=8,
        max_prefill_tokens=2,
        kv_block_size=4,
        num_cache_blocks=4,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=[0, 1],
        )

    assert manager.ops[:4] == [("sample_prefill", 1), ("decode", 1), ("prefill_chunk", 2), ("decode", 1)]


def test_async_single_request_payload_uses_configured_local_capacity():
    """Serve singletons should still allocate local capacity for dynamic refill."""

    class ClusterStub:
        def __init__(self):
            self.payload = None

        async def call_async(self, op, payload, **kwargs):
            del kwargs
            self.payload = payload
            assert op is Op.INFER_ROLLOUT
            output = _build_rollout_from_rows(
                [[1]],
                [[2]],
                ["stop"],
                [torch.tensor([-0.1], dtype=torch.float32)],
                metrics=None,
            )
            return [output, None]

    cluster = ClusterStub()
    engine = object.__new__(ArenoEngine)
    engine.cluster = cluster
    engine.config = SimpleNamespace(
        model=ModelConfig(), tp_size=1, dp_size=2, runtime=SimpleNamespace(kv_block_size=16)
    )

    result = asyncio.run(
        engine._generate_rollout_async_once(
            [[1]],
            max_new_tokens=16,
            max_running_prompts=32,
            eos_token_id=None,
            sampling_params=SamplingParams(),
        )
    )

    assert result.response_ids == [[2]]
    assert cluster.payload.max_running_seqs == 16


def test_async_rollout_submits_rows_beyond_running_capacity_as_worker_pending():
    """One RL batch should not become serial coordinator-side chunks."""

    class ClusterStub:
        def __init__(self):
            self.payloads = []

        async def call_async(self, op, payload, **kwargs):
            del kwargs
            self.payloads.append(payload)
            assert op is Op.INFER_ROLLOUT
            prompts = payload.prompts_by_dp[0]
            return [
                _build_rollout_from_rows(
                    prompts,
                    [[prompt[0] + 10] for prompt in prompts],
                    ["stop"] * len(prompts),
                    [torch.tensor([-0.1], dtype=torch.float32) for _ in prompts],
                    metrics=None,
                )
            ]

    cluster = ClusterStub()
    engine = object.__new__(ArenoEngine)
    engine.cluster = cluster
    engine.config = SimpleNamespace(
        model=ModelConfig(), tp_size=1, dp_size=1, runtime=SimpleNamespace(kv_block_size=16)
    )

    result = asyncio.run(
        engine._generate_rollout_async_once(
            [[1], [2], [3], [4]],
            max_new_tokens=16,
            max_running_prompts=2,
            eos_token_id=None,
            sampling_params=SamplingParams(),
        )
    )

    assert len(cluster.payloads) == 1
    assert cluster.payloads[0].prompts_by_dp == [[[1], [2], [3], [4]]]
    assert cluster.payloads[0].max_running_seqs == 2
    assert result.response_ids == [[11], [12], [13], [14]]


def test_blocking_rollout_submits_rows_beyond_running_capacity_as_worker_pending():
    """The blocking API should use the same bounded worker-side pending queue."""

    class ClusterStub:
        def __init__(self):
            self.payloads = []

        def call(self, op, payload):
            self.payloads.append(payload)
            assert op is Op.INFER_ROLLOUT
            prompts = payload.prompts_by_dp[0]
            return [
                _build_rollout_from_rows(
                    prompts,
                    [[prompt[0] + 10] for prompt in prompts],
                    ["stop"] * len(prompts),
                    [torch.tensor([-0.1], dtype=torch.float32) for _ in prompts],
                    metrics=None,
                )
            ]

    cluster = ClusterStub()
    engine = object.__new__(ArenoEngine)
    engine.cluster = cluster
    engine.config = SimpleNamespace(
        model=ModelConfig(), tp_size=1, dp_size=1, runtime=SimpleNamespace(kv_block_size=16)
    )

    result = engine.generate_rollout(
        [[1], [2], [3], [4]],
        max_new_tokens=16,
        max_running_prompts=2,
        eos_token_id=None,
        sampling_params=SamplingParams(),
    )

    assert len(cluster.payloads) == 1
    assert cluster.payloads[0].prompts_by_dp == [[[1], [2], [3], [4]]]
    assert cluster.payloads[0].max_running_seqs == 2
    assert result.response_ids == [[11], [12], [13], [14]]


def test_blocking_rollout_sizes_each_rows_kv_budget():
    class Cluster:
        def call(self, op, payload):
            assert payload.max_running_seqs == 128
            assert payload.max_blocks_per_seq == 4
            assert payload.num_blocks == 64 * (1 + 4)
            prompts = payload.prompts_by_dp[0]
            return [
                _build_rollout_from_rows(
                    prompts, [[1]] * 128, ["stop"] * 128, [torch.tensor([-0.1])] * 128, metrics=None
                )
            ]

    engine = object.__new__(ArenoEngine)
    engine.cluster = Cluster()
    engine.config = SimpleNamespace(
        model=ModelConfig(), tp_size=1, dp_size=1, runtime=SimpleNamespace(kv_block_size=16)
    )
    engine.generate_rollout([[1], [2] * 42] * 64, max_new_tokens=8, max_running_prompts=128)


def test_async_single_prompt_requests_round_robin_across_dp_ranks():
    """Independent serve requests should not all land on DP rank 0."""

    class ClusterStub:
        def __init__(self):
            self.payloads = []

        async def call_async(self, op, payload, **kwargs):
            del kwargs
            self.payloads.append(payload)
            assert op is Op.INFER_ROLLOUT
            owner = next(rank for rank, rows in enumerate(payload.prompts_by_dp) if rows)
            outputs = [worker_mod._empty_rollout() for _ in range(4)]
            outputs[owner] = _build_rollout_from_rows(
                [[owner]],
                [[owner + 10]],
                ["stop"],
                [torch.tensor([-0.1], dtype=torch.float32)],
                metrics=None,
            )
            return outputs

    cluster = ClusterStub()
    engine = object.__new__(ArenoEngine)
    engine.cluster = cluster
    engine.config = SimpleNamespace(
        model=ModelConfig(), tp_size=1, dp_size=4, runtime=SimpleNamespace(kv_block_size=16)
    )

    async def run_requests():
        return [
            await engine._generate_rollout_async_once(
                [[request_idx]],
                max_new_tokens=16,
                max_running_prompts=32,
                eos_token_id=None,
                sampling_params=SamplingParams(),
            )
            for request_idx in range(4)
        ]

    outputs = asyncio.run(run_requests())

    assert [[len(rows) for rows in payload.prompts_by_dp] for payload in cluster.payloads] == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    assert [output.response_ids for output in outputs] == [[[10]], [[11]], [[12]], [[13]]]


def test_decode_progress_log_is_worker_aggregated(monkeypatch):
    """Concurrent batch progress should be throttled per worker."""

    manager = _FakeInferenceManager()
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)
    messages = []
    monkeypatch.setattr(inference_mod.logger, "info", lambda msg, *args: messages.append(msg % args))

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx):
        manager._record_decode_progress(
            enabled=True,
            interval_s=0.0,
            rollout_key=1,
            active_count=4,
            token_delta=4,
        )
        manager._record_decode_progress(
            enabled=True,
            interval_s=60.0,
            rollout_key=2,
            active_count=6,
            token_delta=6,
        )

    assert len(messages) == 1
    assert "active=10" in messages[0]
    assert "cuda_graph=False" in messages[0]
    assert "step=" not in messages[0]
    assert "window_tokens=" not in messages[0]
    assert "cache_tokens=" not in messages[0]


def test_decode_progress_window_does_not_start_before_decode_tokens(monkeypatch):
    """Prefill/admission bookkeeping should not dilute decode token/s."""

    manager = _FakeInferenceManager()
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)
    monkeypatch.setattr(inference_mod.logger, "info", lambda *args: None)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx):
        manager._record_decode_progress(
            enabled=True,
            interval_s=10.0,
            rollout_key=1,
            active_count=0,
            token_delta=0,
        )

    assert manager._decode_progress_next_time == 0.0


def test_worker_early_finished_rows_build_per_request_rollout():
    """A finished row can be converted to its request output before the batch ends."""

    generated = torch.tensor([[10, 11, 0], [20, 21, 22]], dtype=torch.long)
    logprobs = torch.tensor([[-0.1, -0.2, 0.0], [-0.3, -0.4, -0.5]], dtype=torch.float32)
    response_lens = torch.tensor([2, 3], dtype=torch.long)

    output = worker_mod._build_rollout_from_tensor_rows(
        prompts=[[1], [2]],
        generated=generated,
        logprobs=logprobs,
        response_lens=response_lens,
        finish_reasons=["stop", "length"],
        start=0,
        end=1,
        truncate_stop_token_ids=(),
    )

    assert output.prompt_ids == [[1]]
    assert output.response_ids == [[10, 11]]
    assert output.finish_reason == ["stop"]
    torch.testing.assert_close(output.logprobs[0, :2], torch.tensor([-0.1, -0.2]))


def test_worker_split_rollout_output_by_explicit_rows():
    """Continuous refill demux must follow state row ids, not request ranges."""

    merged = _build_rollout_from_rows(
        [[1], [2], [3]],
        [[10], [20, 21], [30]],
        ["stop", "length", "stop"],
        [
            torch.tensor([-0.1], dtype=torch.float32),
            torch.tensor([-0.2, -0.3], dtype=torch.float32),
            torch.tensor([-0.4], dtype=torch.float32),
        ],
        metrics=None,
    )

    first, second = worker_mod._split_rollout_output_by_rows(merged, [[0, 2], [1]])

    assert first.prompt_ids == [[1], [3]]
    assert first.response_ids == [[10], [30]]
    assert first.finish_reason == ["stop", "stop"]
    torch.testing.assert_close(first.logprobs[0, :1], torch.tensor([-0.1]))
    torch.testing.assert_close(first.logprobs[1, :1], torch.tensor([-0.4]))
    assert second.prompt_ids == [[2]]
    assert second.response_ids == [[20, 21]]
    assert second.finish_reason == ["length"]
    torch.testing.assert_close(second.logprobs[0, :2], torch.tensor([-0.2, -0.3]))


def test_worker_continuous_rollout_refills_from_waiting_request_and_returns_finished_early():
    """Worker decode should admit queued requests without waiting for a new batch."""

    first = _rollout_command(1, [[1]], target=2)
    second = _rollout_command(2, [[2]], target=2)
    generated = torch.tensor([[10, 11], [20, 21]], dtype=torch.long)
    logprobs = torch.tensor([[-0.1, -0.2], [-0.3, -0.4]], dtype=torch.float32)
    response_lens = torch.tensor([2, 2], dtype=torch.long)
    worker = object.__new__(worker_mod.ArenoWorker)
    worker._rank = 0
    worker._result_queue = _ResultQueueDouble()
    worker._current_request_ids = [1]
    ctx = SimpleNamespace(dp_rank=0, is_rank0=True, world_size=1, device=torch.device("cpu"))

    class AliasedState:
        def __init__(self, prompts):
            self.prompts = prompts

        def append_prompts(self, prompts, prompt_features=None):
            del prompt_features
            start = len(self.prompts)
            self.prompts.extend(prompts)
            return list(range(start, start + len(prompts)))

    def infer_rollout(payload, finished_callback=None, refill_callback=None):
        assert refill_callback is not None
        refill_callback(AliasedState(payload.prompts_by_dp[0]))
        finished_callback(torch.tensor([0]), generated, logprobs, response_lens, "stop", ())
        return worker_mod._build_rollout_from_tensor_rows(
            payload.prompts_by_dp[0],
            generated,
            logprobs,
            response_lens,
            ["stop", "length"],
            0,
            len(payload.prompts_by_dp[0]),
            (),
        )

    worker.infer_rollout = infer_rollout

    worker._cmd_queue = _QueueDouble([second])
    worker._deferred_commands = []

    with PatchedContext(worker_mod, get_tp_context=lambda: ctx):
        remaining = worker.run_rollout_command(first)

    assert [item[1].request_id for item in worker._result_queue.items] == [1]
    assert [request_id for request_id, _ in remaining] == [2]
    assert worker._result_queue.items[0][1].payload.response_ids == [[10, 11]]
    assert remaining[0][1].response_ids == [[20, 21]]


def test_worker_refill_does_not_double_append_aliased_payload_prompts():
    """InferenceBatchState owns the payload prompt list, so refill must not append it twice."""

    first = _rollout_command(1, [[1]], target=3)
    second = _rollout_command(2, [[2]], target=3)
    third = _rollout_command(3, [[3]], target=3)
    generated = torch.tensor([[10], [20], [30]], dtype=torch.long)
    logprobs = torch.tensor([[-0.1], [-0.2], [-0.3]], dtype=torch.float32)
    response_lens = torch.tensor([1, 1, 1], dtype=torch.long)
    worker = object.__new__(worker_mod.ArenoWorker)
    worker._rank = 0
    worker._result_queue = _ResultQueueDouble()
    worker._current_request_ids = [1]
    worker._cmd_queue = _QueueDouble([second, third])
    worker._deferred_commands = []
    ctx = SimpleNamespace(dp_rank=0, is_rank0=True, world_size=1, device=torch.device("cpu"))

    class AliasedState:
        def __init__(self, prompts):
            self.prompts = prompts

        def append_prompts(self, prompts, prompt_features=None):
            del prompt_features
            start = len(self.prompts)
            self.prompts.extend(prompts)
            return list(range(start, start + len(prompts)))

    def infer_rollout(payload, finished_callback=None, refill_callback=None):
        assert refill_callback is not None
        refill_callback(AliasedState(payload.prompts_by_dp[0]))
        assert payload.prompts_by_dp[0] == [[1], [2], [3]]
        finished_callback(torch.tensor([0]), generated, logprobs, response_lens, "stop", ())
        return worker_mod._build_rollout_from_tensor_rows(
            payload.prompts_by_dp[0],
            generated,
            logprobs,
            response_lens,
            ["stop", "length", "length"],
            0,
            len(payload.prompts_by_dp[0]),
            (),
        )

    worker.infer_rollout = infer_rollout

    with PatchedContext(worker_mod, get_tp_context=lambda: ctx):
        remaining = worker.run_rollout_command(first)

    assert [item[1].request_id for item in worker._result_queue.items] == [1]
    assert [request_id for request_id, _part in remaining] == [2, 3]
    assert [part.response_ids for _request_id, part in remaining] == [[[20]], [[30]]]


def test_worker_sends_empty_ack_for_requests_without_local_dp_rows():
    """Non-owner DP ranks must not hold an async request open until their active rollout ends."""

    command = _rollout_command(1, [[1]], target=2, dp_size=2)
    worker = object.__new__(worker_mod.ArenoWorker)
    worker._rank = 1
    worker._result_queue = _ResultQueueDouble()
    worker._cmd_queue = _QueueDouble([])
    worker._deferred_commands = []
    worker._current_request_ids = [1]
    ctx = SimpleNamespace(dp_rank=1, is_rank0=True)

    def infer_rollout(payload, finished_callback=None, refill_callback=None):
        del payload, finished_callback, refill_callback
        return worker_mod._empty_rollout()

    worker.infer_rollout = infer_rollout

    with PatchedContext(worker_mod, get_tp_context=lambda: ctx):
        remaining = worker.run_rollout_command(command)

    assert [item[1].request_id for item in worker._result_queue.items] == [1]
    assert worker._result_queue.items[0][1].payload.prompt_ids == []
    assert remaining == []


def test_worker_refill_queue_is_drained_by_tp_rank0_decision():
    """Only TP-local rank 0 should decide whether the group consumes a queued command."""

    worker = object.__new__(worker_mod.ArenoWorker)
    worker._cmd_queue = _QueueDouble([])
    ctx = SimpleNamespace(
        is_rank0=True,
        world_size=2,
        dp_rank=0,
        device=torch.device("cpu"),
        group=object(),
        tp_global_rank=lambda rank: rank,
    )

    with PatchedContext(
        worker_mod,
        get_tp_context=lambda: ctx,
        dist=SimpleNamespace(broadcast=lambda flag, src, group: flag),
    ):
        assert worker._next_refill_command() is None

    command = _rollout_command(2, [[2]], target=2)
    worker._cmd_queue = _QueueDouble([command])

    with PatchedContext(
        worker_mod,
        get_tp_context=lambda: ctx,
        dist=SimpleNamespace(broadcast=lambda flag, src, group: flag),
    ):
        assert worker._next_refill_command().request_id == 2


def test_worker_non_rank0_consumes_refill_only_after_tp_broadcast():
    """Sibling TP ranks should follow rank 0's refill decision instead of racing get_nowait."""

    command = _rollout_command(2, [[2]], target=2)
    worker = object.__new__(worker_mod.ArenoWorker)
    worker._cmd_queue = _QueueDouble([command])
    ctx = SimpleNamespace(
        is_rank0=False,
        world_size=2,
        dp_rank=0,
        device=torch.device("cpu"),
        group=object(),
        tp_global_rank=lambda rank: rank,
    )

    with PatchedContext(
        worker_mod,
        get_tp_context=lambda: ctx,
        dist=SimpleNamespace(
            broadcast=lambda header, src, group: header.copy_(
                torch.tensor([1, Op.INFER_ROLLOUT.value, 2], dtype=header.dtype)
            )
        ),
    ):
        assert worker._next_refill_command().request_id == 2


def test_worker_non_rank0_defers_unmatched_refill_commands():
    """A TP sibling must not consume a different request than TP-rank0 chose."""

    stale = _rollout_command(99, [[9]], target=2)
    selected = _rollout_command(2, [[2]], target=2)
    worker = object.__new__(worker_mod.ArenoWorker)
    worker._cmd_queue = _QueueDouble([stale, selected])
    worker._deferred_commands = []
    ctx = SimpleNamespace(
        is_rank0=False,
        world_size=2,
        dp_rank=0,
        device=torch.device("cpu"),
        group=object(),
        tp_global_rank=lambda rank: rank,
    )

    with PatchedContext(
        worker_mod,
        get_tp_context=lambda: ctx,
        dist=SimpleNamespace(
            broadcast=lambda header, src, group: header.copy_(
                torch.tensor([1, Op.INFER_ROLLOUT.value, 2], dtype=header.dtype)
            )
        ),
    ):
        cmd = worker._next_refill_command()

    assert cmd.request_id == 2
    assert [command.request_id for command in worker._deferred_commands] == [99]


def test_async_single_prompt_merge_accepts_non_zero_dp_owner():
    """Async single-request rollout may assign a request to any DP rank."""

    output = worker_mod._build_rollout_from_tensor_rows(
        prompts=[[2]],
        generated=torch.tensor([[20, 21]], dtype=torch.long),
        logprobs=torch.tensor([[-0.3, -0.4]], dtype=torch.float32),
        response_lens=torch.tensor([2], dtype=torch.long),
        finish_reasons=["stop"],
        start=0,
        end=1,
        truncate_stop_token_ids=(),
    )

    merged = _merge_async_dp_rollouts([worker_mod._empty_rollout(), output], total_count=1)

    assert merged.prompt_ids == [[2]]
    assert merged.response_ids == [[20, 21]]


def test_async_single_prompt_requests_merge_from_each_dp_owner():
    """Each one-prompt request should merge from the DP rank that owns it."""

    outputs_by_request = []
    for owner_dp in range(4):
        outputs = [worker_mod._empty_rollout() for _ in range(4)]
        outputs[owner_dp] = worker_mod._build_rollout_from_tensor_rows(
            prompts=[[owner_dp]],
            generated=torch.tensor([[100 + owner_dp]], dtype=torch.long),
            logprobs=torch.tensor([[-0.1 * (owner_dp + 1)]], dtype=torch.float32),
            response_lens=torch.tensor([1], dtype=torch.long),
            finish_reasons=["stop"],
            start=0,
            end=1,
            truncate_stop_token_ids=(),
        )
        outputs_by_request.append(_merge_async_dp_rollouts(outputs, total_count=1))

    assert [output.prompt_ids for output in outputs_by_request] == [[[0]], [[1]], [[2]], [[3]]]
    assert [output.response_ids for output in outputs_by_request] == [[[100]], [[101]], [[102]], [[103]]]


def test_async_merge_falls_back_to_non_empty_outputs_when_dp_order_assumption_fails():
    """Async single-request rollout can break the original DP order assumption."""

    outputs = [
        worker_mod._empty_rollout(),
        worker_mod._build_rollout_from_tensor_rows(
            prompts=[[1]],
            generated=torch.tensor([[101]], dtype=torch.long),
            logprobs=torch.tensor([[-0.1]], dtype=torch.float32),
            response_lens=torch.tensor([1], dtype=torch.long),
            finish_reasons=["stop"],
            start=0,
            end=1,
            truncate_stop_token_ids=(),
        ),
        worker_mod._empty_rollout(),
        worker_mod._build_rollout_from_tensor_rows(
            prompts=[[3]],
            generated=torch.tensor([[103]], dtype=torch.long),
            logprobs=torch.tensor([[-0.3]], dtype=torch.float32),
            response_lens=torch.tensor([1], dtype=torch.long),
            finish_reasons=["stop"],
            start=0,
            end=1,
            truncate_stop_token_ids=(),
        ),
    ]

    merged = _merge_async_dp_rollouts(outputs, total_count=2)

    assert merged.prompt_ids == [[1], [3]]
    assert merged.response_ids == [[101], [103]]


class _QueueDouble:
    """Small FIFO queue double for worker continuous-refill tests."""

    def __init__(self, items):
        self.items = list(items)

    def get(self, timeout=None):
        del timeout
        if not self.items:
            raise worker_mod.queue.Empty
        return self.items.pop(0)

    def get_nowait(self):
        return self.get()


class _ResultQueueDouble:
    """Capture worker result queue writes for early-return tests."""

    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def _rollout_command(request_id: int, prompts: list[list[int]], *, target: int, dp_size: int = 1) -> Command:
    prompts_by_dp = [prompts[rank::dp_size] for rank in range(dp_size)]
    prompt_indices_by_dp = [list(range(len(prompts)))[rank::dp_size] for rank in range(dp_size)]
    payload = RolloutPayload(
        prompts_by_dp=prompts_by_dp,
        prompt_indices_by_dp=prompt_indices_by_dp,
        prompt_features_by_dp=None,
        max_new_tokens=4,
        eos_token_id=None,
        sampling_params=SamplingParams(),
        max_running_seqs=target,
        max_cache_len=8,
        max_blocks_per_seq=2,
        max_prefill_tokens=16,
        num_blocks=2,
        block_size=4,
    )
    return Command(op=Op.INFER_ROLLOUT, payload=payload, request_id=request_id)


def test_rollout_release_drains_device_before_and_after_storage_teardown(monkeypatch):
    calls = []
    worker = object.__new__(worker_mod.ArenoWorker)
    worker.device = torch.device("cuda", 0)
    worker._infer_cache_spec = object()
    worker._train_state_ready = True
    worker.model = SimpleNamespace(
        clear_infer_weights=lambda: calls.append("infer_weights"),
        clear_kv_caches=lambda: calls.append("kv_cache"),
    )
    worker._release_decode_graphs = lambda: calls.append("graphs")
    accelerator = SimpleNamespace(
        synchronize=lambda device: calls.append("sync"),
        empty_cache=lambda: calls.append("empty"),
    )
    monkeypatch.setattr(worker_mod, "accelerator_module", lambda device: accelerator)
    monkeypatch.setattr(worker_mod.gc, "collect", lambda: calls.append("gc"))
    worker._drop_rollout_hbm()
    assert calls == ["sync", "graphs", "infer_weights", "kv_cache", "gc", "sync", "empty"]
    assert worker._infer_cache_spec is None
    assert not worker._train_state_ready


def test_cuda_session_releases_rollout_state_even_with_keep_enabled():
    worker = object.__new__(worker_mod.ArenoWorker)
    worker.device = torch.device("cuda", 0)
    worker.config = SimpleNamespace(role="train", runtime=SimpleNamespace(keep_rollout_state=True))
    worker._rollout_session_active = True
    worker._rollout_session_infer_weights_ready = True
    calls = []
    worker._drop_rollout_hbm = lambda: calls.append("release rollout")
    worker._prepare_for_train = lambda: calls.append("restore weights")
    worker._park_cuda_phase_buffers = lambda: calls.append("park buffers")
    assert not worker._should_drop_rollout_hbm_after_infer()
    worker.rollout_session_end(None)
    assert calls == ["release rollout", "restore weights", "park buffers"]
    assert not worker._rollout_session_active
    assert not worker._rollout_session_infer_weights_ready

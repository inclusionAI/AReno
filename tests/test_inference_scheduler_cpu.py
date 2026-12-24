from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

import areno.engine.inference as inference_mod
import areno.engine.worker as worker_mod
from areno.engine.api import ArenoEngine, _merge_async_dp_rollouts
from areno.engine.data import SamplingParams
from areno.engine.data.rollout_state import InferenceBatchState, _prompt_groups, estimate_shared_kv_blocks
from areno.engine.inference import InferCacheSpec, InferenceManager
from areno.engine.protocol import Command, Op, RolloutPayload
from areno.engine.runtime.rollout import _build_rollout_from_rows
from tests.helpers import PatchedContext


def test_cancel_stop_token_normalizes_eos_ids():
    for eos_token_id, expected in ((None, 0), ((), 0), (7, 7), ((7, 8), 7)):
        assert inference_mod._cancel_stop_token([], eos_token_id) == expected
        assert inference_mod._cancel_stop_token([9, 10], eos_token_id) == 9


class _FakeInferenceManager(InferenceManager):
    """CPU-only manager that exercises rollout scheduling without a model."""

    def __init__(self):
        super().__init__(SimpleNamespace())
        self.device = torch.device("cpu")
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


def test_drop_rollout_state_is_deferred_until_agentic_session_end():
    worker = object.__new__(worker_mod.ArenoWorker)
    worker.config = SimpleNamespace(
        role="rollout",
        runtime=SimpleNamespace(keep_rollout_state=False),
    )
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
        _infer_cache_spec=(4, 8, 4, 16, 4),
        _infer_batch_size=4,
        _infer_cache_blocks=9,
        _max_cache_len=16,
        _max_blocks_per_seq=4,
        _train_state_ready=False,
        _decode_graphs={},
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


@pytest.mark.parametrize("shared", [False, True])
def test_cached_generation_reprefills_at_model_declared_cache_boundary(shared):
    """The generic scheduler replaces a stale cache with a full prefill before decode."""

    class RePrefillManager(_FakeInferenceManager):
        def __init__(self):
            super().__init__()
            self.reprefill_payload = None

        def _infer_next_token_tensor(self, payload):
            if int(payload.input_ids.numel()) == 33:
                # A packed rebuild must never scatter two tokens to the same
                # shared KV address. All siblings refresh before decode resumes.
                coordinates = list(
                    zip(payload.raw["cache_block_ids"].tolist(), payload.raw["cache_block_offsets"].tolist())
                )
                assert len(set(coordinates)) == len(coordinates)
                self.reprefill_payload = payload
            return super()._infer_next_token_tensor(payload)

    manager = RePrefillManager()
    manager.worker.model = SimpleNamespace(cache_reprefill_required=lambda lengths: lengths.eq(32))
    state = InferenceBatchState(
        prompts=[list(range(32))] * (2 if shared else 1),
        max_new_tokens=2,
        max_running_seqs=2 if shared else 1,
        max_cache_len=40,
        max_prefill_tokens=64,
        kv_block_size=8,
        num_cache_blocks=6 if shared else 5,
        share_prompt_kv=shared,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=list(range(2 if shared else 1)),
        )

    assert state.generated == [[1, 1]] * (2 if shared else 1)
    assert manager.reprefill_payload is not None
    assert manager.reprefill_payload.input_ids.tolist() == [*range(32), 1]
    assert manager.ops == [("sample_prefill", 2 if shared else 1), *[("sample_prefill", 1)] * (2 if shared else 1)]
    assert all(count == 0 for count in state._block_refcounts)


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


def test_shared_prompt_prefill_fans_out_rows_and_releases_referenced_pages():
    copied_pages = []
    prefill_inputs = []

    class SharedInferenceManager(_FakeInferenceManager):
        def __init__(self):
            super().__init__()
            self.worker.model = SimpleNamespace(
                copy_kv_cache_page=lambda source, destination, valid_tokens: copied_pages.append(
                    (source, destination, valid_tokens)
                )
            )

        def _infer_next_token_tensor(self, payload):
            prefill_inputs.append(payload.input_ids.tolist())
            count = int(payload.sample_indices.numel())
            assert count == 2
            return torch.tensor([10, 11]), torch.tensor([-0.1, -0.2])

    manager = SharedInferenceManager()
    prompt = [10, 11, 12, 13, 14]
    state = InferenceBatchState(
        prompts=[prompt, prompt.copy()],
        max_new_tokens=3,
        max_running_seqs=2,
        max_cache_len=8,
        max_prefill_tokens=10,
        kv_block_size=4,
        num_cache_blocks=3,
        share_prompt_kv=True,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            prompt_indices=[0, 1],
        )

    assert prefill_inputs == [prompt]
    assert state.generated == [[10, 11, 12], [11, 12, 13]]
    torch.testing.assert_close(torch.tensor(state.logprobs), torch.tensor([[-0.1, -1.0, -2.0], [-0.2, -1.0, -2.0]]))
    assert copied_pages == [(1, 2, 1)]
    assert state.metrics["prefill_scheduled_tokens"] == 5.0
    assert state.metrics["prefill_attention_tokens"] == 5.0
    assert state.metrics["shared_prompt_groups"] == 1.0
    assert state.metrics["shared_prompt_tokens_avoided"] == 5.0
    assert state.metrics["kv_prompt_full_peak_pages"] == 1.0
    assert state.metrics["kv_prompt_tail_peak_pages"] == 2.0
    assert state._live_blocks_by_kind == {"prompt_full": 0, "prompt_tail": 0, "response": 0}
    assert state._seq_to_blocks == {}
    assert state._block_refcounts == [0, 0, 0]
    assert sorted(state._free_blocks) == [0, 1, 2]


def test_policy_sync_invalidates_shared_kv_before_loading_weights():
    calls = []
    worker = object.__new__(worker_mod.ArenoWorker)
    worker._actor_on_device = True
    worker._decode_graphs = {1: object()}
    worker._decode_graph_skipped_buckets = {2}
    worker._decode_graph_init_attempted = True
    worker._infer_cache_spec = (1, 2, 3, 4, 5)
    worker.device = torch.device("cpu")
    worker.model = SimpleNamespace(
        clear_infer_weights=lambda: calls.append("clear_infer_weights"),
        clear_kv_caches=lambda: calls.append("clear_kv_caches"),
        onload_train_weights=lambda device: calls.append(("onload_train_weights", device)),
    )

    worker._prepare_policy_receive()

    assert calls == ["clear_infer_weights", "clear_kv_caches", ("onload_train_weights", torch.device("cpu"))]
    assert worker._infer_cache_spec is None
    assert worker._decode_graphs == {}
    assert worker._decode_graph_skipped_buckets == set()


def test_compact_shared_attention_writes_prompt_pages_once(monkeypatch):
    import areno.engine.layers.attention_backend.infer as attention_mod
    from areno.engine.data.rollout_state import payload_to_infer_meta

    prompts = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]
    state = InferenceBatchState(
        prompts,
        max_new_tokens=3,
        max_running_seqs=2,
        max_cache_len=8,
        max_prefill_tokens=10,
        kv_block_size=4,
        num_cache_blocks=3,
        share_prompt_kv=True,
    )
    payload = state.build_prefill_payload()
    meta = payload_to_infer_meta(payload, torch.device("cpu"))
    calls = []

    def native_attention(q, k, v, cu_seqlens, **kwargs):
        del k, v, kwargs
        calls.append((q.shape[0], cu_seqlens.tolist()))
        return q * 2

    monkeypatch.setattr(attention_mod, "use_native_attention", lambda *args, **kwargs: True)
    monkeypatch.setattr(attention_mod, "areno_varlen_causal_attention", native_attention)
    backend = attention_mod.FlashAttnInferBackend("native")
    q = torch.tensor(prompts[0], dtype=torch.float32).reshape(1, 5, 1, 1)
    k_cache = torch.full((3, 4, 1, 1), -1.0)
    v_cache = torch.full_like(k_cache, -1.0)

    result = backend(q, q + 1, q + 2, k_cache, v_cache, meta)

    assert payload["input_ids"].tolist() == prompts[0]
    assert payload["sample_indices"].tolist() == [4, 4]
    assert payload["prefill_logits_indices"].tolist() == [4]
    assert payload["sample_logits_indices"].tolist() == [0, 0]
    assert payload["batch_invariant_prefill"] is True
    assert calls == [(5, [0, 5])]
    torch.testing.assert_close(result, q * 2)
    torch.testing.assert_close(k_cache[:2].flatten()[:5], torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0]))
    assert torch.all(k_cache[2] == -1)
    assert torch.all(v_cache[2] == -1)


def test_compact_shared_prefill_metadata_preserves_mixed_prompt_group_layout():
    from areno.engine.data.rollout_state import payload_to_infer_meta

    prompts = [[99, 98], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [66], [7, 8, 9], [7, 8, 9], [7, 8, 9]]
    state = InferenceBatchState(
        prompts,
        max_new_tokens=2,
        max_running_seqs=7,
        max_cache_len=8,
        max_prefill_tokens=22,
        kv_block_size=4,
        num_cache_blocks=20,
        share_prompt_kv=True,
    )
    payload = state.build_prefill_payload()
    meta = payload_to_infer_meta(payload, torch.device("cpu"))
    compact_tokens = torch.tensor([99, 98, 1, 2, 3, 4, 5, 66, 7, 8, 9])

    assert payload["prefill_seq_ids"] == [0, 1, 3, 4]
    assert payload["prefill_seq_groups"] == [[0], [1, 2], [3], [4, 5, 6]]
    assert payload["batch_invariant_prefill"] is True
    assert meta.cu_seqlens.tolist() == [0, 2, 7, 8, 11]
    assert meta.sample_indices.tolist() == [1, 6, 6, 7, 10, 10, 10]
    assert payload["position_ids"].tolist() == [0, 1, 0, 1, 2, 3, 4, 0, 0, 1, 2]
    assert meta.prefill_logits_indices.tolist() == [1, 6, 7, 10]
    assert payload["sample_logits_indices"].tolist() == [0, 1, 1, 2, 3, 3, 3]
    assert meta.cache_block_ids.numel() == meta.cache_block_offsets.numel() == 11
    torch.testing.assert_close(payload["input_ids"], compact_tokens)


def test_compact_shared_prefill_copies_captured_routes_to_each_sample():
    prompts = [[10, 11, 12], [10, 11, 12], [20, 21]]
    state = InferenceBatchState(
        prompts,
        max_new_tokens=2,
        max_running_seqs=3,
        max_cache_len=8,
        max_prefill_tokens=8,
        kv_block_size=4,
        num_cache_blocks=5,
        share_prompt_kv=True,
    )
    payload = state.build_prefill_payload()

    state.record_prefill_routing(payload, torch.arange(5, dtype=torch.int16).view(5, 1, 1))

    torch.testing.assert_close(state.routing_buffer[0, :3, 0, 0], torch.tensor([0, 1, 2], dtype=torch.int16))
    torch.testing.assert_close(state.routing_buffer[1, :3, 0, 0], torch.tensor([0, 1, 2], dtype=torch.int16))
    torch.testing.assert_close(state.routing_buffer[2, :2, 0, 0], torch.tensor([3, 4], dtype=torch.int16))


def test_cancelled_shared_prompt_rows_release_all_kv_references():
    manager = _FakeInferenceManager()
    prompt = [10, 11, 12, 13, 14]
    state = InferenceBatchState(
        prompts=[prompt, prompt.copy()],
        max_new_tokens=3,
        max_running_seqs=2,
        max_cache_len=8,
        max_prefill_tokens=10,
        kv_block_size=4,
        num_cache_blocks=3,
        share_prompt_kv=True,
    )
    ctx = SimpleNamespace(is_rank0=True, dp_rank=0, dp_size=1)

    with PatchedContext(inference_mod, get_tp_context=lambda: ctx, broadcast_object=lambda value, src=0: value):
        manager._generate_rollout_tokens_no_sync(
            state,
            SamplingParams(),
            eos_token_id=None,
            cancel_flags=torch.tensor([True, True]),
            cancel_indices=[0, 1],
            prompt_indices=[0, 1],
        )

    assert state.generated == [[0], [0]]
    assert state._seq_to_blocks == {}
    assert state._block_refcounts == [0, 0, 0]
    assert sorted(state._free_blocks) == [0, 1, 2]


def test_shared_kv_capacity_falls_back_for_groups_larger_than_active_limit():
    prompts = [[1, 2, 3, 4, 5] for _ in range(4)]

    assert (
        estimate_shared_kv_blocks(
            prompts,
            max_new_tokens=3,
            max_running_seqs=2,
            kv_block_size=4,
        )
        == 4
    )


def test_shared_kv_capacity_handles_siblings_finishing_before_next_group():
    prompts = [[1, 2, 3, 4, 5] for _ in range(4)] + [[6, 7, 8, 9, 10] for _ in range(3)]
    num_blocks = estimate_shared_kv_blocks(prompts, max_new_tokens=3, max_running_seqs=4, kv_block_size=4)
    state = InferenceBatchState(
        prompts=prompts,
        max_new_tokens=3,
        max_running_seqs=4,
        max_cache_len=8,
        max_prefill_tokens=20,
        kv_block_size=4,
        num_cache_blocks=num_blocks,
        share_prompt_kv=True,
    )

    state.build_prefill_payload()
    state.ensure_decode_blocks([0, 1, 2, 3], [5, 5, 5, 5])
    for row in (0, 1, 2):
        state.release_sequence(row)
    state.build_prefill_payload()
    state.ensure_decode_blocks([3, 4, 5, 6], [6, 5, 5, 5])

    assert num_blocks == 6
    assert len(state._free_blocks) == 0
    for row in (3, 4, 5, 6):
        state.release_sequence(row)
    assert sorted(state._free_blocks) == list(range(num_blocks))


def test_shared_tail_copy_on_write_handles_block_boundaries():
    for prompt_len in (3, 4, 5):
        prompts = [list(range(prompt_len)), list(range(prompt_len))]
        block_size = 4
        num_blocks = estimate_shared_kv_blocks(
            prompts,
            max_new_tokens=2,
            max_running_seqs=2,
            kv_block_size=block_size,
        )
        state = InferenceBatchState(
            prompts=prompts,
            max_new_tokens=2,
            max_running_seqs=2,
            max_cache_len=prompt_len + 2,
            max_prefill_tokens=prompt_len * 2,
            kv_block_size=block_size,
            num_cache_blocks=num_blocks,
            share_prompt_kv=True,
        )

        state.build_prefill_payload()
        copy_ops = state.ensure_decode_blocks([0, 1], [prompt_len, prompt_len])

        if prompt_len % block_size:
            assert len(copy_ops) == 1
            assert copy_ops[0][2] == prompt_len % block_size
            assert state._seq_to_blocks[0] != state._seq_to_blocks[1]
        else:
            assert copy_ops == []
            assert state._seq_to_blocks[0][:-1] == state._seq_to_blocks[1][:-1]
            assert state._seq_to_blocks[0][-1] != state._seq_to_blocks[1][-1]

        state.release_sequence(0)
        state.release_sequence(1)
        assert all(refcount == 0 for refcount in state._block_refcounts)


def test_qwen3_cache_page_copy_preserves_only_valid_tail_tokens():
    from areno.models.qwen3.model import Qwen3ForCausalLM

    layers = []
    for _ in range(2):
        layers.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    k_cache=torch.full((3, 4, 2), -1.0),
                    v_cache=torch.full((3, 4, 2), -2.0),
                )
            )
        )
    for layer_index, layer in enumerate(layers):
        layer.self_attn.k_cache[1, :2].fill_(float(layer_index + 1))
        layer.self_attn.v_cache[1, :2].fill_(float(layer_index + 3))
    model = SimpleNamespace(layers=layers)

    Qwen3ForCausalLM.copy_kv_cache_page(model, 1, 2, 2)

    for layer_index, layer in enumerate(layers):
        assert torch.equal(layer.self_attn.k_cache[2, :2], torch.full((2, 2), float(layer_index + 1)))
        assert torch.equal(layer.self_attn.v_cache[2, :2], torch.full((2, 2), float(layer_index + 3)))
        assert torch.all(layer.self_attn.k_cache[2, 2:] == -1.0)
        assert torch.all(layer.self_attn.v_cache[2, 2:] == -2.0)


def test_qwen35_cache_page_copy_skips_recurrent_layers():
    from areno.models.qwen3_5.model import Qwen35ForCausalLM

    full_layer = SimpleNamespace(
        attention=SimpleNamespace(
            k_cache=torch.full((3, 4, 2), -1.0),
            v_cache=torch.full((3, 4, 2), -2.0),
        )
    )
    recurrent_layer = SimpleNamespace(
        attention=SimpleNamespace(
            state_cache=torch.zeros(3, 2, 2, 2),
            conv_cache=torch.zeros(3, 4, 3),
        )
    )
    full_layer.attention.k_cache[1, :2].fill_(3.0)
    full_layer.attention.v_cache[1, :2].fill_(4.0)
    model = SimpleNamespace(layers=[full_layer, recurrent_layer])

    Qwen35ForCausalLM.copy_kv_cache_page(model, 1, 2, 2)

    assert torch.equal(full_layer.attention.k_cache[2, :2], torch.full((2, 2), 3.0))
    assert torch.equal(full_layer.attention.v_cache[2, :2], torch.full((2, 2), 4.0))
    assert torch.all(full_layer.attention.k_cache[2, 2:] == -1.0)
    assert torch.all(full_layer.attention.v_cache[2, 2:] == -2.0)
    assert torch.all(recurrent_layer.attention.state_cache == 0)


def test_qwen35_recurrent_state_copy_is_independent_per_sibling():
    from areno.models.qwen3_5.model import Qwen35ForCausalLM

    state_cache = torch.zeros(5, 2, 2, 2)
    conv_cache = torch.zeros(5, 4, 3, dtype=torch.bfloat16)
    state_cache[3].fill_(1.0)
    conv_cache[3].fill_(2.0)
    model = SimpleNamespace(
        layers=[SimpleNamespace(attention=SimpleNamespace(state_cache=state_cache, conv_cache=conv_cache))]
    )

    Qwen35ForCausalLM.copy_recurrent_cache_slots(model, 3, [])
    assert torch.count_nonzero(state_cache).item() == state_cache[3].numel()
    assert torch.count_nonzero(conv_cache).item() == conv_cache[3].numel()
    Qwen35ForCausalLM.copy_recurrent_cache_slots(model, 3, [4, 1])
    state_cache[3].fill_(9.0)
    conv_cache[3].fill_(9.0)

    assert torch.all(state_cache[1] == 1.0)
    assert torch.all(state_cache[4] == 1.0)
    assert torch.all(conv_cache[1] == 2.0)
    assert torch.all(conv_cache[4] == 2.0)
    assert torch.all(state_cache[[0, 2]] == 0)
    assert torch.all(conv_cache[[0, 2]] == 0)


def test_shared_prefill_copies_recurrent_state_to_each_sibling_slot():
    calls = []

    class ModelStub:
        def copy_recurrent_cache_slots(self, source, destinations):
            calls.append((source, destinations))

    manager = _FakeInferenceManager()
    manager.worker.model = ModelStub()
    state = InferenceBatchState(
        prompts=[[10, 11], [10, 11]],
        max_new_tokens=1,
        max_running_seqs=2,
        max_cache_len=4,
        kv_block_size=4,
        num_cache_blocks=2,
        share_prompt_kv=True,
    )
    raw = state.build_prefill_payload()
    assert raw is not None
    manager._copy_shared_recurrent_states(state, SimpleNamespace(raw=raw))

    assert calls == [(0, [1])]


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
        model=SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16),
        tp_size=1,
        dp_size=2,
        runtime=SimpleNamespace(device_type="cpu", kv_block_size=16),
        lora=None,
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
        model=SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16),
        tp_size=1,
        dp_size=1,
        runtime=SimpleNamespace(device_type="cpu", kv_block_size=16),
        lora=None,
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
        model=SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16),
        tp_size=1,
        dp_size=1,
        runtime=SimpleNamespace(device_type="cpu", kv_block_size=16),
        lora=None,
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


@pytest.mark.parametrize(
    "model_type", ["qwen3", "qwen3_5", "qwen3_5_vl", "llama", "olmo2", "gemma4", "phi4mm", "minicpmv46"]
)
def test_blocking_rollout_enables_shared_kv_only_for_supported_inputs(monkeypatch, model_type):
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

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("ARENO_SHARE_PROMPT_KV", raising=False)
    cluster = ClusterStub()
    engine = object.__new__(ArenoEngine)
    engine.cluster = cluster
    engine.config = SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, dtype=torch.bfloat16),
        tp_size=1,
        dp_size=1,
        runtime=SimpleNamespace(device_type="cuda", kv_block_size=4),
        lora=None,
    )
    prompts = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]

    engine.generate_rollout(
        prompts,
        max_new_tokens=3,
        max_running_prompts=2,
        sampling_params=SamplingParams(),
    )
    monkeypatch.setenv("ARENO_SHARE_PROMPT_KV", "1")
    engine.generate_rollout(
        prompts,
        max_new_tokens=3,
        max_running_prompts=2,
        sampling_params=SamplingParams(),
    )
    engine.generate_rollout(
        prompts,
        max_new_tokens=3,
        max_running_prompts=1,
        sampling_params=SamplingParams(),
    )
    engine.generate_rollout(
        prompts,
        max_new_tokens=3,
        max_running_prompts=2,
        sampling_params=SamplingParams(),
        prompt_features=[None, {"pixel_values": [1]}],
    )

    assert [payload.share_prompt_kv for payload in cluster.payloads] == [False, True, False, False]
    assert [payload.num_blocks for payload in cluster.payloads] == [4, 3, 2, 4]


@pytest.mark.parametrize("model_type", ["qwen3_moe", "qwen3_5_vl_moe", "bailing"])
def test_shared_prompt_kv_leaves_other_model_families_independent(monkeypatch, model_type):
    monkeypatch.setenv("ARENO_SHARE_PROMPT_KV", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    engine = object.__new__(ArenoEngine)
    engine.config = SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, dtype=torch.bfloat16),
        runtime=SimpleNamespace(device_type="cuda"),
        tp_size=1,
        dp_size=1,
        lora=None,
    )

    assert not engine._can_share_prompt_kv([[1, 2], [1, 2]], None, max_prefill_tokens=4, max_running_seqs=2)


def test_worker_shared_rollout_returns_complete_metrics_without_refill():
    for field in ("share_prompt_kv", "collect_metrics"):
        command = _rollout_command(1, [[1], [1]], target=2)
        setattr(command.payload, field, True)
        worker = object.__new__(worker_mod.ArenoWorker)
        output = _build_rollout_from_rows(
            [[1], [1]],
            [[10], [11]],
            ["length", "length"],
            [torch.tensor([-0.1]), torch.tensor([-0.2])],
            metrics={"prefill_scheduled_tokens": 1.0},
        )
        worker.infer_rollout = lambda payload: output

        result = worker.run_rollout_command(command)

        assert result == [(1, output)]
        assert not worker_mod._rollout_payloads_compatible(
            _rollout_command(2, [[2]], target=2).payload, command.payload
        )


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
        model=SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16),
        tp_size=1,
        dp_size=4,
        runtime=SimpleNamespace(device_type="cpu", kv_block_size=16),
        lora=None,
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


@pytest.mark.parametrize("media_key", ["pixel_values", "pixel_values_videos"])
def test_shared_multimodal_prompt_groups_use_content_positions_and_order(media_key):
    prompt = [10, 99, 99, 11]
    media = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    positions = torch.arange(4).expand(3, -1).clone()
    features = {media_key: media, "image_token_id": 99, "mrope_position_ids": positions}
    same = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in features.items()}
    changed = dict(same, **{media_key: media.flip(0)})
    moved = dict(same, mrope_position_ids=positions + 1)
    prompts = [prompt] * 5
    rows = [features, same, changed, moved, None]

    groups = _prompt_groups(prompts, share_prompt_kv=True, max_running_seqs=5, prompt_features=rows)

    assert groups == [[0, 1], [2], [3], [4]]
    assert (
        estimate_shared_kv_blocks(prompts, max_new_tokens=2, max_running_seqs=5, kv_block_size=4, prompt_features=rows)
        == 9
    )
    state = InferenceBatchState(
        prompts, 2, max_prefill_tokens=20, kv_block_size=4, prompt_features=rows, share_prompt_kv=True
    )
    raw = state.build_prefill_payload()
    assert raw["prefill_seq_groups"] == groups
    assert raw["input_ids"].numel() == 16
    assert state._seq_to_blocks[0] == state._seq_to_blocks[1]
    assert state._seq_to_blocks[0] != state._seq_to_blocks[2]
    assert raw["features"]["mrope_position_ids"].shape == (3, 16)
    for row in range(5):
        state.release_sequence(row)
    assert not any(state._block_refcounts)
    assert sorted(state._free_recurrent_slots) == list(range(5))


@pytest.mark.parametrize("model_type", ["qwen3_5_vl", "gemma4", "minicpmv46", "phi4mm"])
def test_multimodal_engine_shares_equal_media_and_sizes_distinct_media_independently(monkeypatch, model_type):
    monkeypatch.setenv("ARENO_SHARE_PROMPT_KV", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    engine = object.__new__(ArenoEngine)
    engine.config = SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, dtype=torch.bfloat16),
        runtime=SimpleNamespace(device_type="cuda"),
        tp_size=1,
        dp_size=1,
        lora=None,
    )
    prompts = [[1, 99, 2]] * 2
    features = [{"pixel_values": torch.ones(2, 4)}, {"pixel_values": torch.ones(2, 4)}]
    assert engine._can_share_prompt_kv(prompts, features, max_prefill_tokens=6, max_running_seqs=2)
    features[1]["pixel_values"].zero_()
    assert not engine._can_share_prompt_kv(prompts, features, max_prefill_tokens=6, max_running_seqs=2)
    features[1] = {"unsupported": object()}
    assert not engine._can_share_prompt_kv(prompts, features, max_prefill_tokens=6, max_running_seqs=2)


def test_qwen35_shared_prefill_projects_only_prompt_end_logits():
    from areno.engine.layers import linear as linear_module
    from areno.engine.runtime.metadata import InferMeta
    from areno.models.qwen3_5.model import Qwen35ForCausalLM

    model = Qwen35ForCausalLM.__new__(Qwen35ForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(model_type="qwen3_5")
    model.layers = torch.nn.ModuleList()
    model.norm = torch.nn.Identity()
    model.lm_head = torch.nn.Linear(4, 8, bias=False)
    contexts = []
    model.lm_head.register_forward_pre_hook(lambda *_: contexts.append(linear_module._BATCH_INVARIANT_PREFILL.get()))
    hidden = torch.arange(24, dtype=torch.float32).view(1, 6, 4)
    independent = model.forward_from_embeddings(hidden)
    model.forward_from_embeddings(hidden, infer_meta=InferMeta(mode="prefill"))
    shared = model.forward_from_embeddings(
        hidden, infer_meta=InferMeta(mode="prefill", prefill_logits_indices=torch.tensor([2, 5]))
    )

    assert shared.logits_shard.shape == (1, 2, 8)
    torch.testing.assert_close(shared.logits_shard, independent.logits_shard[:, [2, 5]])
    assert torch.equal(shared.hidden_states, hidden)
    model.forward_from_embeddings(hidden, infer_meta=InferMeta(mode="decode"))
    assert contexts == [False, True, True, False]
    assert not linear_module._BATCH_INVARIANT_PREFILL.get()

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from areno.accel.attention import areno_paged_causal_attention_decode, areno_varlen_causal_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="native attention equivalence tests require CUDA")


@pytest.mark.parametrize("backend", ["native", "flash"])
@pytest.mark.parametrize("window_left", [None, 3])
@torch.inference_mode()
def test_chunked_prefill_reads_cached_prefix_in_mixed_batch(backend, window_left):
    from areno.engine.layers.attention_backend.infer import FlashAttnInferBackend
    from areno.engine.runtime.metadata import InferMeta

    if backend == "flash":
        pytest.importorskip("flash_attn")
    torch.manual_seed(37)
    device = torch.device("cuda")
    dtype = torch.float16
    block_size = 256
    q = torch.randn(1, 5, 4, 32, device=device, dtype=dtype)
    k = torch.randn(1, 5, 2, 32, device=device, dtype=dtype)
    v = torch.randn_like(k)
    k_cache = torch.randn(6, block_size, 2, 32, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    block_table = torch.tensor([[2, 0, 4], [1, 3, 5]], device=device, dtype=torch.int32)
    prefixes = [block_size + 1, 0]
    offsets = [0, 3, 5]
    block_ids, block_offsets = [], []
    expected_k, expected_v = k_cache.clone(), v_cache.clone()
    for row, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        positions = torch.arange(prefixes[row], prefixes[row] + end - start, device=device)
        ids = block_table[row, positions // block_size].long()
        block_ids.append(ids)
        block_offsets.append(positions % block_size)
        expected_k[ids, positions % block_size] = k[0, start:end]
        expected_v[ids, positions % block_size] = v[0, start:end]
    meta = InferMeta(
        mode="prefill",
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        max_seqlen=3,
        cache_seqlens=torch.tensor(prefixes, dtype=torch.int32, device=device),
        block_table=block_table,
        cache_block_ids=torch.cat(block_ids),
        cache_block_offsets=torch.cat(block_offsets),
    )

    actual = FlashAttnInferBackend(backend)(
        q, k, v, k_cache, v_cache, meta, window_size=None if window_left is None else (window_left, 0)
    )
    expected = []
    for row, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        positions = torch.arange(prefixes[row] + end - start, device=device)
        ids = block_table[row, positions // block_size].long()
        keys = _expand_kv_heads(expected_k[ids, positions % block_size], 4).transpose(0, 1).unsqueeze(0)
        values = _expand_kv_heads(expected_v[ids, positions % block_size], 4).transpose(0, 1).unsqueeze(0)
        expected.append(
            _sdpa_reference(
                q[0, start:end].transpose(0, 1).unsqueeze(0),
                keys,
                values,
                query_start=prefixes[row],
                window_left=window_left,
                softmax_scale=32**-0.5,
            )
        )
    expected = torch.cat([value.transpose(1, 2) for value in expected], dim=1)
    _assert_close(actual, expected)
    torch.testing.assert_close(k_cache, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(v_cache, expected_v, atol=0, rtol=0)


def _run_fp16_cached_prefix_case(
    *,
    prefixes: list[int],
    chunk_lens: list[int],
    block_size: int = 256,
    q_heads: int = 16,
    kv_heads: int = 8,
    head_dim: int = 128,
    window_left: int | None = None,
    softmax_scale: float | None = None,
    fixed_native_tiles: bool = False,
    seed: int = 735,
) -> None:
    from areno.accel.kernels import native_attention
    from areno.engine.layers.attention_backend import infer
    from areno.engine.runtime.metadata import InferMeta

    torch.manual_seed(seed)
    device = torch.device("cuda")
    dtype = torch.float16
    rows = len(prefixes)
    max_total = max(p + n for p, n in zip(prefixes, chunk_lens, strict=True))
    blocks_per_row = (max_total + block_size - 1) // block_size
    num_blocks = rows * blocks_per_row
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    block_table = perm.view(rows, blocks_per_row)

    total_tokens = sum(chunk_lens)
    q = torch.randn(1, total_tokens, q_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, total_tokens, kv_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    k_cache = torch.randn(num_blocks, block_size, kv_heads, head_dim, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)

    offsets = [0]
    for n in chunk_lens:
        offsets.append(offsets[-1] + n)
    block_ids, block_offsets = [], []
    expected_k, expected_v = k_cache.clone(), v_cache.clone()
    for row, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        positions = torch.arange(prefixes[row], prefixes[row] + end - start, device=device)
        ids = block_table[row, positions // block_size].long()
        block_ids.append(ids)
        block_offsets.append(positions % block_size)
        expected_k[ids, positions % block_size] = k[0, start:end]
        expected_v[ids, positions % block_size] = v[0, start:end]

    meta = InferMeta(
        mode="prefill",
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        max_seqlen=max(chunk_lens),
        cache_seqlens=torch.tensor(prefixes, dtype=torch.int32, device=device),
        block_table=block_table,
        cache_block_ids=torch.cat(block_ids),
        cache_block_offsets=torch.cat(block_offsets),
    )
    window_size = None if window_left is None else (window_left, 0)
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale

    # Run candidate path with route probes.
    k_cache_cand, v_cache_cand = k_cache.clone(), v_cache.clone()
    backend = infer.FlashAttnInferBackend("native", fixed_native_tiles=fixed_native_tiles)
    on_t4 = torch.cuda.get_device_capability(device) == (7, 5)
    expect_tiled = on_t4 and window_left is None
    with (
        patch.object(native_attention, "tiled_forward", wraps=native_attention.tiled_forward) as tiled_probe,
        patch.object(infer, "_prefill_with_cached_prefix", wraps=infer._prefill_with_cached_prefix) as legacy_probe,
    ):
        actual = backend(
            q,
            k,
            v,
            k_cache_cand,
            v_cache_cand,
            meta,
            window_size=window_size,
            softmax_scale=softmax_scale,
        )
    assert tiled_probe.call_count == int(expect_tiled)
    assert legacy_probe.call_count == int(not expect_tiled)
    if expect_tiled:
        assert tiled_probe.call_args.kwargs["fixed_tiles"] is fixed_native_tiles
        assert tiled_probe.call_args.args[5] == pytest.approx(scale)
    assert actual.dtype == torch.float16 and torch.isfinite(actual).all()
    torch.testing.assert_close(k_cache_cand, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(v_cache_cand, expected_v, atol=0, rtol=0)

    # Compare against legacy _native_decode expansion path on identical inputs and cache.
    k_cache_legacy, v_cache_legacy = k_cache.clone(), v_cache.clone()
    infer._store_prefill_cache(k[0], v[0], k_cache_legacy, v_cache_legacy, meta)
    legacy_out = infer._prefill_with_cached_prefix(
        q[0],
        k[0],
        v[0],
        k_cache_legacy,
        v_cache_legacy,
        meta,
        "native",
        window_size or (-1, -1),
        softmax_scale,
    ).view_as(actual)
    torch.testing.assert_close(actual.float(), legacy_out.float(), atol=1e-2, rtol=1e-2)

    # Compare against independent FP32 SDPA reference.
    expected = []
    for row, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        positions = torch.arange(prefixes[row] + end - start, device=device)
        ids = block_table[row, positions // block_size].long()
        keys = _expand_kv_heads(expected_k[ids, positions % block_size], q_heads).transpose(0, 1).unsqueeze(0).float()
        values = _expand_kv_heads(expected_v[ids, positions % block_size], q_heads).transpose(0, 1).unsqueeze(0).float()
        expected.append(
            _sdpa_reference(
                q[0, start:end].transpose(0, 1).unsqueeze(0).float(),
                keys,
                values,
                query_start=prefixes[row],
                window_left=window_left,
                softmax_scale=scale,
            )
        )
    ref_fp32 = torch.cat([value.transpose(1, 2) for value in expected], dim=1)
    torch.testing.assert_close(actual.float(), ref_fp32, atol=1e-2, rtol=1e-2)
    ref_peak = ref_fp32.abs().max()
    assert (actual.float() - ref_fp32).abs().max() < 1e-2 * ref_peak


@pytest.mark.parametrize(
    "softmax_scale,fixed_native_tiles",
    [(None, False), (0.11, False), (None, True)],
    ids=["default_scale", "custom_scale", "fixed_tiles"],
)
@torch.inference_mode()
def test_fp16_cached_prefix_mixed_batch_matches_legacy_and_fp32(
    softmax_scale: float | None, fixed_native_tiles: bool
) -> None:
    _run_fp16_cached_prefix_case(
        prefixes=[270, 0, 510],
        chunk_lens=[19, 11, 25],
        softmax_scale=softmax_scale,
        fixed_native_tiles=fixed_native_tiles,
        seed=735,
    )


@pytest.mark.parametrize("window_left", [None, 17], ids=["full", "window17"])
@torch.inference_mode()
def test_fp16_cached_prefix_700_plus_333_and_window_fallback(window_left: int | None) -> None:
    _run_fp16_cached_prefix_case(
        prefixes=[700],
        chunk_lens=[333],
        window_left=window_left,
        seed=736,
    )


def _tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 2e-5, 2e-4
    return 2e-2, 5e-2


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    atol, rtol = _tolerance(actual.dtype)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def _attention_mask(
    query_start: int, query_len: int, key_len: int, window_left: int | None, device: torch.device
) -> torch.Tensor:
    query_positions = torch.arange(query_start, query_start + query_len, device=device).view(query_len, 1)
    key_positions = torch.arange(key_len, device=device).view(1, key_len)
    mask = key_positions <= query_positions
    if window_left is not None:
        mask = mask & (key_positions >= query_positions - window_left)
    return mask.view(1, 1, query_len, key_len)


def _sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_start: int,
    window_left: int | None,
    softmax_scale: float,
) -> torch.Tensor:
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=_attention_mask(query_start, q.shape[-2], k.shape[-2], window_left, q.device),
            scale=softmax_scale,
        )


def _expand_kv_heads(x: torch.Tensor, q_heads: int) -> torch.Tensor:
    kv_heads = x.shape[-2]
    repeat = q_heads // kv_heads
    return (
        x.unsqueeze(-2)
        .expand(*x.shape[:-2], kv_heads, repeat, x.shape[-1])
        .reshape(*x.shape[:-2], q_heads, x.shape[-1])
    )


def _varlen_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    window_left: int | None,
    softmax_scale: float,
) -> torch.Tensor:
    outputs = []
    boundaries = cu_seqlens.cpu().tolist()
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        q_seq = q[start:end].transpose(0, 1).unsqueeze(0)
        k_seq = _expand_kv_heads(k[start:end], q.shape[1]).transpose(0, 1).unsqueeze(0)
        v_seq = _expand_kv_heads(v[start:end], q.shape[1]).transpose(0, 1).unsqueeze(0)
        outputs.append(
            _sdpa_reference(
                q_seq,
                k_seq,
                v_seq,
                query_start=0,
                window_left=window_left,
                softmax_scale=softmax_scale,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    return torch.cat(outputs, dim=0)


def _paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    window_left: int | None,
    softmax_scale: float,
) -> torch.Tensor:
    outputs = []
    q_heads = q.shape[1]
    block_size = k_cache.shape[1]
    for batch_idx in range(q.shape[0]):
        length = int(cache_seqlens[batch_idx].item()) + 1
        positions = torch.arange(length, device=q.device)
        block_columns = torch.div(positions, block_size, rounding_mode="floor")
        block_offsets = positions % block_size
        block_ids = block_table[batch_idx, block_columns]
        k_seq = _expand_kv_heads(k_cache[block_ids, block_offsets], q_heads).transpose(0, 1).unsqueeze(0)
        v_seq = _expand_kv_heads(v_cache[block_ids, block_offsets], q_heads).transpose(0, 1).unsqueeze(0)
        outputs.append(
            _sdpa_reference(
                q[batch_idx : batch_idx + 1].unsqueeze(2),
                k_seq,
                v_seq,
                query_start=length - 1,
                window_left=window_left,
                softmax_scale=softmax_scale,
            )
            .squeeze(2)
            .squeeze(0)
        )
    return torch.stack(outputs, dim=0)


def _make_inputs(dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(81)
    q = torch.randn(9, 4, 32, device=device, dtype=dtype)
    k = torch.randn(9, 2, 32, device=device, dtype=dtype)
    v = torch.randn(9, 2, 32, device=device, dtype=dtype)
    return q, k, v


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["float32", "float16"])
@pytest.mark.parametrize("window_left", [None, 2], ids=["full", "window2"])
def test_varlen_native_attention_matches_sdpa_forward_and_backward(dtype: torch.dtype, window_left: int | None) -> None:
    device = torch.device("cuda")
    q, k, v = _make_inputs(dtype, device)
    cu_seqlens = torch.tensor([0, 1, 4, 9], device=device, dtype=torch.int32)
    softmax_scale = 0.17

    q_native, k_native, v_native = (value.detach().clone().requires_grad_() for value in (q, k, v))
    native = areno_varlen_causal_attention(
        q_native,
        k_native,
        v_native,
        cu_seqlens,
        window_left=window_left,
        softmax_scale=softmax_scale,
    )
    grad_output = torch.randn_like(native)
    native.backward(grad_output)

    q_reference, k_reference, v_reference = (value.detach().clone().requires_grad_() for value in (q, k, v))
    reference = _varlen_reference(
        q_reference,
        k_reference,
        v_reference,
        cu_seqlens,
        window_left=window_left,
        softmax_scale=softmax_scale,
    )
    reference.backward(grad_output)
    torch.cuda.synchronize()

    _assert_close(native, reference)
    _assert_close(q_native.grad, q_reference.grad)
    _assert_close(k_native.grad, k_reference.grad)
    _assert_close(v_native.grad, v_reference.grad)


def _make_paged_inputs(dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(81)
    q = torch.randn(2, 4, 32, device=device, dtype=dtype)
    k_update = torch.randn(2, 2, 32, device=device, dtype=dtype)
    v_update = torch.randn(2, 2, 32, device=device, dtype=dtype)
    k_cache = torch.randn(5, 4, 2, 32, device=device, dtype=dtype)
    v_cache = torch.randn(5, 4, 2, 32, device=device, dtype=dtype)
    block_table = torch.tensor([[2, 0, 0], [1, 3, 4]], device=device, dtype=torch.int32)
    cache_seqlens = torch.tensor([5, 8], device=device, dtype=torch.int32)
    return q, k_update, v_update, k_cache, v_cache, block_table, cache_seqlens


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["float32", "float16"])
@pytest.mark.parametrize("window_left", [None, 2], ids=["full", "window2"])
def test_paged_native_attention_matches_sdpa_and_updates_cache(dtype: torch.dtype, window_left: int | None) -> None:
    device = torch.device("cuda")
    q, k_update, v_update, k_cache, v_cache, block_table, cache_seqlens = _make_paged_inputs(dtype, device)
    expected_k_cache = k_cache.clone()
    expected_v_cache = v_cache.clone()
    block_size = k_cache.shape[1]
    for batch_idx in range(q.shape[0]):
        position = int(cache_seqlens[batch_idx].item())
        block_col, block_offset = divmod(position, block_size)
        block_id = int(block_table[batch_idx, block_col].item())
        expected_k_cache[block_id, block_offset] = k_update[batch_idx]
        expected_v_cache[block_id, block_offset] = v_update[batch_idx]

    native = areno_paged_causal_attention_decode(
        q,
        k_update,
        v_update,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        window_left=window_left,
        num_splits=8,
        softmax_scale=0.17,
    )
    torch.cuda.synchronize()
    reference = _paged_reference(
        q,
        expected_k_cache,
        expected_v_cache,
        block_table,
        cache_seqlens,
        window_left=window_left,
        softmax_scale=0.17,
    )

    _assert_close(native, reference)
    torch.testing.assert_close(k_cache, expected_k_cache, atol=0, rtol=0)
    torch.testing.assert_close(v_cache, expected_v_cache, atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["flash", "native"])
@pytest.mark.parametrize("partitions", [[2, 2], [1, 1, 1, 1]])
@torch.inference_mode()
def test_zero_score_chunk_partitions_and_padded_values(backend, partitions):
    from areno.engine.data.rollout_state import InferenceBatchState, payload_to_infer_meta
    from areno.engine.layers.attention_backend.infer import FlashAttnInferBackend

    if backend == "flash":
        pytest.importorskip("flash_attn")
    state = InferenceBatchState([[1, 3, 5, 7]], 1, max_prefill_tokens=partitions[0], kv_block_size=256)
    cache_k = torch.zeros(2, 256, 1, 32, dtype=torch.float16, device="cuda")
    cache_v = torch.zeros_like(cache_k)
    outputs = []
    for count in partitions:
        state.max_prefill_tokens = count
        p = state.build_prefill_payload()
        meta = payload_to_infer_meta(p, torch.device("cuda"))
        q = torch.zeros(1, count, 2, 32, dtype=torch.float16, device="cuda")
        k = q[:, :, :1]
        v = p["input_ids"].cuda().half().view(1, count, 1, 1).expand(1, count, 1, 16)
        outputs.append(FlashAttnInferBackend(backend)(q, k, v, cache_k, cache_v, meta))
    actual = torch.cat(outputs, 1)
    assert actual.shape == (1, 4, 2, 16)
    torch.testing.assert_close(actual[0, :, 0, 0], torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda").half())


@torch.inference_mode()
def test_dense_model_chunked_logits_logprobs_and_graph_decode():
    """Real CUDA Qwen3 adapter with small seeded weights, without downloading a checkpoint."""
    from areno.engine.config import EngineConfig, ModelConfig, RuntimeConfig
    from areno.engine.data.rollout_state import InferenceBatchState, payload_to_infer_meta
    from areno.engine.modeling import build_model_on_device
    from areno.engine.runtime.decode_graph import DecodeGraph
    from areno.engine.runtime.metadata import InferMeta

    pytest.importorskip("flash_attn")
    torch.manual_seed(635)
    device = torch.device("cuda", 0)
    config = ModelConfig(
        model_type="qwen3",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        dtype=torch.float16,
        max_position_embeddings=512,
    )
    model = build_model_on_device(
        EngineConfig(config, devices=[0], role="rollout", runtime=RuntimeConfig(compile_model=False)), device
    ).eval()
    model.set_kv_caches(model.allocate_kv_caches(8, 256, device))
    tokens = torch.randint(1, 128, (257,)).tolist()

    def prefill(budget):
        state = InferenceBatchState(
            [tokens], 4, max_cache_len=512, max_prefill_tokens=budget, kv_block_size=256, num_cache_blocks=7
        )
        while state.has_pending_prompts:
            p = state.build_prefill_payload()
            meta = payload_to_infer_meta(p, device)
            logits = model(
                p["input_ids"].to(device)[None], p["position_ids"].to(device)[None], infer_meta=meta
            ).logits_shard[0, -1]
        return logits.clone(), state

    def decode(state):
        table = torch.tensor([state._seq_to_blocks[0]], device=device, dtype=torch.int32)
        outputs = []
        for step, token in enumerate([11, 17, 23, 29]):
            meta = InferMeta(
                mode="decode",
                cache_seqlens=torch.tensor([len(tokens) + step], device=device, dtype=torch.int32),
                block_table=table,
                recurrent_slots=torch.tensor([state._seq_to_recurrent_slot[0]], device=device),
            )
            outputs.append(
                model(
                    torch.tensor([[token]], device=device),
                    torch.tensor([[len(tokens) + step]], device=device),
                    infer_meta=meta,
                )
                .logits_shard[0, -1]
                .clone()
            )
        return torch.stack(outputs)

    reference, reference_state = prefill(512)
    reference_decode = decode(reference_state)
    for budget in [128, 65, 1]:
        actual, state = prefill(budget)
        torch.testing.assert_close(actual, reference, atol=0.005, rtol=0.02)
        torch.testing.assert_close(
            torch.log_softmax(actual.float(), -1)[[11, 17, 23]],
            torch.log_softmax(reference.float(), -1)[[11, 17, 23]],
            atol=0.005,
            rtol=0.005,
        )
        assert int(actual.argmax()) == int(reference.argmax())
        torch.testing.assert_close(decode(state), reference_decode, atol=0.005, rtol=0.02)
    table = torch.tensor([state._seq_to_blocks[0]], device=device, dtype=torch.int32)
    graph = DecodeGraph(model, 1, 2, 7, 2, device)
    graph.warmup(iterations=2)
    graph.capture()
    fixed_token = torch.tensor([[11]], device=device)
    positions = torch.tensor([[len(tokens)]], device=device)
    lengths = torch.tensor([len(tokens)], device=device, dtype=torch.int32)
    slots = torch.tensor([0], device=device)
    prefill(65)
    meta = InferMeta(mode="decode", cache_seqlens=lengths, block_table=table, recurrent_slots=slots)
    eager = model(fixed_token, positions, infer_meta=meta).logits_shard.clone()
    prefill(65)
    captured = graph.replay_tensors(fixed_token, positions, lengths, table, slots).clone()
    torch.testing.assert_close(captured, eager, atol=0.005, rtol=0.02)


@pytest.mark.parametrize("budget", [128, 65, 1])
@torch.inference_mode()
def test_ling_kda_chunked_outputs_and_recurrent_state(budget):
    from areno.engine.config import ModelConfig
    from areno.engine.runtime.metadata import InferMeta
    from areno.models.bailing_v3.model import BailingKDAAttention

    torch.manual_seed(635)
    device = torch.device("cuda")
    config = ModelConfig(
        model_type="bailing_moe_v3",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        v_head_dim=32,
        dtype=torch.bfloat16,
        kda_safe_gate=True,
        kda_lower_bound=-5,
    )
    with torch.device(device):
        attn = BailingKDAAttention(config, 0).eval()
    for param in attn.parameters():
        torch.nn.init.normal_(param, std=0.1)
    attn.set_state_cache(torch.zeros(2, 2, 32, 32, device=device), torch.zeros(2, 3, 64, 3, device=device))
    hidden = torch.randn(1, 257, 64, device=device, dtype=torch.bfloat16)

    def run(chunk):
        attn.reset_kv_cache()
        outputs = []
        for start in range(0, 257, chunk):
            count = min(chunk, 257 - start)
            meta = InferMeta(
                mode="prefill",
                cu_seqlens=torch.tensor([0, count], device=device, dtype=torch.int32),
                max_seqlen=count,
                block_table=torch.tensor([[0]], device=device, dtype=torch.int32),
                recurrent_slots=torch.tensor([1], device=device),
                cache_seqlens=None if start == 0 else torch.tensor([start], device=device, dtype=torch.int32),
            )
            outputs.append(
                attn(
                    hidden[:, start : start + count],
                    torch.arange(start, start + count, device=device)[None],
                    None,
                    meta,
                )
            )
        return torch.cat(outputs, 1), attn.state_cache.clone(), attn.conv_cache.clone()

    expected = run(257)
    actual = run(budget)
    # BF16 FLA chunk boundaries round local reductions differently. Compare
    # attention outputs and FP32 continuation state separately from MoE logits.
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=0.005, rtol=0.02)
    assert torch.count_nonzero(attn.state_cache[0]) == 0
    assert torch.count_nonzero(attn.conv_cache[0]) == 0


@pytest.mark.parametrize("kv_heads,dim", [(4, 32), (4, 64), (4, 96), (4, 128), (4, 256), (16, 192)])
@pytest.mark.parametrize("window", [None, 17])
def test_bf16_native_packed_paged_bitwise_equivalence(kv_heads, dim, window):
    torch.manual_seed(42)
    lengths = [65, 259]
    q, k, v = [
        torch.randn(sum(lengths), heads, dim, dtype=torch.bfloat16, device="cuda") for heads in (16, kv_heads, kv_heads)
    ]
    bounds = torch.tensor([0, 65, 324], device="cuda", dtype=torch.int32)
    q.requires_grad_()
    k.requires_grad_()
    v.requires_grad_()
    actual = areno_varlen_causal_attention(q, k, v, bounds, window_left=window)
    reference = _varlen_reference(q.float(), k.float(), v.float(), bounds, window_left=window, softmax_scale=dim**-0.5)
    torch.testing.assert_close(actual.float(), reference, rtol=0.012, atol=0.012)
    grad = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (q, k, v), grad)
    expected = torch.autograd.grad(reference, (q, k, v), grad.float())
    for dx, ref in zip(grads, expected, strict=True):
        torch.testing.assert_close(dx.float(), ref.float(), rtol=0.03, atol=0.03)
    with torch.no_grad():
        table = torch.tensor([[1, 3], [2, 0]], device="cuda", dtype=torch.int32)
        kc, vc = [q.new_zeros(4, 256, kv_heads, dim) for _ in range(2)]
        for i, length in enumerate(lengths):
            pos = torch.arange(length - 1, device="cuda")
            start = sum(lengths[:i])
            kc[table[i, pos // 256], pos % 256] = k[start + pos]
            vc[table[i, pos // 256], pos % 256] = v[start + pos]
        last = bounds[1:] - 1
        pos = torch.tensor(lengths, dtype=torch.int32, device="cuda") - 1
        decoded = areno_paged_causal_attention_decode(q[last], k[last], v[last], kc, vc, table, pos, window_left=window)
        torch.testing.assert_close(decoded, actual[last], rtol=0, atol=0)


@pytest.fixture(params=[None, 64 * 1024], ids=["device", "64KiB"])
def native_tile_budget(request, monkeypatch):
    from areno.accel.kernels import attention_tiles, native_attention

    if request.param is not None:
        major = torch.cuda.get_device_capability()[0]
        monkeypatch.setattr(attention_tiles, "_device_limits", lambda device: (major, request.param))
        # A larger GPU could otherwise run the oversized Triton backward unnoticed.
        monkeypatch.setattr(native_attention, "_backward", None)


@pytest.mark.usefixtures("native_tile_budget")
@pytest.mark.parametrize("cache_blocks", [16, 32])
@pytest.mark.parametrize("dim,scale", [(256, None), (512, 1.0)])
def test_native_attention_packed_matches_every_decode_row(cache_blocks, dim, scale):
    # Cover Qwen3.5 TP2 and Gemma global heads under both paged decode dispatches.
    torch.manual_seed(123)
    length, page = 256, 16
    q, k, v = [torch.randn(length, heads, dim, device="cuda", dtype=torch.bfloat16) for heads in (8, 2, 2)]
    bounds = torch.tensor([0, length], device=q.device, dtype=torch.int32)
    expected = areno_varlen_causal_attention(q, k, v, bounds, softmax_scale=scale)
    table = torch.arange(cache_blocks, device=q.device, dtype=torch.int32)[None, :]
    kc, vc = [q.new_empty(cache_blocks, page, 2, dim) for _ in range(2)]
    rows = []
    for pos in range(length):
        row = slice(pos, pos + 1)
        rows.append(
            areno_paged_causal_attention_decode(
                q[row], k[row], v[row], kc, vc, table, bounds.new_tensor([pos]), softmax_scale=scale
            )
        )
    torch.testing.assert_close(torch.cat(rows), expected, atol=0, rtol=0)


@pytest.mark.usefixtures("native_tile_budget")
@pytest.mark.parametrize(
    "dim,value_dim,kv,window", [(256, 256, 4, None), (192, 128, 16, None), (512, 512, 2, None), (256, 256, 2, 17)]
)
def test_packed_native_training_gradients(dim, value_dim, kv, window):
    from areno.accel.kernels.native_attention import PackedAttention

    torch.manual_seed(91)
    q, k, v = [
        torch.randn(113, h, d, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        for h, d in [(16, dim), (kv, dim), (kv, value_dim)]
    ]
    cu = torch.tensor([0, 47, 113], device=q.device, dtype=torch.int32)
    actual = PackedAttention.apply(q, k, v, cu, -1 if window is None else window, dim**-0.5)
    ref = _varlen_reference(q.float(), k.float(), v.float(), cu, window_left=window, softmax_scale=dim**-0.5)
    torch.testing.assert_close(actual.float(), ref, atol=0.012, rtol=0.012)
    g = torch.randn_like(actual)
    for got, want in zip(
        torch.autograd.grad(actual, (q, k, v), g), torch.autograd.grad(ref, (q, k, v), g.float()), strict=True
    ):
        torch.testing.assert_close(got.float(), want.float(), atol=0.04, rtol=0.04)


def test_fixed_native_tiles_match_packed_attention_at_decode_boundaries():
    from areno.engine.layers.attention_backend.infer import build_infer_attention_backend
    from areno.engine.layers.attention_backend.train import build_train_attention_backend
    from areno.engine.runtime.metadata import InferMeta, TrainMeta

    torch.manual_seed(79)
    length, page, blocks, heads, dim = 705, 16, 64, 12, 64
    q, k, v = [torch.randn(1, length, heads, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    bounds = torch.tensor([0, length], device=q.device, dtype=torch.int32)
    train = build_train_attention_backend("native", fixed_native_tiles=True)
    decode = build_infer_attention_backend("native", fixed_native_tiles=True)
    packed = train(q, k, v, TrainMeta(cu_seqlens=bounds, max_seqlen=length))
    table = torch.arange(blocks, device=q.device, dtype=torch.int32)[None, :]
    k_cache, v_cache = [q.new_empty((blocks, page, heads, dim)) for _ in range(2)]
    k_cache.view(-1, heads, dim)[:length].copy_(k[0])
    v_cache.view(-1, heads, dim)[:length].copy_(v[0])
    for pos in (0, 15, 16, 63, 64, 255, 256, 511, 512, length - 1):
        row = slice(pos, pos + 1)
        meta = InferMeta(mode="decode", block_table=table, cache_seqlens=bounds.new_tensor([pos]))
        decoded = decode(q[:, row], k[:, row], v[:, row], k_cache, v_cache, meta)
        torch.testing.assert_close(decoded, packed[:, row], atol=0, rtol=0)


@pytest.mark.parametrize("kda", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_delta_packed_gradients(kda, dtype):
    from areno.accel.native_delta import _differentiable_block, _TrainDelta

    torch.manual_seed(91)
    n, h, d = 39, 4, 32

    def random(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    q, k, v, a, b, decay, bias = xs = [
        random(*shape)
        for shape in [
            (1, n, 4 if kda else 2, d),
            (1, n, 4 if kda else 2, d),
            (1, n, h, d),
            (1, n, h, d) if kda else (1, n, h),
            (1, n, h),
            (h,),
            (h * d if kda else h,),
        ]
    ]
    if dtype == torch.bfloat16:
        q, k, v, a, b = [x.detach().to(dtype).requires_grad_() for x in xs[:5]]
        xs = [q, k, v, a, b, decay, bias]
    bound = -5 if kda else None
    cu = torch.tensor([0, 4, n], device=q.device, dtype=torch.int32)
    out = _TrainDelta.apply(*xs, cu, bound)
    ref = []
    for lo, hi in [(0, 4), (4, n)]:
        y, _ = _differentiable_block(*(x[0, lo:hi] for x in xs[:5]), decay, bias, v.new_zeros(h, d, d), bound)
        ref.append(y)
    ref = torch.cat(ref)[None]
    g = torch.randn_like(out)
    torch.testing.assert_close(
        out.float(),
        ref.float(),
        atol=0.008 if dtype == torch.bfloat16 else 1e-5,
        rtol=0.008 if dtype == torch.bfloat16 else 1e-4,
    )
    for got, want in zip(torch.autograd.grad(out, xs, g), torch.autograd.grad(ref, xs, g.float()), strict=True):
        torch.testing.assert_close(
            got, want, atol=0.025 if dtype == torch.bfloat16 else 2e-5, rtol=0.025 if dtype == torch.bfloat16 else 2e-4
        )


def test_native_routed_expert_gradients():
    from areno.accel.kernels.fused_moe import NativeSiluExperts
    from areno.accel.ops import FusedMoeConfig

    torch.manual_seed(36)
    tokens, hidden, ffn, experts, topk = 37, 64, 32, 5, 2
    config = FusedMoeConfig(experts, hidden, ffn, topk, routed_scaling_factor=1.25)
    inputs = [
        (torch.randn(shape, device="cuda", dtype=torch.bfloat16) * scale).requires_grad_()
        for shape, scale in [((tokens, hidden), 1), ((experts, 2 * ffn, hidden), 0.1), ((experts, hidden, ffn), 0.1)]
    ]
    ids = torch.rand(tokens, experts - 1, device="cuda").topk(topk).indices
    weights = torch.rand_like(ids, dtype=torch.float32).requires_grad_()
    output = NativeSiluExperts.apply(*inputs, weights, ids, config)
    x, w1, w2 = [t.detach().float().requires_grad_() for t in inputs]
    route = weights.detach().requires_grad_()
    gate, up = torch.einsum("mkrh,mh->mkr", w1[ids], x).to(inputs[0].dtype).float().chunk(2, -1)
    act = (torch.nn.functional.silu(gate) * up).to(inputs[0].dtype).float()
    projected = torch.einsum("mkhr,mkr->mkh", w2[ids], act)
    ref = (projected * route[..., None]).to(inputs[0].dtype).float().sum(1) * config.routed_scaling_factor
    g = torch.randn_like(output)
    torch.testing.assert_close(output.float(), ref, atol=0.01, rtol=0.01)
    grads = torch.autograd.grad(output, (*inputs, weights), g)
    expected = torch.autograd.grad(ref, (x, w1, w2, route), g.float())
    for actual, reference in zip(grads, expected, strict=True):
        torch.testing.assert_close(actual.float(), reference, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_head_scores_and_derivatives(dtype):
    from areno.accel.kernels.invariant_linear import InvariantLinear
    from areno.engine.runtime.logprobs import _NativePackedLogprobs, _VocabParallelSelectedLogprobs

    torch.manual_seed(18)
    x = torch.randn(260, 32, device="cuda", dtype=dtype).requires_grad_()
    w = torch.randn(2560, 32, device="cuda", dtype=dtype).requires_grad_()
    labels = torch.randint(w.shape[0], (x.shape[0],), device="cuda")
    ref = _VocabParallelSelectedLogprobs.apply(InvariantLinear.apply(x, w, None), labels, 0, None, 1)
    scored = _NativePackedLogprobs.apply(x, w, labels, 128)
    torch.testing.assert_close(scored, ref, atol=0, rtol=0)
    dout = torch.randn_like(scored) / 8
    dout[:97] = 0
    for gradient in [torch.zeros_like(dout), dout]:
        actual = torch.autograd.grad(scored, (x, w), gradient, retain_graph=True)
        expected = torch.autograd.grad(ref, (x, w), gradient, retain_graph=True)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, atol=0.005 if dtype == torch.bfloat16 else 1e-5, rtol=0.01)


def test_native_router_large_packed_batch():
    from areno.accel.kernels.invariant_linear import InvariantLinear

    w = torch.randn(128, 1536, device="cuda", dtype=torch.float32)
    x = torch.randn(82560, 1536, device="cuda", dtype=w.dtype)
    actual = InvariantLinear.apply(x, w, None)
    expected = torch.cat([InvariantLinear.apply(chunk, w, None) for chunk in x.split(32768)])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_native_projection_across_large_matrix_boundary():
    from areno.accel.kernels.invariant_linear import InvariantLinear

    torch.manual_seed(314)
    w = torch.randn(1536, 1536, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(4099, 1536, device="cuda", dtype=w.dtype)
    actual = InvariantLinear.apply(x, w, None)
    for index in (0, 9, 2047, 2048, 4095, 4096, 4098):
        single = InvariantLinear.apply(x[index : index + 1], w, None)
        torch.testing.assert_close(single[0], actual[index], atol=0, rtol=0)


@pytest.mark.parametrize("sizes", [[257], [0, 65, 1, 0, 191]])
def test_native_delta_conv_gradients(sizes):
    from areno.accel.conv import areno_packed_depthwise_causal_conv1d_silu
    from areno.accel.kernels.native_delta_conv import native_packed_conv

    torch.manual_seed(55)
    x = torch.randn(1, sum(sizes), 192, dtype=torch.bfloat16, device="cuda")[..., :127].requires_grad_()
    w = torch.randn(127, 1, 4, device="cuda", requires_grad=True)
    cu = torch.tensor([0, *sizes], device="cuda").cumsum(0, dtype=torch.int32)
    ref = areno_packed_depthwise_causal_conv1d_silu(x, w, cu)
    y = native_packed_conv(x, w, cu)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    g = torch.randn_like(y)
    actual = torch.autograd.grad(y, (x, w), g)
    expected = torch.autograd.grad(ref, (x, w), g)
    torch.testing.assert_close(actual[0], expected[0], atol=0.004, rtol=0.005)
    torch.testing.assert_close(actual[1], expected[1], atol=0.0001, rtol=0.0001)

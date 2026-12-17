"""CUDA kernels and real-model integration for saved-activation compression."""

import gc
from types import SimpleNamespace

import pytest
import torch

from areno.engine.config import ModelConfig
from areno.engine.layers.attention_backend.train import deterministic_flash_backward
from areno.engine.parallel.context import TPContext, get_tp_context, set_tp_context
from areno.engine.runtime.activation_compression import (
    UNCOMPRESSED,
    ActivationCompressor,
    dequantize,
    quantize,
    relative_error,
    stored_bytes,
)
from areno.engine.runtime.logprobs import packed_next_token_logprobs_from_hidden
from areno.engine.runtime.metadata import TrainMeta
from areno.models.registry import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="activation compression kernels require CUDA")


@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("bits", [8, 4, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(3, 64), (5, 70), (4097, 1088), (7, 3, 8192)])
def test_kernel_matches_torch_path_bit_for_bit_cuda(stochastic, bits, dtype, shape):
    generator = torch.Generator(device="cuda").manual_seed(bits)
    x = torch.randn(shape, device="cuda", generator=generator) * 3 + 0.5
    x[..., 5] *= 300
    x = x.to(dtype)
    kernel = quantize(x, bits, stochastic=stochastic, seed=99, use_kernel=True)
    reference = quantize(x, bits, stochastic=stochastic, seed=99, use_kernel=False)
    for name in ("codes", "minimum", "scale", "outlier_index", "outliers"):
        assert torch.equal(getattr(kernel, name), getattr(reference, name)), name
    assert torch.equal(dequantize(kernel, use_kernel=True), dequantize(reference, use_kernel=False))


def _tiny_qwen3(attn_backend: str):
    config = ModelConfig(
        model_type="qwen3",
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        qk_norm=True,
        dtype=torch.bfloat16,
        sequence_parallel=False,
        attn_backend=attn_backend,
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = build_model(config).cuda().train()
    finally:
        torch.set_default_dtype(previous)
    torch.manual_seed(5)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.fill_(1.0)
            else:
                param.normal_(0, 0.02)
    return model


def _attn_backends():
    # Evaluated at collection, so it must not touch CUDA on hosts without GPUs.
    backends = ["native"]
    if not torch.cuda.is_available():
        return backends
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return backends
    if torch.cuda.get_device_capability() >= (8, 0):
        backends.append("flash")
    return backends


@pytest.fixture(autouse=True)
def single_rank():
    previous = get_tp_context()
    set_tp_context(TPContext(0, 1, torch.device("cuda", 0), None))
    yield
    set_tp_context(previous)


def _gradients(model, compressor, plan, *, checkpointing, mst_chunk=256, seed=3):
    tokens = torch.randint(512, (1, 1200), device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
    cu = torch.tensor([0, 1, 500, 1200], device="cuda", dtype=torch.int32)
    meta = TrainMeta(
        cu_seqlens=cu, max_seqlen=700, packed=True, activation_checkpointing=checkpointing, mst_chunk_size=mst_chunk
    )
    model.zero_grad(set_to_none=True)
    with compressor.capture(plan):
        out = model(tokens, train_meta=meta, defer_lm_head=True)
    logps = packed_next_token_logprobs_from_hidden(out.hidden_states, tokens, cu, model.lm_head, chunk_size=256)
    upstream = torch.linspace(-1, 1, logps.numel(), device="cuda")
    (logps * upstream).mean().backward()
    return [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]


@pytest.mark.parametrize("attn_backend", _attn_backends())
@pytest.mark.parametrize("checkpointing", [True, False])
@pytest.mark.parametrize("offload", ["0", None])
def test_real_model_backward_with_compressed_slots_cuda(attn_backend, checkpointing, offload, monkeypatch):
    # Both decoder offload settings: off, and the default that moves stored slots to host memory.
    if offload is None:
        monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS", raising=False)
    else:
        monkeypatch.setenv("ARENO_OFFLOAD_ACTIVATIONS", offload)
    model = _tiny_qwen3(attn_backend)
    compressor = ActivationCompressor(model)
    with deterministic_flash_backward():
        exact = _gradients(model, compressor, None, checkpointing=checkpointing)
        record = compressor.last_capture
        slots = len(record.signatures)
        if checkpointing:
            # One boundary per decoder layer plus the final norm input.
            assert slots == model.config.num_hidden_layers + 1
        else:
            assert slots > 2 * model.config.num_hidden_layers
        compressor.signatures = list(record.signatures)
        again = _gradients(model, compressor, [UNCOMPRESSED] * slots, checkpointing=checkpointing)
        eight = _gradients(model, compressor, [8] * slots, checkpointing=checkpointing)
        four = _gradients(model, compressor, [4] * slots, checkpointing=checkpointing)
    stats = compressor.last_capture.stats
    assert stats.compressed_slots == slots and stats.plan_misses == 0
    assert stats.stored_bytes < stats.saved_bytes
    assert relative_error(again, exact) < 2e-3
    assert relative_error(eight, exact) < 0.05
    assert relative_error(eight, exact) < relative_error(four, exact)


def test_compressed_forward_saves_less_and_backward_releases_everything_cuda(monkeypatch):
    # Compression alone first: the default decoder offload would also move the
    # exact pass's BF16 slots to host memory.
    monkeypatch.setenv("ARENO_OFFLOAD_ACTIVATIONS", "0")
    model = _tiny_qwen3("native")
    compressor = ActivationCompressor(model)
    tokens = torch.randint(512, (1, 4096), device="cuda")
    cu = torch.tensor([0, 2048, 4096], device="cuda", dtype=torch.int32)

    def forward_memory(plan):
        meta = TrainMeta(cu_seqlens=cu, max_seqlen=2048, packed=True, activation_checkpointing=True, mst_chunk_size=256)
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        with compressor.capture(plan):
            out = model(tokens, train_meta=meta, defer_lm_head=True)
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated() - before
        out.hidden_states.float().square().mean().backward()
        del out
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize()
        return held, torch.cuda.memory_allocated() - before

    forward_memory(None)  # allocate lazy library workspaces first
    exact_held, exact_left = forward_memory(None)
    compressor.signatures = list(compressor.last_capture.signatures)
    slots = len(compressor.signatures)
    for _ in range(2):  # the first compressed pass also compiles the kernels
        held, left = forward_memory([8] * slots)
    stats = compressor.last_capture.stats
    saved, stored = stats.saved_bytes, stats.stored_bytes
    assert stored < 0.6 * saved
    # Live forward memory falls by the saved-activation bytes compression removed.
    assert held <= exact_held - 0.9 * (saved - stored)
    assert left == exact_left == 0
    # With the default decoder offload the compressed layer boundaries leave the GPU too.
    monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS")
    offloaded_held, offloaded_left = forward_memory([8] * slots)
    moved = compressor.last_capture.stats.offloaded_bytes
    assert moved > 0 and offloaded_held <= held - 0.9 * moved
    assert offloaded_left == 0


@pytest.mark.parametrize("checkpointing", [True, False])
@pytest.mark.parametrize("offload", ["0", None])
def test_calibration_keeps_the_real_model_within_budget_or_falls_back_cuda(checkpointing, offload, monkeypatch):
    # Without checkpointing the default offload also makes slots of tensors that share
    # storage with attention outputs; calibration measures whichever slots there are.
    if offload is None:
        monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS", raising=False)
    else:
        monkeypatch.setenv("ARENO_OFFLOAD_ACTIVATIONS", offload)
    model = _tiny_qwen3("native")
    for budget in (0.01, 1e-7):
        compressor = ActivationCompressor(model, error_budget=budget)

        def run(seed):
            return lambda plan: _gradients(model, compressor, plan, checkpointing=checkpointing, seed=seed)

        metrics = compressor.calibrate(run(3), run(4))
        if metrics["actc_uncompressed_fallback"] == 1.0:
            assert compressor.plan == [UNCOMPRESSED] * len(compressor.plan)
        else:
            assert budget == 0.01 and any(bits != UNCOMPRESSED for bits in compressor.plan)
            assert compressor.calibration["calibration_error"] <= budget
            assert compressor.calibration["held_out_error"] <= budget
    assert metrics["actc_uncompressed_fallback"] == 1.0  # nothing fits 1e-7


@pytest.mark.parametrize("attn_backend", _attn_backends())
def test_default_offload_moves_compressed_boundaries_with_the_same_gradients_cuda(attn_backend, monkeypatch):
    model = _tiny_qwen3(attn_backend)

    def run(setting):
        if setting is None:
            monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS", raising=False)
        else:
            monkeypatch.setenv("ARENO_OFFLOAD_ACTIVATIONS", setting)
        # A fresh compressor per arm: the same seed and capture count give the same codes.
        compressor = ActivationCompressor(model, seed=3)
        _gradients(model, compressor, None, checkpointing=True)
        compressor.signatures = list(compressor.last_capture.signatures)
        grads = _gradients(model, compressor, [8] * len(compressor.signatures), checkpointing=True)
        return grads, compressor.last_capture

    with deterministic_flash_backward():
        resident, kept = run("0")
        offloaded, moved = run(None)
    # With checkpointing the decoder layers save only their boundaries, the same slots either way.
    assert kept.stats.offloaded_bytes == 0 and moved.stats.plan_misses == 0
    assert moved.signatures == kept.signatures and moved.stats.stored_bytes == kept.stats.stored_bytes
    # Every boundary goes to host memory; the final norm input, saved after the loop, stays.
    last = stored_bytes(moved.numels[-1], moved.element_sizes[-1], moved.signatures[-1][2], 8)
    assert moved.stats.offloaded_bytes == moved.stats.stored_bytes - last
    # Embedding and RMSNorm weight gradients accumulate with atomics; projections repeat exactly.
    nondeterministic = {i for i, (name, _) in enumerate(model.named_parameters()) if "embed" in name or "norm" in name}
    for index, (a, b) in enumerate(zip(offloaded, resident)):
        if index not in nondeterministic and a is not None:
            assert torch.equal(a, b)


@pytest.mark.parametrize("attn_backend", _attn_backends())
def test_calibration_backward_repeats_gradients_exactly_cuda(attn_backend):
    # Calibration switches FlashAttention to its deterministic backward; the
    # native training kernel repeats its gradients without a switch.
    model = _tiny_qwen3(attn_backend)
    compressor = ActivationCompressor(model)
    with deterministic_flash_backward():
        first = _gradients(model, compressor, None, checkpointing=True)
        second = _gradients(model, compressor, None, checkpointing=True)
    # Embedding and RMSNorm weight gradients still accumulate with atomics;
    # they are leaves, so every projection gradient must repeat exactly.
    nondeterministic = {i for i, (name, _) in enumerate(model.named_parameters()) if "embed" in name or "norm" in name}
    for index, (a, b) in enumerate(zip(first, second)):
        if index not in nondeterministic and a is not None:
            assert torch.equal(a, b)


@pytest.mark.parametrize("checkpointing", [True, False])
def test_rlcd_stage_two_compresses_only_the_training_forward_cuda(checkpointing, monkeypatch):
    """#718's no-grad reference forward stays exact next to compression and the default offload."""
    from areno.engine import training
    from tests.test_activation_compression_cpu import _rlcd_pack

    def loss_fn(pack, logprobs):
        # The loss sums log-probs per sequence with scatter_add_, whose CUDA atomics change the last
        # bits between runs: enough to move every BF16 gradient. Make the sums repeat exactly.
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            return pack["_loss_fn"](pack, logprobs)
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS", raising=False)
    model = _tiny_qwen3("native")
    worker = SimpleNamespace(
        device=torch.device("cuda", 0),
        config=SimpleNamespace(
            runtime=SimpleNamespace(activation_checkpointing=checkpointing),
            model=SimpleNamespace(model_type="qwen3"),
            effective_sequence_parallel=False,
        ),
        loss_fn=loss_fn,
    )
    # As after some stage-2 updates: the actor no longer equals its reference snapshot.
    snapshot = {name: param.detach() * 1.01 for name, param in model.named_parameters()}

    def backward(compressor, stage, plan="current"):
        manager = training.TrainingManager(worker)
        manager.activation_compression = compressor
        manager._rlcd_reference = dict(snapshot)
        model.zero_grad(set_to_none=True)
        packed, *_ = manager._backward_microbatch(model, _rlcd_pack(stage, seed=1), grad_scale=1, plan=plan)
        grads = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]
        return grads, packed.get("_rlcd_reference"), packed.get("_rlcd_actions")

    exact, reference, actions = backward(None, 2)
    compressor = ActivationCompressor(model, seed=3)
    backward(compressor, 1, plan=None)
    stage_one = compressor.last_capture.signatures
    kept, *_ = backward(compressor, 2, plan=None)
    # The reference forward saves nothing for backward and adds no slots.
    assert compressor.last_capture.signatures == stage_one
    nondeterministic = {i for i, (name, _) in enumerate(model.named_parameters()) if "embed" in name or "norm" in name}
    for index, (a, b) in enumerate(zip(kept, exact)):
        if index not in nondeterministic and a is not None:
            assert torch.equal(a, b)
    compressor.signatures = list(stage_one)
    eight, eight_reference, eight_actions = backward(compressor, 2, plan=[8] * len(stage_one))
    stats = compressor.last_capture.stats
    assert stats.compressed_slots == len(stage_one) and stats.plan_misses == 0 and stats.offloaded_bytes > 0
    # Compression changes no forward value, so both log-prob terms stay bit-identical.
    assert torch.equal(eight_reference, reference) and torch.equal(eight_actions, actions)
    assert 0 < relative_error(eight, exact) < 0.1

"""CPU tests for adaptive saved-activation compression.

Every test here runs on tiny CPU tensors without any compiled extension:
the pack/unpack hooks, the calibration loop and the trainer wiring are all
pure PyTorch. GPU-only checks (real model training, CUDA memory) live in
``examples/activation_compression/``.
"""

from __future__ import annotations

import gc
import json
import math
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from areno.api.trainer_config import TrainerConfig
from areno.engine.config import EngineConfig, ModelConfig, RuntimeConfig
from areno.engine.runtime import activation_compression as ac

# -- helpers ---------------------------------------------------------------


def _expected_sizes(shape, dtype, bits, outlier_divisor=ac.OUTLIER_DIVISOR):
    """Independently computed stored-byte breakdown for a contiguous tensor."""

    numel = math.prod(shape)
    group = ac.GROUP_SIZE
    groups = math.ceil(numel / group)
    padded = groups * group
    channels = shape[-1] if len(shape) >= 2 else 0
    outlier_k = (
        channels // outlier_divisor
        if outlier_divisor > 0 and channels >= outlier_divisor and channels % group == 0
        else 0
    )
    rows = numel // channels if outlier_k else 0
    elem = torch.empty(0, dtype=dtype).element_size()
    codes = padded * bits // 8
    scales = groups * 2 * 4
    outliers = outlier_k * rows * elem + outlier_k * 4
    return {
        "codes_bytes": codes,
        "scale_bytes": scales,
        "outlier_bytes": outliers,
        "stored_bytes": codes + scales + outliers,
        "workspace_bytes": padded * 4,
        "raw_bytes": numel * elem,
        "outlier_k": outlier_k,
    }


def _reference_decode(packed: ac.PackedActivation) -> torch.Tensor:
    """Decode ``packed`` with plain Python bit twiddling, independent of dequantize()."""

    bits = packed.bits
    values = packed.codes.tolist()
    if bits == 8:
        codes = values
    else:
        per_byte = 8 // bits
        mask = (1 << bits) - 1
        codes = []
        for byte in values:
            for column in range(per_byte):
                codes.append((byte >> (column * bits)) & mask)
    groups = packed.minimum.numel()
    group_size = packed.group_size
    total = groups * group_size
    assert len(codes) >= total
    code_t = torch.tensor(codes[:total], dtype=torch.float32).view(groups, group_size)
    decoded = code_t * packed.step.unsqueeze(1)
    decoded = decoded + packed.minimum.unsqueeze(1)
    out = decoded.view(-1)[: packed.numel].view(packed.shape).to(packed.dtype)
    if packed.outliers is not None and packed.outlier_index is not None:
        rows = packed.numel // packed.shape[-1]
        out.view(rows, packed.shape[-1])[:, packed.outlier_index.long()] = packed.outliers
    return out


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(64, 128)
        self.l2 = nn.Linear(128, 64)

    def forward(self, h):
        h = torch.relu(self.l1(h))
        return torch.tanh(self.l2(h))


# -- quantization ----------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_quantize_matches_independent_reference_decode(bits):
    torch.manual_seed(11)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    x[:, 7] *= 400.0
    packed = ac.quantize(x, bits)
    rebuilt = ac.dequantize(packed)
    reference = _reference_decode(packed)
    assert rebuilt.shape == x.shape and rebuilt.dtype == x.dtype
    assert torch.equal(rebuilt, reference)
    assert torch.equal(rebuilt[:, 7], x[:, 7])  # outlier channel kept bit-exact


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_quantize_byte_accounting_matches_format(bits):
    for shape, dtype in [((32, 1024), torch.bfloat16), ((17, 1024), torch.float32), ((9, 512), torch.float16)]:
        x = torch.randn(shape, dtype=dtype)
        x[:, 3] *= 300.0
        packed = ac.quantize(x, bits)
        expected = _expected_sizes(shape, dtype, bits)
        assert packed.codes_bytes == expected["codes_bytes"]
        assert packed.scale_bytes == expected["scale_bytes"]
        assert packed.outlier_bytes == expected["outlier_bytes"]
        assert packed.stored_bytes == expected["stored_bytes"]
        assert packed.workspace_bytes == expected["workspace_bytes"]
        assert packed.stored_bytes < expected["raw_bytes"], "stored bytes must beat BF16/FP16/FP32"
        assert packed.outlier_index.numel() == expected["outlier_k"]


def test_outlier_channels_are_the_largest_absolute_columns():
    torch.manual_seed(3)
    x = torch.randn(12, 256, dtype=torch.bfloat16)
    x[:, 5] *= 200.0
    x[:, 200] *= 200.0
    packed = ac.quantize(x, 4)
    column_max = x.abs().amax(dim=0).float()
    expected = torch.topk(column_max, 4).indices.sort().values
    assert torch.equal(packed.outlier_index.long(), expected)
    assert {5, 200}.issubset(set(packed.outlier_index.tolist()))


def test_padded_and_odd_shapes_roundtrip():
    torch.manual_seed(5)
    for shape in [(5, 96), (3, 7, 5), (129,)]:
        x = torch.randn(shape)
        for bits in (8, 4, 2):
            packed = ac.quantize(x, bits)
            rebuilt = ac.dequantize(packed)
            assert rebuilt.shape == shape and rebuilt.dtype == x.dtype
            assert torch.equal(rebuilt, _reference_decode(packed))
            assert torch.isfinite(rebuilt).all()


def test_constant_and_zero_groups_are_exact():
    for value in (0.0, 2.5, -4.0):
        x = torch.full((16, 128), value, dtype=torch.bfloat16)
        for bits in (8, 4, 2):
            assert torch.equal(ac.quantize_dequantize(x, bits), x)


def test_stochastic_rounding_is_unbiased_and_deterministic():
    # Group range [0, 15] puts every other value exactly halfway between codes;
    # unbiased rounding must split those errors evenly to either side.
    group = torch.tensor([0.0, 15.0] + [float(k) + 0.5 for k in range(15)] + [0.5] * 47, dtype=torch.float32)
    assert group.numel() == 64
    # 32 columns stay below OUTLIER_DIVISOR, so no value is pulled out as an outlier.
    x = group.repeat(64, 1).reshape(128, 32)
    assert x.shape == (128, 32) and x.reshape(-1, 64).shape == (64, 64)
    first = ac.quantize(x, 4, seed=7)
    second = ac.quantize(x, 4, seed=7)
    assert torch.equal(first.codes, second.codes)
    errors = ac.dequantize(first) - x
    assert abs(float(errors.mean())) < 0.02
    assert float(errors.abs().mean()) == pytest.approx(62 / 64 * 0.5, abs=0.01)


def test_quantize_rejects_invalid_inputs():
    with pytest.raises(TypeError):
        ac.quantize(torch.ones(8, 64, dtype=torch.int32), 4)
    with pytest.raises(ValueError):
        ac.quantize(torch.ones(8, 64), 3)
    with pytest.raises(ValueError):
        ac.quantize(torch.empty(0), 4)
    with pytest.raises(ValueError):
        ac.quantize(torch.ones(8, 64), 4, group_size=12)
    with pytest.raises(ValueError):
        ac.quantize(torch.ones(8, 64), 4, outlier_divisor=-1)
    with pytest.raises(ValueError):
        ac.quantize(torch.ones(8, 64), 4, outlier_divisor=True)
    with pytest.raises(ValueError, match="outlier_divisor"):
        ac.quantize(torch.ones(8, 64), 4, outlier_divisor=1)


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_outlier_divisor_parameterizes_exact_channels_and_bytes(bits):
    torch.manual_seed(12)
    x = torch.randn(12, 256, dtype=torch.bfloat16)
    x[:, 5] *= 200.0
    x[:, 200] *= 200.0
    packed_off = ac.quantize(x, bits, outlier_divisor=0)
    packed_32 = ac.quantize(x, bits, outlier_divisor=32)
    assert packed_off.outlier_index is None and packed_off.outliers is None
    assert packed_off.outlier_bytes == 0 and packed_off.outlier_divisor == 0
    assert packed_32.outlier_index.numel() == 8 and packed_32.outlier_divisor == 32
    expected = torch.topk(x.abs().amax(dim=0).float(), 8).indices.sort().values
    assert torch.equal(packed_32.outlier_index.long(), expected)
    rebuilt_32 = ac.dequantize(packed_32)
    assert torch.equal(rebuilt_32, _reference_decode(packed_32))
    assert torch.equal(rebuilt_32[:, expected], x[:, expected])
    expected_off = _expected_sizes(tuple(x.shape), x.dtype, bits, outlier_divisor=0)
    expected_32 = _expected_sizes(tuple(x.shape), x.dtype, bits, outlier_divisor=32)
    assert packed_off.stored_bytes == expected_off["stored_bytes"]
    assert packed_32.stored_bytes == expected_32["stored_bytes"]
    assert packed_off.stored_bytes < ac.quantize(x, bits).stored_bytes < packed_32.stored_bytes


def test_outlier_divisor_default_matches_legacy_64_and_large_divisor_disables():
    torch.manual_seed(13)
    x = torch.randn(8, 128, dtype=torch.float32)
    x[:, 3] *= 300.0
    legacy = ac.quantize(x, 4)
    explicit = ac.quantize(x, 4, outlier_divisor=64)
    assert torch.equal(legacy.codes, explicit.codes)
    assert torch.equal(legacy.minimum, explicit.minimum)
    assert torch.equal(legacy.step, explicit.step)
    assert torch.equal(legacy.outlier_index, explicit.outlier_index)
    assert torch.equal(legacy.outliers, explicit.outliers)
    assert legacy.outlier_divisor == 64 and explicit.outlier_divisor == 64
    none_extracted = ac.quantize(x, 4, outlier_divisor=512)
    assert none_extracted.outlier_index is None and none_extracted.outliers is None
    assert torch.equal(
        ac.quantize_dequantize(x, 4, outlier_divisor=32),
        ac.dequantize(ac.quantize(x, 4, outlier_divisor=32)),
    )


def test_non_contiguous_input_is_copied_not_mutated():
    x = torch.randn(64, 8).t()
    assert not x.is_contiguous()
    snapshot = x.clone()
    packed = ac.quantize(x, 4)
    assert torch.equal(x, snapshot)
    assert packed.shape == tuple(x.shape)


# -- hooks -----------------------------------------------------------------


def test_capture_compresses_saves_and_restores_gradients():
    torch.manual_seed(0)
    model = _TinyNet()
    batch = torch.randn(256, 64)
    expected_out = model(batch)
    expected_out.sum().backward()
    baseline = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model, override=lambda index: 8) as state:
        out = model(batch)
    # l1 input, l2 input (shared with the relu output) and the tanh output.
    assert len(state.slots) == 3
    assert [slot.bits for slot in state.slots] == [8, 8, 8]
    assert all(slot.stored_bytes < slot.raw_bytes for slot in state.slots)
    out.sum().backward()
    for name, parameter in model.named_parameters():
        error = torch.linalg.vector_norm(parameter.grad.float() - baseline[name].float())
        scale = torch.linalg.vector_norm(baseline[name].float())
        assert float(error / scale) < 0.06  # 8-bit: cancellation across samples amplifies the tail a little
    stats = compressor.last_stats
    assert stats["actc_slots"] == 3.0
    assert stats["actc_slots_compressed"] == 3.0
    assert stats["actc_stored_bytes"] < stats["actc_raw_bytes"]
    assert stats["actc_ratio"] == pytest.approx(stats["actc_stored_bytes"] / stats["actc_raw_bytes"])
    assert stats["actc_workspace_bytes"] > 0


def test_override_uncompressed_reproduces_exact_gradients():
    torch.manual_seed(1)
    model = _TinyNet()
    batch = torch.randn(256, 64)
    model(batch).sum().backward()
    baseline = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model, override=lambda index: ac.UNCOMPRESSED) as state:
        out = model(batch)
    assert [slot.bits for slot in state.slots] == [ac.UNCOMPRESSED] * 3
    assert all(slot.stored_bytes == slot.raw_bytes for slot in state.slots)
    out.sum().backward()
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.grad, baseline[name])
    assert compressor.last_stats["actc_slots_compressed"] == 0.0


def test_weights_buffers_and_small_or_integer_saves_are_excluded():
    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(128, 64))
            self.register_buffer("table", torch.randn(64))
            self.register_buffer("big_table", torch.randn(8, 512))

        def forward(self, x):
            # int + 1-D + small saves, a buffer save and a parameter save.
            index = torch.arange(x.shape[0])
            scale = x.abs().mean(dim=-1)
            small = (x[:, :8] * 2.0).sum()
            return (x @ self.weight.t()).sum() + index.float().sum() + scale.sum() + small + self.big_table.sum()

    model = Mixed()
    torch.manual_seed(2)
    x = torch.randn(128, 64)

    captured: list[tuple[tuple[int, ...], str]] = []
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model, override=lambda index: 8) as state:
        out = model(x)
    out.backward()
    captured = [(slot.shape, slot.dtype) for slot in state.slots]
    assert captured == [((128, 64), "float32")], "only the eligible forward activation is compressed"
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad).all()


def test_saved_uncompressed_context_keeps_tensors_out_of_slots():
    class AttentionLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(64, 64, bias=False)

        def forward(self, x):
            attr = self.q(x)
            with ac.saved_uncompressed():
                kernel_like = attr * attr
            return kernel_like.sum(dim=-1)

    model = AttentionLike()
    x = torch.randn(256, 64)
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model, override=lambda index: 4) as state:
        out = model(x)
    out.sum().backward()
    # Only the linear's saved input (256, 64) is a slot; the squared tensor
    # saved inside saved_uncompressed() is not.
    assert [(slot.shape, slot.bits) for slot in state.slots] == [((256, 64), 4)]


def test_same_tensor_saved_twice_uses_one_slot():
    class Twice(nn.Module):
        def forward(self, h):
            y = h * 3.0
            return (y * y).sum()  # mul saves the same tensor twice

    compressor = ac.ActivationCompressor(min_numel=4096)
    x = torch.randn(64, 128, requires_grad=True)
    with compressor.capture(model=Twice(), override=lambda index: 8) as state:
        loss = Twice()(x)
    loss.backward()
    assert len(state.slots) == 1
    assert state.slots[0].shape == (64, 128) and state.slots[0].bits == 8
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pack_dedupes_live_tensors_but_not_freed_ones():
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture() as state:
        first = torch.randn(64, 128)
        handle = state.pack(first)
        assert state.pack(first) is handle
        del first
        gc.collect()
        second = torch.randn(64, 128)
        state.pack(second)
    assert len(state.slots) == 2


def test_plan_is_used_signature_checked_and_falls_back():
    torch.manual_seed(4)
    model = _TinyNet()
    first = torch.randn(256, 64)
    with ac.ActivationCompressor(min_numel=4096).capture(model=model, override=lambda index: 4) as state:
        model(first)
    signatures = [(slot.shape, slot.dtype) for slot in state.slots]

    compressor = ac.ActivationCompressor(min_numel=4096)
    compressor.plan = ac.CompressionPlan(bits=[4, 8, 4], signatures=signatures)
    with compressor.capture(model=model) as planned:
        model(first)
    assert [slot.bits for slot in planned.slots] == [4, 8, 4]
    assert planned.plan_mismatches == 0

    # Leading batch/sequence dimensions may vary between microbatches (normal
    # variable-length SFT): the calibrated bit widths still apply.
    with compressor.capture(model=model) as varied:
        model(torch.randn(64, 64))
    assert [slot.bits for slot in varied.slots] == [4, 8, 4]
    assert varied.plan_mismatches == 0

    # A real architecture mismatch (hidden dimension or dtype) falls back to
    # exact storage instead of applying the wrong plan slot.
    other = nn.Linear(32, 32)
    with compressor.capture(model=other) as mismatched:
        other(torch.randn(256, 32))
    assert all(slot.bits == ac.UNCOMPRESSED for slot in mismatched.slots)
    assert mismatched.plan_mismatches > 0
    compressor.plan = ac.CompressionPlan(
        bits=[4, 8, 4],
        signatures=[(shape, "float16") for shape, _ in signatures],
    )
    with compressor.capture(model=model) as wrong_dtype:
        model(torch.randn(256, 64))
    assert wrong_dtype.plan_mismatches > 0
    assert all(slot.bits == ac.UNCOMPRESSED for slot in wrong_dtype.slots)


def test_capture_applies_plan_outlier_divisors_and_tuple_override():
    torch.manual_seed(5)
    model = _TinyNet()
    batch = torch.randn(256, 64)
    with ac.ActivationCompressor(min_numel=4096).capture(model=model, override=lambda index: (4, 0)) as state:
        model(batch)
    assert [(slot.bits, slot.outlier_divisor) for slot in state.slots] == [(4, 0)] * 3
    assert all(slot.outlier_bytes == 0 for slot in state.slots)
    signatures = [(slot.shape, slot.dtype) for slot in state.slots]

    compressor = ac.ActivationCompressor(min_numel=4096)
    compressor.plan = ac.CompressionPlan(
        bits=[4, 8, 4],
        signatures=signatures,
        outlier_divisors=[32, 0, 64],
    )
    with compressor.capture(model=model) as planned:
        model(batch)
    assert [(slot.bits, slot.outlier_divisor) for slot in planned.slots] == [(4, 32), (8, 0), (4, 64)]
    assert planned.metrics()["actc_outlier_bytes"] > 0
    # A legacy bit-only plan defaults to the 1/64 divisor.
    compressor.plan = ac.CompressionPlan(bits=[4, 8, 4], signatures=signatures)
    assert compressor.plan.outlier_divisors == [64, 64, 64]
    with compressor.capture(model=model) as legacy:
        model(batch)
    assert all(slot.outlier_divisor == 64 for slot in legacy.slots)


def test_capture_rejects_tuple_override_with_outlier_divisor_one():
    model = _TinyNet()
    batch = torch.randn(256, 64)
    with pytest.raises(ValueError, match="outlier_divisor"):
        with ac.ActivationCompressor(min_numel=4096).capture(model=model, override=lambda index: (4, 1)):
            model(batch)


def test_uncalibrated_capture_stores_exact_tensors():
    model = _TinyNet()
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model) as state:
        model(torch.randn(256, 64))
    assert all(slot.bits == ac.UNCOMPRESSED for slot in state.slots)
    assert state.metrics()["actc_ratio"] == 1.0


def test_nested_capture_is_rejected():
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture() as outer:
        assert outer is not None
        with pytest.raises(RuntimeError, match="already active"):
            with compressor.capture():
                pass


def test_checkpoint_boundaries_are_captured_and_backward_matches():
    from torch.utils.checkpoint import checkpoint

    class Blocked(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(*[nn.Linear(64, 64) for _ in range(3)])

        def forward(self, x):
            for block in self.blocks:
                x = checkpoint(block, x, use_reentrant=False)
            return torch.tanh(x)

    torch.manual_seed(6)
    model = Blocked()
    x = torch.randn(256, 64)
    model(x).sum().backward()
    baseline = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model, override=lambda index: 8) as state:
        out = model(x)
    # The three checkpoint boundary inputs plus the final tanh output cross
    # the saved-tensor hooks; saves inside a recomputed block are invisible.
    assert len(state.slots) == 4
    assert all(slot.shape == (256, 64) and slot.bits == 8 for slot in state.slots)
    out.sum().backward()
    worst = 0.0
    for name, parameter in model.named_parameters():
        diff = torch.linalg.vector_norm(parameter.grad.float() - baseline[name].float())
        worst = max(worst, float(diff / torch.linalg.vector_norm(baseline[name].float())))
    assert worst < 0.02


def test_packed_payload_is_released_after_backward():
    model = _TinyNet()
    compressor = ac.ActivationCompressor(min_numel=4096)
    x = torch.randn(256, 64)
    with compressor.capture(model=model, override=lambda index: 8) as state:
        out = model(x)
        payloads = [handle for _, handle in state._handles.values() if isinstance(handle, ac.PackedActivation)]
        assert payloads
        code_ref = weakref.ref(payloads[0].codes)
        del payloads
    assert code_ref() is not None, "graph must keep the packed payload alive until backward"
    out.sum().backward()
    del out
    gc.collect()
    assert code_ref() is None, "backward must release the packed payload"


def test_offload_region_marks_host_storage_only_inside_capture():
    model = _TinyNet()
    compressor = ac.ActivationCompressor(min_numel=4096)
    x = torch.randn(256, 64)
    assert not ac.capturing() and not ac.offloading()
    with compressor.capture(model=model, override=lambda index: 4) as state:
        assert ac.capturing()
        with ac.offload_region():
            assert ac.offloading()
        assert not ac.offloading()
        out = model(x)
    assert not ac.capturing()
    out.sum().backward()
    # CPU tensors are never moved: offloading only applies to accelerator payloads.
    assert state.offloaded_bytes == 0.0


def test_decoder_offload_defers_to_capture_hooks(monkeypatch):
    from areno.engine.runtime import decoder

    compressor = ac.ActivationCompressor(min_numel=4096)
    fake_cuda = SimpleNamespace(is_cuda=True)
    train_meta = object()
    with torch.enable_grad():
        monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS", raising=False)
        plain = decoder.decoder_activation_offload(fake_cuda, train_meta)
        with plain:
            assert not ac.offloading()
        with compressor.capture():
            captured = decoder.decoder_activation_offload(fake_cuda, train_meta)
            with captured:
                assert ac.offloading()
        monkeypatch.setenv("ARENO_OFFLOAD_ACTIVATIONS", "0")
        with compressor.capture():
            with decoder.decoder_activation_offload(fake_cuda, train_meta) as entered:
                assert entered is None and not ac.offloading()


# -- calibration & plan ----------------------------------------------------


class _CalibrationHarness:
    """Two-batch calibration fixture around a tiny model."""

    def __init__(self, budget=0.05, candidate_bits=(8, 4), candidate_outlier_divisors=(ac.OUTLIER_DIVISOR,)):
        torch.manual_seed(9)
        self.model = _TinyNet()
        self.batches = [torch.randn(256, 64), torch.randn(256, 64)]
        self.probes = [torch.randn(256, 64) for _ in self.batches]
        self.compressor = ac.ActivationCompressor(
            error_budget=budget,
            candidate_bits=candidate_bits,
            candidate_outlier_divisors=candidate_outlier_divisors,
            min_numel=4096,
        )

    def runner(self, index):
        batch, probe = self.batches[index], self.probes[index]

        def run(override):
            for parameter in self.model.parameters():
                parameter.grad = None
            with self.compressor.capture(model=self.model, override=override) as state:
                loss = (self.model(batch) * probe).sum()
            loss.backward()
            grads = {
                name: parameter.grad.detach().clone()
                for name, parameter in self.model.named_parameters()
                if parameter.grad is not None
            }
            for parameter in self.model.parameters():
                parameter.grad = None
            return grads, state

        return run

    def calibrate(self):
        return ac.calibrate_plan(
            self.compressor,
            self.runner(0),
            step=0,
            run_holdout=self.runner(1),
        )

    def measure(self):
        return ac.measure_plan_error(self.compressor, self.runner(0), run_holdout=self.runner(1))


def test_calibration_selects_plan_inside_budget():
    harness = _CalibrationHarness()
    outcome = harness.calibrate()
    plan = outcome.plan
    assert harness.compressor.plan is plan
    slot_count = len(plan.bits)
    assert slot_count == len(outcome.sensitivities) == len(plan.signatures) >= 3
    assert set(plan.bits) <= {8, 4, 16}
    assert any(bits != ac.UNCOMPRESSED for bits in plan.bits)
    assert outcome.calibration_error <= harness.compressor.error_budget
    assert outcome.validation_error is not None and outcome.validation_error <= harness.compressor.error_budget
    for slot in outcome.sensitivities:
        assert set(slot.errors) == {(8, 64), (4, 64)}
        assert set(slot.stored) == {(8, 64), (4, 64)}
        assert slot.errors[(8, 64)] < slot.errors[(4, 64)]
        assert slot.stored[(8, 64)] < slot.raw_bytes and slot.stored[(4, 64)] < slot.stored[(8, 64)]
    assert set(plan.outlier_divisors) == {64}
    assert plan.calibration_error == pytest.approx(outcome.calibration_error)
    assert plan.validation_error == pytest.approx(outcome.validation_error)


def test_select_options_uses_both_bit_width_and_outlier_divisor():
    sensitivity = ac.SlotSensitivity(index=0, shape=(8, 64), dtype="float32", raw_bytes=100)
    sensitivity.errors = {(8, 32): 0.10, (8, 64): 0.20, (8, 0): 0.30, (4, 64): 0.50}
    sensitivity.stored = {(8, 32): 65, (8, 64): 55, (8, 0): 40, (4, 64): 30}
    # Budget 0.35 can afford divisor 0 after favouring the low-error 1/32 point.
    assert ac._select_options([sensitivity], 0.35) == [(8, 0)]
    # Budget 0.25 stops at the 1/64 point instead of either the 1/32 or 0 point.
    assert ac._select_options([sensitivity], 0.25) == [(8, 64)]
    # A tiny budget cannot afford any option, so the slot stays exact.
    assert ac._select_options([sensitivity], 0.05) == [(ac.UNCOMPRESSED, 0)]
    # With enough budget the cheapest option (4-bit, divisor 64 here) is used.
    assert ac._select_options([sensitivity], 1.0) == [(4, 64)]


def test_calibration_measures_two_dimensional_options():
    harness = _CalibrationHarness(budget=0.2, candidate_bits=(8, 4), candidate_outlier_divisors=(0, 64, 32))
    outcome = harness.calibrate()
    options = {(8, 0), (8, 64), (8, 32), (4, 0), (4, 64), (4, 32)}
    for slot in outcome.sensitivities:
        assert set(slot.errors) == options
        assert set(slot.stored) == options
        for bits in (8, 4):
            assert slot.stored[(bits, 0)] < slot.stored[(bits, 64)] < slot.stored[(bits, 32)]
    plan = outcome.plan
    assert len(plan.outlier_divisors) == len(plan.bits) == len(outcome.sensitivities)
    assert set(plan.outlier_divisors) <= {0, 32, 64}
    assert any(bits != ac.UNCOMPRESSED for bits in plan.bits)
    assert outcome.calibration_error <= harness.compressor.error_budget
    assert outcome.validation_error is not None and outcome.validation_error <= harness.compressor.error_budget
    assert ac.CompressionPlan.from_dict(plan.to_dict()) == plan
    saved = sum(
        slot.stored[(bits, divisor)]
        for slot, bits, divisor in zip(outcome.sensitivities, plan.bits, plan.outlier_divisors, strict=True)
        if bits != ac.UNCOMPRESSED
    )
    raw = sum(slot.raw_bytes for slot in outcome.sensitivities)
    assert saved < raw


def test_calibration_validates_on_holdout_with_different_leading_dims():
    harness = _CalibrationHarness(budget=0.2)
    harness.batches[1] = torch.randn(128, 64)
    harness.probes[1] = torch.randn(128, 64)
    outcome = harness.calibrate()
    assert outcome.validation_error is not None
    assert outcome.validation_error <= 0.2
    assert any(bits != ac.UNCOMPRESSED for bits in outcome.plan.bits)


def test_calibration_falls_back_to_uncompressed_under_impossible_budget():
    harness = _CalibrationHarness(budget=1e-6)
    outcome = harness.calibrate()
    assert len(outcome.sensitivities) >= 3
    assert outcome.plan.bits == [ac.UNCOMPRESSED] * len(outcome.sensitivities)
    assert outcome.calibration_error == 0.0
    assert outcome.validation_error == 0.0
    assert outcome.rounds == 1


def test_calibration_tightens_budget_when_joint_error_exceeds_target():
    # A loose per-slot quadrature budget combined with a tight target forces
    # the closed-loop rescale path (or an exact plan) without breaking the cap.
    harness = _CalibrationHarness(budget=1e-4)
    outcome = harness.calibrate()
    assert max(outcome.calibration_error, outcome.validation_error or 0.0) <= 1e-4
    assert outcome.plan.error_budget == 1e-4


def test_calibration_without_holdout_skips_validation():
    harness = _CalibrationHarness()
    outcome = ac.calibrate_plan(harness.compressor, harness.runner(0), step=3)
    assert outcome.validation_error is None
    assert outcome.plan.validation_error is None
    assert outcome.plan.step == 3


def test_calibration_without_eligible_slots_gives_empty_plan():
    torch.manual_seed(0)
    model = nn.Linear(8, 8)
    batch = torch.randn(4, 8)
    compressor = ac.ActivationCompressor(min_numel=1 << 20, candidate_bits=(8,))

    def run(override):
        for parameter in model.parameters():
            parameter.grad = None
        with compressor.capture(model=model, override=override) as state:
            loss = model(batch).sum()
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        return grads, state

    outcome = ac.calibrate_plan(compressor, run)
    assert outcome.plan.bits == []
    assert outcome.sensitivities == []
    assert outcome.calibration_error == 0.0


def test_calibration_skips_zero_reference_gradients():
    torch.manual_seed(0)
    model = nn.Linear(8, 8)
    batch = torch.randn(4, 8)
    compressor = ac.ActivationCompressor(group_size=8, min_numel=8, candidate_bits=(8, 4))

    def run(override):
        for parameter in model.parameters():
            parameter.grad = None
        with compressor.capture(model=model, override=override) as state:
            model(batch)
        grads = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        return grads, state

    outcome = ac.calibrate_plan(compressor, run, step=2)
    assert outcome.skipped is True
    assert outcome.rounds == 0
    assert len(outcome.plan.bits) >= 1
    assert all(bits == ac.UNCOMPRESSED for bits in outcome.plan.bits)
    assert compressor.plan is outcome.plan
    assert all(not slot.errors for slot in outcome.sensitivities)


def test_measure_plan_error_reports_small_error_for_calibrated_plan():
    harness = _CalibrationHarness()
    harness.calibrate()
    calibration_error, validation_error = harness.measure()
    assert calibration_error <= harness.compressor.error_budget
    assert validation_error is not None and validation_error <= harness.compressor.error_budget


def test_plan_serialization_roundtrip(tmp_path):
    harness = _CalibrationHarness()
    outcome = harness.calibrate()
    plan = outcome.plan
    assert ac.CompressionPlan.from_dict(plan.to_dict()) == plan

    path = tmp_path / ac.PLAN_FILENAME
    assert harness.compressor.save_plan(path) == path
    assert json.loads(path.read_text())["version"] == ac.STATE_VERSION
    assert json.loads(path.read_text())["slots"][0]["bits"] == plan.bits[0]
    assert json.loads(path.read_text())["slots"][0]["outlier_divisor"] == plan.outlier_divisors[0]

    restored = ac.ActivationCompressor(error_budget=harness.compressor.error_budget)
    assert restored.load_plan(path) is True
    assert restored.plan == plan

    # Version-1 plans written before per-slot divisors load with the legacy 1/64 divisor.
    legacy = {
        "version": 1,
        "error_budget": 0.01,
        "calibration_error": 0.001,
        "validation_error": None,
        "step": 4,
        "rounds": 1,
        "slots": [
            {"shape": [256, 64], "dtype": "float32", "bits": 4},
            {"shape": [256, 64], "dtype": "float32", "bits": 16},
        ],
    }
    legacy_plan = ac.CompressionPlan.from_dict(legacy)
    assert legacy_plan.outlier_divisors == [64, 64]
    assert legacy_plan.bits == [4, 16]

    # New plans can round-trip arbitrary per-slot divisors.
    mixed = ac.CompressionPlan(
        bits=[4, 8, 16],
        signatures=[((256, 64), "float32")] * 3,
        outlier_divisors=[0, 32, 64],
    )
    assert ac.CompressionPlan.from_dict(mixed.to_dict()) == mixed

    # A stricter run refuses a looser saved plan; a missing file is simply False.
    stricter = ac.ActivationCompressor(error_budget=plan.error_budget / 2)
    assert stricter.load_plan(path) is False and stricter.plan is None
    assert ac.ActivationCompressor().load_plan(tmp_path / "missing.json") is False


def test_plan_rejects_unknown_version_and_malformed_slots(tmp_path):
    bad_version = {"version": 99, "slots": []}
    with pytest.raises(ValueError, match="version"):
        ac.CompressionPlan.from_dict(bad_version)
    with pytest.raises(ValueError, match="slots"):
        ac.CompressionPlan.from_dict({"version": 1})
    with pytest.raises(ValueError, match="malformed"):
        ac.CompressionPlan.from_dict({"version": 1, "slots": [{"shape": [4], "dtype": "float32"}]})
    with pytest.raises(ValueError, match="malformed"):
        ac.CompressionPlan.from_dict(
            {"version": 1, "slots": [{"shape": [4, 64], "dtype": "float32", "bits": 4, "outlier_divisor": -1}]}
        )
    with pytest.raises(ValueError, match="malformed"):
        ac.CompressionPlan.from_dict(
            {"version": 1, "slots": [{"shape": [4, 64], "dtype": "float32", "bits": 4, "outlier_divisor": "64"}]}
        )
    with pytest.raises(ValueError, match="malformed"):
        ac.CompressionPlan.from_dict(
            {"version": 1, "slots": [{"shape": [4, 64], "dtype": "float32", "bits": 4, "outlier_divisor": 1}]}
        )
    with pytest.raises(ValueError, match="unsupported bit width"):
        ac.CompressionPlan(bits=[3], signatures=[((4, 64), "float32")])
    with pytest.raises(ValueError, match="same length"):
        ac.CompressionPlan(bits=[4], signatures=[])
    with pytest.raises(ValueError, match="same length"):
        ac.CompressionPlan(bits=[4], signatures=[((4, 64), "float32")], outlier_divisors=[64, 32])
    with pytest.raises(ValueError, match="unsupported outlier divisor"):
        ac.CompressionPlan(bits=[4], signatures=[((4, 64), "float32")], outlier_divisors=[-1])
    with pytest.raises(ValueError, match="unsupported outlier divisor"):
        ac.CompressionPlan(bits=[4], signatures=[((4, 64), "float32")], outlier_divisors=[1])
    with pytest.raises(ValueError, match="unsupported outlier divisor"):
        ac.CompressionPlan(bits=[4], signatures=[((4, 64), "float32")], outlier_divisors=[True])
    with pytest.raises(RuntimeError, match="no activation compression plan"):
        ac.ActivationCompressor().save_plan(tmp_path / "plan.json")


def test_compressor_validates_arguments():
    with pytest.raises(ValueError):
        ac.ActivationCompressor(error_budget=0.0)
    with pytest.raises(ValueError):
        ac.ActivationCompressor(error_budget=1.5)
    with pytest.raises(ValueError):
        ac.ActivationCompressor(candidate_bits=())
    with pytest.raises(ValueError):
        ac.ActivationCompressor(candidate_bits=(3,))
    with pytest.raises(ValueError):
        ac.ActivationCompressor(candidate_outlier_divisors=())
    with pytest.raises(ValueError):
        ac.ActivationCompressor(candidate_outlier_divisors=(-1,))
    with pytest.raises(ValueError, match="outlier divisor"):
        ac.ActivationCompressor(candidate_outlier_divisors=(True,))
    with pytest.raises(ValueError, match="outlier divisor"):
        ac.ActivationCompressor(candidate_outlier_divisors=(1,))
    with pytest.raises(ValueError):
        ac.ActivationCompressor(group_size=12)
    with pytest.raises(ValueError):
        ac.ActivationCompressor(min_numel=8)
    with pytest.raises(ValueError):
        ac.ActivationCompressor(check_interval=-1)


# -- configuration & CLI ---------------------------------------------------


def test_runtime_config_activation_compression_validation():
    runtime = RuntimeConfig(activation_compression="adaptive", activation_compression_error_budget=0.02)
    assert runtime.activation_compression == "adaptive"
    assert runtime.activation_compression_candidate_bits == (8, 4, 2)
    assert runtime.activation_compression_outlier_divisors == (64,)
    assert runtime.activation_compression_check_interval == 50
    custom = RuntimeConfig(
        activation_compression="adaptive",
        activation_compression_error_budget=0.02,
        activation_compression_outlier_divisors=(0, 64, 32),
    )
    assert custom.activation_compression_outlier_divisors == (0, 64, 32)
    with pytest.raises(ValueError, match="activation_compression must be"):
        RuntimeConfig(activation_compression="fast")
    with pytest.raises(ValueError, match="error_budget"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_error_budget=0.0)
    with pytest.raises(ValueError, match="candidate_bits"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_candidate_bits=(16,))
    with pytest.raises(ValueError, match="outlier_divisors"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_outlier_divisors=())
    with pytest.raises(ValueError, match="outlier_divisors"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_outlier_divisors=(-1,))
    with pytest.raises(ValueError, match="outlier_divisors"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_outlier_divisors=(1,))
    with pytest.raises(ValueError, match="outlier_divisors"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_outlier_divisors=(True,))
    with pytest.raises(ValueError, match="check_interval"):
        RuntimeConfig(activation_compression="adaptive", activation_compression_check_interval=-1)
    with pytest.raises(ValueError, match="requires CUDA"):
        RuntimeConfig(activation_compression="adaptive", device_type="npu")


def test_engine_config_limits_activation_compression_to_single_dense_gpu():
    enabled = RuntimeConfig(activation_compression="adaptive")
    engine = EngineConfig(model=ModelConfig(), tp_size=1, devices=[0], runtime=enabled)
    assert engine.runtime.activation_compression == "adaptive"
    with pytest.raises(ValueError, match="single GPU"):
        EngineConfig(
            model=ModelConfig(), tp_size=2, devices=[0, 1], runtime=RuntimeConfig(activation_compression="adaptive")
        )
    moe = ModelConfig(num_experts=4, moe_intermediate_size=16, num_experts_per_tok=2)
    with pytest.raises(ValueError, match="dense models"):
        EngineConfig(model=moe, tp_size=1, devices=[0], runtime=RuntimeConfig(activation_compression="adaptive"))
    lora = RuntimeConfig(activation_compression="adaptive")
    from areno.adapters import LoraConfig

    with pytest.raises(ValueError, match="full-parameter"):
        EngineConfig(model=ModelConfig(), tp_size=1, devices=[0], runtime=lora, lora=LoraConfig(rank=4))


def test_trainer_config_maps_activation_compression_into_runtime():
    config = TrainerConfig(
        algo="sft",
        ckpt="actor",
        dataset_path="dataset",
        backend="cuda",
        tp_size=1,
        world_size=1,
        activation_compression="adaptive",
        activation_compression_error_budget=0.02,
        activation_compression_outlier_divisors=(0, 64, 32),
    )
    runtime = config.cuda_config().runtime
    assert runtime["activation_compression"] == "adaptive"
    assert runtime["activation_compression_error_budget"] == 0.02
    assert runtime["activation_compression_outlier_divisors"] == (0, 64, 32)
    plain = TrainerConfig(algo="sft", ckpt="actor", dataset_path="dataset", backend="cuda", tp_size=1, world_size=1)
    assert plain.cuda_config().runtime["activation_compression"] == "none"
    assert plain.cuda_config().runtime["activation_compression_error_budget"] == 0.01
    assert plain.cuda_config().runtime["activation_compression_outlier_divisors"] == (64,)
    with pytest.raises(ValueError, match="activation_compression must be"):
        TrainerConfig(algo="sft", ckpt="actor", dataset_path="dataset", activation_compression="invalid")
    with pytest.raises(ValueError, match="error_budget"):
        TrainerConfig(
            algo="sft",
            ckpt="actor",
            dataset_path="dataset",
            activation_compression="adaptive",
            activation_compression_error_budget=0.0,
        )
    with pytest.raises(ValueError, match="outlier_divisors"):
        TrainerConfig(
            algo="sft",
            ckpt="actor",
            dataset_path="dataset",
            activation_compression="adaptive",
            activation_compression_outlier_divisors=(),
        )
    with pytest.raises(ValueError, match="outlier_divisors"):
        TrainerConfig(
            algo="sft",
            ckpt="actor",
            dataset_path="dataset",
            activation_compression="adaptive",
            activation_compression_outlier_divisors=(1,),
        )
    with pytest.raises(ValueError, match="outlier_divisors"):
        TrainerConfig(
            algo="sft",
            ckpt="actor",
            dataset_path="dataset",
            activation_compression="adaptive",
            activation_compression_outlier_divisors=(True,),
        )
    with pytest.raises(ValueError, match="requires backend=cuda"):
        TrainerConfig(
            algo="sft", ckpt="actor", dataset_path="dataset", backend="mlx", activation_compression="adaptive"
        )
    with pytest.raises(ValueError, match="single GPU"):
        TrainerConfig(
            algo="sft",
            ckpt="actor",
            dataset_path="dataset",
            backend="cuda",
            tp_size=2,
            activation_compression="adaptive",
        )


def test_cli_exposes_activation_compression_options():
    import click

    from areno.cli import train as train_cli

    group = dict(train_cli.TRAIN_OPTION_GROUPS)["Train"]
    assert "activation_compression" in group
    assert "activation_compression_error_budget" in group
    assert "activation_compression_outlier_divisors" in group
    params = {param.name: param for param in train_cli.train_command.params}
    mode_option = params["activation_compression"]
    assert mode_option.default == "none"
    assert isinstance(mode_option.type, click.Choice) and set(mode_option.type.choices) == {"none", "adaptive"}
    budget_option = params["activation_compression_error_budget"]
    assert budget_option.default == 0.01 and budget_option.type is click.FLOAT
    divisor_option = params["activation_compression_outlier_divisors"]
    assert divisor_option.default == "64"
    with train_cli.train_command.make_context("train", []) as context:
        assert context.params["activation_compression"] == "none"
        assert context.params["activation_compression_error_budget"] == 0.01
        assert context.params["activation_compression_outlier_divisors"] == (64,)
    with train_cli.train_command.make_context(
        "train",
        [
            "--activation-compression",
            "adaptive",
            "--activation-compression-error-budget",
            "0.02",
            "--activation-compression-outlier-divisors",
            "0,64,32",
        ],
    ) as context:
        assert context.params["activation_compression"] == "adaptive"
        assert context.params["activation_compression_error_budget"] == 0.02
        assert context.params["activation_compression_outlier_divisors"] == (0, 64, 32)
    with pytest.raises(click.BadParameter):
        train_cli.train_command.make_context("train", ["--activation-compression", "bogus"])
    with pytest.raises(click.BadParameter):
        train_cli.train_command.make_context("train", ["--activation-compression-outlier-divisors", "0,not-an-int"])
    with pytest.raises(click.BadParameter):
        train_cli.train_command.make_context("train", ["--activation-compression-outlier-divisors", "0,-1"])
    with pytest.raises(click.BadParameter):
        train_cli.train_command.make_context("train", ["--activation-compression-outlier-divisors", "1"])


# -- trainer wiring --------------------------------------------------------


def _training_fixture(monkeypatch, **compressor_kwargs):
    """Minimal fake worker that drives TrainingManager._train_step on CPU."""
    from areno.engine import training
    from areno.engine.runtime import training_plan

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 64)
            self.fc = nn.Linear(64, 64)

        def forward(self, input_ids, **kwargs):
            hidden = self.embed(input_ids)
            hidden = self.fc(torch.tanh(hidden))
            return SimpleNamespace(logits_shard=torch.tanh(hidden))

    torch.manual_seed(21)
    model = Model()
    compressor = ac.ActivationCompressor(min_numel=4096, **compressor_kwargs)
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        model=model,
        _train_state_ready=True,
        _global_step=0,
        adapter_registry=None,
        grad_clip_norm=None,
        multimodal_lr_schedules={},
        activation_compressor=compressor,
        optimizer=SimpleNamespace(lr=0.001, model_params=list(model.parameters())),
        loss_fn=lambda data_pack, logprobs: (logprobs.sum(), {"existing": 2.0}),
        config=SimpleNamespace(
            model=SimpleNamespace(model_type="qwen3"),
            runtime=SimpleNamespace(
                activation_checkpointing=False,
                sft_output_recompute=None,
                activation_compression="adaptive",
            ),
            effective_sequence_parallel=False,
        ),
    )
    monkeypatch.setattr(
        training, "get_tp_context", lambda: SimpleNamespace(dp_rank=0, is_rank0=True, world_size=1, dp_size=1)
    )
    monkeypatch.setattr(training, "_pack_train_data", lambda pack: pack)
    monkeypatch.setattr(training, "to_device", lambda pack, device: pack)
    monkeypatch.setattr(training, "_train_meta", lambda *args, **kwargs: SimpleNamespace(sequence_parallel=False))
    monkeypatch.setattr(training, "packed_next_token_logprobs", lambda logits, *args: logits.sum(-1))
    monkeypatch.setattr(training_plan, "record_training_recompute_plan", lambda *args, **kwargs: None)
    pack = {"input_ids": torch.arange(128) % 16, "train_cu_seqlens": torch.tensor([0, 128])}
    # `packs` mirrors TRAIN payload `data_packs_by_dp`: one entry per
    # microbatch, each holding one data pack per data-parallel rank.
    return worker, compressor, training.TrainingManager(worker), [[pack]]


def test_train_step_calibrates_compresses_and_reports_metrics(monkeypatch):
    worker, compressor, manager, packs = _training_fixture(monkeypatch, error_budget=0.2, candidate_bits=(8, 4))
    assert compressor.plan is None

    manager._prepare_activation_compression(packs)
    plan = compressor.plan
    assert plan is not None and plan.step == 0
    assert len(plan.bits) > 0
    assert any(bits != ac.UNCOMPRESSED for bits in plan.bits), "a loose budget should compress something"
    assert plan.calibration_error <= compressor.error_budget
    assert plan.validation_error is None  # only one microbatch in this fixture

    result = manager._train_step(packs[0], allow_step=False, grad_scale=1)
    metrics = result["metrics"]
    assert metrics["existing"] == 2.0
    assert metrics["actc_slots"] == float(len(plan.bits))
    assert metrics["actc_slots_compressed"] == float(sum(1 for bits in plan.bits if bits != ac.UNCOMPRESSED))
    assert metrics["actc_stored_bytes"] < metrics["actc_raw_bytes"]
    assert metrics["actc_ratio"] < 1.0
    assert worker.model.fc.weight.main_grad is not None


def test_train_step_reports_uncompressed_when_budget_is_impossible(monkeypatch):
    worker, compressor, manager, packs = _training_fixture(monkeypatch, error_budget=1e-6, candidate_bits=(8, 4))
    manager._prepare_activation_compression(packs)
    assert len(compressor.plan.bits) > 0
    assert compressor.plan.bits == [ac.UNCOMPRESSED] * len(compressor.plan.bits)
    result = manager._train_step(packs[0], allow_step=False, grad_scale=1)
    assert result["metrics"]["actc_slots_compressed"] == 0.0
    assert result["metrics"]["actc_ratio"] == 1.0


def test_train_step_skips_zero_gradient_calibration_and_retries(monkeypatch):
    worker, compressor, manager, packs = _training_fixture(monkeypatch, error_budget=0.2, candidate_bits=(8, 4))
    worker.loss_fn = lambda data_pack, logprobs: (0.0 * logprobs.sum(), {"existing": 2.0})

    manager._prepare_activation_compression(packs)
    assert compressor.plan is None
    assert compressor.skipped_calibrations == 1

    worker.loss_fn = lambda data_pack, logprobs: (logprobs.sum(), {"existing": 2.0})
    worker._global_step = 1
    manager._prepare_activation_compression(packs)
    assert compressor.plan is not None and compressor.plan.step == 1
    assert compressor.skipped_calibrations == 0
    assert any(bits != ac.UNCOMPRESSED for bits in compressor.plan.bits)


def test_train_step_periodic_recheck_refreshes_plan_step(monkeypatch):
    worker, compressor, manager, packs = _training_fixture(monkeypatch, error_budget=0.2, candidate_bits=(8,))
    manager._prepare_activation_compression(packs)
    original_plan = compressor.plan
    assert original_plan.step == 0

    worker._global_step = 10
    manager._prepare_activation_compression(packs)
    assert compressor.plan is original_plan and original_plan.step == 0, "recheck is not due yet"

    worker._global_step = compressor.check_interval
    manager._prepare_activation_compression(packs)
    assert compressor.plan.step == compressor.check_interval


def test_train_step_without_compressor_has_no_activation_metrics(monkeypatch):
    worker, compressor, manager, packs = _training_fixture(monkeypatch)
    worker.activation_compressor = None
    result = manager._train_step(packs[0], allow_step=False, grad_scale=1)
    assert "actc_slots" not in result["metrics"]

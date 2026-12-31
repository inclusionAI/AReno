"""CUDA numerical and fallback regression tests for saved-activation compression.

Run on a CUDA host with::

    pytest tests/test_activation_compression_cuda.py -q

These cover device-side quantization parity against an independent decoder,
outlier-divisor parameterization, deterministic stochastic rounding and the
exact-storage fallback paths (signature mismatch and impossible budget).
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from areno.engine.runtime import activation_compression as ac

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _reference_decode_cpu(packed: ac.PackedActivation) -> torch.Tensor:
    """Decode a CUDA packed payload with plain Python bit twiddling on CPU."""

    bits = packed.bits
    values = packed.codes.detach().cpu().tolist()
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
    decoded = code_t * packed.step.detach().cpu().unsqueeze(1)
    decoded = decoded + packed.minimum.detach().cpu().unsqueeze(1)
    out = decoded.view(-1)[: packed.numel].view(packed.shape).to(packed.dtype)
    if packed.outliers is not None and packed.outlier_index is not None:
        rows = packed.numel // packed.shape[-1]
        out.view(rows, packed.shape[-1])[:, packed.outlier_index.detach().cpu().long()] = packed.outliers.detach().cpu()
    return out


def _expected_sizes(shape, dtype, bits, outlier_divisor):
    numel = math.prod(shape)
    groups = math.ceil(numel / ac.GROUP_SIZE)
    padded = groups * ac.GROUP_SIZE
    channels = shape[-1] if len(shape) >= 2 else 0
    outlier_k = (
        channels // outlier_divisor
        if outlier_divisor > 0 and channels >= outlier_divisor and channels % ac.GROUP_SIZE == 0
        else 0
    )
    rows = numel // channels if outlier_k else 0
    elem = torch.empty(0, dtype=dtype).element_size()
    codes = padded * bits // 8
    scales = groups * 2 * 4
    outliers = outlier_k * rows * elem + outlier_k * 4
    return codes, scales, outliers, codes + scales + outliers


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bits", [8, 4, 2])
@pytest.mark.parametrize("outlier_divisor", [0, 32, 64])
def test_cuda_quantize_dequantize_matches_independent_reference(dtype, bits, outlier_divisor):
    torch.manual_seed(31)
    x = torch.randn(24, 256, device="cuda", dtype=dtype)
    x[:, 5] *= 200.0
    x[:, 200] *= 200.0
    packed = ac.quantize(x, bits, outlier_divisor=outlier_divisor, seed=7)
    rebuilt = ac.dequantize(packed)
    reference = _reference_decode_cpu(packed)
    assert rebuilt.device.type == "cuda" and rebuilt.dtype is dtype and rebuilt.shape == x.shape
    assert torch.equal(rebuilt.detach().cpu(), reference)
    assert packed.outlier_divisor == outlier_divisor
    codes, scales, outliers, stored = _expected_sizes(tuple(x.shape), dtype, bits, outlier_divisor)
    assert packed.codes_bytes == codes
    assert packed.scale_bytes == scales
    assert packed.outlier_bytes == outliers
    assert packed.stored_bytes == stored
    if outlier_divisor == 0:
        assert packed.outlier_index is None and packed.outliers is None
        assert torch.isfinite(rebuilt).all()
    else:
        expected_k = 256 // outlier_divisor
        assert packed.outlier_index is not None and packed.outlier_index.numel() == expected_k
        index = packed.outlier_index.long()
        assert torch.equal(rebuilt[:, index], x[:, index])

    again = ac.quantize(x, bits, outlier_divisor=outlier_divisor, seed=7)
    assert torch.equal(again.codes, packed.codes)
    assert torch.equal(again.minimum, packed.minimum)
    assert torch.equal(again.step, packed.step)
    if packed.outlier_index is not None:
        assert torch.equal(again.outlier_index, packed.outlier_index)
        assert torch.equal(again.outliers, packed.outliers)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [8, 4])
def test_cuda_matches_cpu_quantization_with_same_seed(dtype, bits):
    torch.manual_seed(32)
    x = torch.randn(16, 128, dtype=dtype)
    x[:, 7] *= 150.0
    cpu_packed = ac.quantize(x, bits, outlier_divisor=32, seed=11)
    gpu_packed = ac.quantize(x.cuda(), bits, outlier_divisor=32, seed=11)
    assert torch.equal(gpu_packed.codes.cpu(), cpu_packed.codes)
    assert torch.equal(gpu_packed.outlier_index.cpu(), cpu_packed.outlier_index)
    assert torch.allclose(gpu_packed.minimum.cpu(), cpu_packed.minimum)
    assert torch.allclose(gpu_packed.step.cpu(), cpu_packed.step)
    assert torch.equal(gpu_packed.outliers.cpu(), cpu_packed.outliers)


def test_cuda_plan_uses_per_slot_outlier_divisors_and_signature_fallback():
    torch.manual_seed(33)
    model = nn.Sequential(nn.Linear(64, 128), nn.Tanh(), nn.Linear(128, 64)).cuda()
    batch = torch.randn(256, 64, device="cuda")
    compressor = ac.ActivationCompressor(min_numel=4096)
    with compressor.capture(model=model, override=lambda index: (8, 0)) as state:
        model(batch)
    signatures = [(slot.shape, slot.dtype) for slot in state.slots]
    count = len(signatures)
    assert count >= 2
    divisors = [0, 32, 64] * ((count + 2) // 3)
    compressor.plan = ac.CompressionPlan(
        bits=[8] * count,
        signatures=signatures,
        outlier_divisors=divisors[:count],
    )
    with compressor.capture(model=model) as planned:
        out = model(batch)
    assert [slot.outlier_divisor for slot in planned.slots] == divisors[:count]
    assert [slot.bits for slot in planned.slots] == [8] * count
    out.sum().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())

    other = nn.Linear(32, 32).cuda()
    with compressor.capture(model=other) as mismatched:
        other(torch.randn(256, 32, device="cuda"))
    assert all(slot.bits == ac.UNCOMPRESSED for slot in mismatched.slots)
    assert mismatched.plan_mismatches > 0
    assert mismatched.metrics()["actc_slots_compressed"] == 0.0


def test_cuda_calibration_fallback_for_zero_gradients_and_impossible_budget():
    torch.manual_seed(34)
    model = nn.Linear(64, 64, bias=False).cuda()
    batch = torch.randn(256, 64, device="cuda")

    def zero_grad_trial(override):
        with compressor.capture(model=model, override=override) as state:
            model(batch)
        grads = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
        return grads, state

    compressor = ac.ActivationCompressor(
        group_size=64,
        min_numel=4096,
        error_budget=0.01,
        candidate_bits=(8, 4),
        candidate_outlier_divisors=(0, 64, 32),
    )
    skipped = ac.calibrate_plan(compressor, zero_grad_trial)
    assert skipped.skipped is True and skipped.rounds == 0
    assert skipped.plan.bits == [ac.UNCOMPRESSED] * len(skipped.plan.bits)
    assert all(not slot.errors for slot in skipped.sensitivities)

    def trial(override):
        model.zero_grad(set_to_none=True)
        with compressor.capture(model=model, override=override) as state:
            loss = model(batch).sum()
        loss.backward()
        grads = {
            name: parameter.grad.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        model.zero_grad(set_to_none=True)
        return grads, state

    compressor = ac.ActivationCompressor(
        group_size=64,
        min_numel=4096,
        error_budget=1e-9,
        candidate_bits=(8, 4),
        candidate_outlier_divisors=(0, 64, 32),
    )
    outcome = ac.calibrate_plan(compressor, trial)
    assert outcome.skipped is False
    assert outcome.plan.bits == [ac.UNCOMPRESSED] * len(outcome.sensitivities)
    assert outcome.calibration_error == 0.0
    with compressor.capture(model=model) as fallback:
        out = model(batch)
    assert all(slot.bits == ac.UNCOMPRESSED and slot.stored_bytes == slot.raw_bytes for slot in fallback.slots)
    assert fallback.metrics()["actc_slots_compressed"] == 0.0
    assert fallback.metrics()["actc_ratio"] == 1.0
    out.sum().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())

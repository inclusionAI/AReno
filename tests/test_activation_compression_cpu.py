"""Saved-activation compression: codes, accounting, autograd hooks and calibration."""

import gc
import math
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from areno.adapters.config import LoraConfig
from areno.engine.config import EngineConfig, ModelConfig, RuntimeConfig
from areno.engine.runtime.activation_compression import (
    GROUP_SIZE,
    PLAN_FILE,
    UNCOMPRESSED,
    ActivationCompressor,
    OffloadedActivation,
    PackedActivation,
    dequantize,
    offload_region,
    offloading,
    outlier_count,
    plan_bits,
    quantize,
    relative_error,
    saved_uncompressed,
    stored_bytes,
    uniform_noise,
)


def _reference_lowbias32(h: int) -> int:
    # lowbias32 (C. Wellons) in exact Python integers.
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x846CA68B) & 0xFFFFFFFF
    return h ^ (h >> 16)


def _reference_uniform(index: int, seed: int) -> float:
    return (_reference_lowbias32(_reference_lowbias32(index & 0xFFFFFFFF) ^ seed) >> 8) / float(1 << 24)


def _reference_quantize(x: torch.Tensor, bits: int, *, stochastic: bool, seed: int):
    """Element-by-element NumPy FP32 reference for codes, minima, steps and outliers."""

    values = x.float().numpy().reshape(-1).astype(np.float32)
    channels = x.shape[-1]
    rows = values.reshape(-1, channels)
    peak = np.maximum(rows.max(axis=0), -rows.min(axis=0))
    outliers = np.argsort(-peak, kind="stable")[: outlier_count(channels)]
    kept = np.zeros(channels, dtype=bool)
    kept[outliers] = True
    levels = np.float32((1 << bits) - 1)
    groups = -(-values.size // GROUP_SIZE)
    codes = np.zeros(groups * GROUP_SIZE, dtype=np.int64)
    minima = np.zeros(groups, dtype=np.float32)
    steps = np.zeros(groups, dtype=np.float32)
    for group in range(groups):
        members = [
            i for i in range(group * GROUP_SIZE, min((group + 1) * GROUP_SIZE, values.size)) if not kept[i % channels]
        ]
        low = np.float32(min(values[i] for i in members)) if members else np.float32(0.0)
        high = np.float32(max(values[i] for i in members)) if members else np.float32(0.0)
        step = np.float32(np.float32(high - low) / levels)
        step = step if step > 0 else np.float32(1.0)
        minima[group], steps[group] = low, step
        for i in members:
            q = np.float32(np.float32(values[i] - low) / step)
            u = np.float32(_reference_uniform(i, seed)) if stochastic else np.float32(0.5)
            codes[i] = min(max(int(np.floor(np.float32(q + u))), 0), int(levels))
    return codes, minima, steps, outliers


def _unpack_codes(packed: PackedActivation) -> np.ndarray:
    per_byte = 8 // packed.bits
    data = packed.codes.numpy().astype(np.int64)
    return np.stack([(data >> (packed.bits * j)) & ((1 << packed.bits) - 1) for j in range(per_byte)], 1).reshape(-1)


def _distinct(shape, dtype, seed=0):
    # Designated outlier channels with distinct magnitudes keep the ranking free of ties.
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=generator) * 2 + 0.3
    for rank, channel in enumerate((1, 7, 50, 90)):
        if channel < shape[-1]:
            x[..., channel] = (40.0 - 5.0 * rank) * torch.sign(x[..., channel])
    return x.to(dtype)


@pytest.mark.parametrize("bits", [8, 4, 2])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize(
    "shape,dtype", [((6, 130), torch.bfloat16), ((3, 2, 96), torch.float16), ((4, 256), torch.float32)]
)
def test_quantize_matches_independent_reference_cpu(bits, stochastic, shape, dtype):
    x = _distinct(shape, dtype, seed=bits)
    packed = quantize(x, bits, stochastic=stochastic, seed=1234, use_kernel=False)
    codes, minima, steps, outliers = _reference_quantize(x, bits, stochastic=stochastic, seed=1234)

    np.testing.assert_array_equal(_unpack_codes(packed), codes)
    np.testing.assert_array_equal(packed.minimum.numpy(), minima)
    np.testing.assert_array_equal(packed.scale.numpy(), steps)
    np.testing.assert_array_equal(np.sort(packed.outlier_index.numpy()), np.sort(outliers))

    restored = dequantize(packed, use_kernel=False)
    assert restored.shape == x.shape and restored.dtype == x.dtype and restored.is_contiguous()
    group = np.arange(codes.size) // GROUP_SIZE
    expected = (codes.astype(np.float32) * steps[group]).astype(np.float32) + minima[group]
    expected = torch.from_numpy(expected[: x.numel()].astype(np.float32)).view(-1, shape[-1])
    expected[:, torch.from_numpy(outliers)] = x.float().reshape(-1, shape[-1])[:, torch.from_numpy(outliers)]
    torch.testing.assert_close(restored, expected.view(shape).to(dtype), atol=0, rtol=0)


def test_uniform_noise_matches_integer_reference_cpu():
    index = torch.tensor([0, 1, 7, 65_535, 2**31 - 1, 2**31 + 5, 2**40 + 3], dtype=torch.int64)
    for seed in (0, 1, 2**31 - 1):
        got = uniform_noise(index, seed).tolist()
        assert got == [_reference_uniform(int(i), seed) for i in index]


@pytest.mark.parametrize("bits", [8, 4, 2])
@pytest.mark.parametrize("stochastic", [False, True])
def test_reconstruction_error_is_bounded_by_the_group_step_cpu(bits, stochastic):
    x = _distinct((33, 192), torch.float32, seed=3)
    packed = quantize(x, bits, stochastic=stochastic, seed=5, use_kernel=False)
    restored = dequantize(packed, use_kernel=False)
    step = packed.scale.repeat_interleave(GROUP_SIZE)[: x.numel()].view_as(x)
    bound = step * (1.0 if stochastic else 0.5) + 1e-6 * x.abs()
    assert bool(((restored - x).abs() <= bound).all())
    outliers = packed.outlier_index
    assert torch.equal(restored[:, outliers], x[:, outliers])


def test_stochastic_rounding_is_unbiased_cpu():
    x = _distinct((4, 256), torch.float32, seed=9)
    total = torch.zeros_like(x)
    draws = 400
    for seed in range(draws):
        total += dequantize(quantize(x, 2, stochastic=True, seed=seed, use_kernel=False), use_kernel=False)
    step = quantize(x, 2, stochastic=True, seed=0, use_kernel=False).scale
    bias = (total / draws - x).reshape(-1, GROUP_SIZE)
    # Per-draw error is at most one step, so the mean of 400 draws is within ~step / 40.
    assert float((bias.abs().amax(dim=1) / step).max()) < 0.25
    assert abs(float(bias.mean())) < 2e-3 * float(step.mean())


def test_noise_is_uniform_and_independent_across_seeds_cpu():
    index = torch.arange(1024, dtype=torch.int64)
    draws = torch.stack([uniform_noise(index, seed) for seed in range(400)])
    # 409,600 draws: the mean of U[0, 1) is 0.5 +- 0.00045 and each element's
    # 400-draw mean has standard deviation 1 / sqrt(12 * 400) = 0.0144.
    assert abs(float(draws.mean()) - 0.5) < 0.003
    assert 0.012 < float(draws.mean(dim=0).std()) < 0.017
    assert float(torch.corrcoef(draws[:, :64].T).fill_diagonal_(0).abs().max()) < 0.25


def test_stored_bytes_counts_codes_scales_and_outlier_channels_cpu():
    x = _distinct((70, 1024), torch.bfloat16)
    for bits in (8, 4, 2):
        packed = quantize(x, bits, use_kernel=False)
        total = packed.packed_bytes + packed.scale_bytes + packed.outlier_bytes
        assert total == stored_bytes(x.numel(), x.element_size(), 1024, bits)
        assert packed.outliers.shape == (70, outlier_count(1024)) == (70, 16)
    assert stored_bytes(x.numel(), 2, 1024, UNCOMPRESSED) == x.numel() * 2
    assert stored_bytes(x.numel(), 2, 1024, 8) < x.numel() * 2


def test_quantize_rejects_unsupported_inputs_cpu():
    with pytest.raises(ValueError, match="bits"):
        quantize(torch.zeros(4, 64), 3)
    with pytest.raises(ValueError, match="contiguous"):
        quantize(torch.zeros(64, 4).t(), 8)
    with pytest.raises(ValueError, match="contiguous"):
        quantize(torch.zeros(64, dtype=torch.int32).view(4, 16), 8)


class _Block(nn.Module):
    def __init__(self, width: int = 256):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)
        self.embed = nn.Embedding(16, width)
        self.register_buffer("offset", torch.zeros(1024, width))

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        squared = x * x  # saves x twice: one deduplicated slot
        hidden = F.silu(self.up(x))
        return squared + self.down(hidden) + self.embed(ids) + self.offset[: x.shape[0]] * x


def _block_grads(block, x, ids, compressor=None, plan="current"):
    block.zero_grad(set_to_none=True)
    if compressor is None:
        out = block(x, ids)
    else:
        with compressor.capture(plan):
            out = block(x, ids)
    out.square().mean().backward()
    return [p.grad.detach().clone() for p in block.parameters()]


def _block_inputs(rows=512, width=256, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=generator).requires_grad_()
    return x, torch.randint(0, 16, (rows,), generator=generator)


def test_capture_records_only_eligible_activations_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    compressor = ActivationCompressor(block)
    _block_grads(block, x, ids, compressor, plan=None)
    capture = compressor.last_capture
    # x (saved twice by the product and once by `up`), the `up` output (saved by SiLU)
    # and the SiLU output (saved by `down`); weight views, the buffer slice and the
    # integer ids are never slots.
    assert capture.signatures == [("torch.float32", 2, 256), ("torch.float32", 2, 512), ("torch.float32", 2, 512)]
    assert capture.stats.slots == 3 and capture.stats.compressed_slots == 0
    assert capture.stats.saved_bytes == capture.stats.kept_bytes == 512 * (256 + 512 + 512) * 4


def test_uncompressed_plan_is_bit_identical_and_compressed_plan_is_close_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    compressor = ActivationCompressor(block)
    exact = _block_grads(block, x, ids)
    _block_grads(block, x, ids, compressor, plan=None)
    compressor.signatures = list(compressor.last_capture.signatures)
    kept = _block_grads(block, x, ids, compressor, plan=[UNCOMPRESSED] * 3)
    assert all(torch.equal(a, b) for a, b in zip(kept, exact))
    with pytest.raises(ValueError, match="one entry per recorded slot"):
        _block_grads(block, x, ids, compressor, plan=[8, 8])
    eight = _block_grads(block, x, ids, compressor, plan=[8, 8, 8])
    assert compressor.last_capture.stats.compressed_slots == 3
    assert 0 < relative_error(eight, exact) < 0.02
    two = _block_grads(block, x, ids, compressor, plan=[2, 2, 2])
    assert relative_error(two, exact) > relative_error(eight, exact)


def test_compressed_originals_and_packs_are_released_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    compressor = ActivationCompressor(block)
    _block_grads(block, x, ids, compressor, plan=None)
    compressor.signatures = list(compressor.last_capture.signatures)
    compressor.plan = [8, 8, 8]
    originals, codes = [], []
    with compressor.capture() as state:
        pack = state.pack

        def tracking_pack(tensor):
            handle = pack(tensor)
            if isinstance(handle, PackedActivation) and tensor is not x:
                originals.append(weakref.ref(tensor))
                codes.append(weakref.ref(handle.codes))
            return handle

        def unpack(handle):
            return dequantize(handle) if isinstance(handle, PackedActivation) else handle

        with torch.autograd.graph.saved_tensors_hooks(tracking_pack, unpack):
            out = block(x, ids)
    gc.collect()
    assert len(originals) == 2 and all(ref() is None for ref in originals)
    assert all(ref() is not None for ref in codes)
    out.square().mean().backward()
    del out
    gc.collect()
    assert all(ref() is None for ref in codes)


def test_checkpoint_boundary_is_compressed_and_recomputed_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    x.requires_grad_()
    compressor = ActivationCompressor(block)

    def grads(plan):
        block.zero_grad(set_to_none=True)
        x.grad = None
        with compressor.capture(plan):
            out = checkpoint(block, x * 1.0, ids, use_reentrant=False)
        out.square().mean().backward()
        return [x.grad.clone(), *(p.grad.clone() for p in block.parameters())]

    exact = grads(None)
    # Only the checkpoint input is saved outside the recomputed region.
    assert compressor.last_capture.signatures == [("torch.float32", 2, 256)]
    compressor.signatures = list(compressor.last_capture.signatures)
    compressed = grads([8])
    assert compressor.last_capture.stats.compressed_slots == 1
    assert 0 < relative_error(compressed, exact) < 0.02


def test_saved_uncompressed_context_creates_no_slots_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    compressor = ActivationCompressor(block)
    with compressor.capture(None):
        with saved_uncompressed():
            out = block(x, ids)
    assert compressor.last_capture.stats.slots == 0
    out.sum().backward()


class _Aliasing(nn.Module):
    """Saves views of one storage both uncompressed (like attention) and as slots."""

    def __init__(self, width: int = 256, uncompressed_first: bool = True):
        super().__init__()
        self.proj = nn.Linear(width, width)
        self.uncompressed_first = uncompressed_first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        if self.uncompressed_first:
            with saved_uncompressed():
                a = h.sin()  # saves h
            b = F.silu(h.view_as(h))  # saves a view of the same storage
        else:
            b = F.silu(h)
            with saved_uncompressed():
                a = h.sin()
        return a + b


def test_aliases_of_uncompressed_saves_are_never_compressed_cpu():
    torch.manual_seed(0)
    x = torch.randn(512, 256, requires_grad=True)
    # An alias saved after the uncompressed save is not even a slot ...
    model = _Aliasing(uncompressed_first=True)
    compressor = ActivationCompressor(model)
    with compressor.capture(None):
        model(x).sum().backward()
    assert compressor.last_capture.signatures == [("torch.float32", 2, 256)]  # only the input x
    # ... and a slot saved before one is pinned uncompressed by calibration.
    model = _Aliasing(uncompressed_first=False)
    compressor = ActivationCompressor(model, error_budget=10.0)

    def run(plan):
        model.zero_grad(set_to_none=True)
        with compressor.capture(plan):
            model(x).sum().backward()
        return [p.grad.clone() for p in model.parameters()]

    compressor.calibrate(run, run)
    assert compressor.calibration["pinned_slots"] == [1]
    assert compressor.plan[1] == UNCOMPRESSED and compressor.plan[0] != UNCOMPRESSED


def test_plan_bits_prefers_least_error_per_byte_within_target_cpu():
    slots = [(1 << 20, 2, 1024)] * 3
    sensitivity = [{8: 1e-6, 4: 1e-4, 2: 1e-2}, {8: 5e-6, 4: 2e-5}, {8: 2e-3}]
    assert plan_bits(sensitivity, slots, 0.0) == [UNCOMPRESSED] * 3
    assert plan_bits(sensitivity, slots, 1e-5) == [8, 8, UNCOMPRESSED]
    assert plan_bits(sensitivity, slots, 1.5e-4) == [4, 4, UNCOMPRESSED]
    # Slot 1 has no 2-bit estimate (pruned), so it can never go below 4 bits.
    assert plan_bits(sensitivity, slots, 1.0) == [2, 4, 8]
    assert plan_bits(sensitivity, slots, 1.0, bits=(8,)) == [8, 8, 8]


def _calibration(block, budget, seed=0):
    x, ids = _block_inputs(seed=seed)
    held_x, held_ids = _block_inputs(seed=seed + 1)
    compressor = ActivationCompressor(block, error_budget=budget)

    def runner(inputs, ids_):
        def run(plan):
            return _block_grads(block, inputs, ids_, compressor, plan=plan)

        return run

    metrics = compressor.calibrate(runner(x, ids), runner(held_x, held_ids))
    return compressor, metrics


def test_calibration_compresses_within_budget_on_both_batches_cpu():
    torch.manual_seed(0)
    block = _Block()
    compressor, metrics = _calibration(block, budget=0.02)
    c = compressor.calibration
    assert any(bits != UNCOMPRESSED for bits in compressor.plan)
    assert c["calibration_error"] <= 0.02 and c["held_out_error"] <= 0.02
    assert metrics["actc_held_out_error"] == c["held_out_error"]
    assert metrics["actc_plan_stored_fraction"] < 1.0
    assert c["noise_floor"] < 1e-6  # CPU backward is deterministic
    assert len(c["sensitivity"]) == c["slots"] == 3


def test_calibration_bisects_after_an_over_budget_plan_cpu():
    # Synthetic joint errors: 8-bit slots behave like BF16 rounding noise (one
    # shared contribution, however many are compressed) while 4-bit slots add
    # up, so rescaling from the first plan's error overshoots.
    torch.manual_seed(0)
    block = nn.Sequential(*(nn.Linear(256, 256) for _ in range(6)))
    x = torch.randn(512, 256, requires_grad=True)
    compressor = ActivationCompressor(block, error_budget=0.01)

    def run(plan):
        block.zero_grad(set_to_none=True)
        with compressor.capture(plan):
            block(x).sum().backward()
        plan = compressor.plan if isinstance(plan, str) else plan
        squared = 0.0
        if plan is not None and any(bits != UNCOMPRESSED for bits in plan):
            squared = 2.0e-5 + sum(1.4e-5 for bits in plan if bits == 4) + sum(1.0 for bits in plan if bits == 2)
        reference = torch.ones(1000)
        return [reference + math.sqrt(squared)]

    compressor.calibrate(run, run)
    c = compressor.calibration
    errors = [max(r["calibration_error"], r["held_out_error"]) for r in c["rounds"]]
    assert any(error > 0.01 for error in errors)  # the rescale overshot ...
    assert 0.0072 <= c["calibration_error"] <= 0.01  # ... and the bracket found the window
    assert compressor.plan.count(4) == 4 and compressor.plan.count(8) == 2
    assert len(c["rounds"]) <= 6


def test_calibration_falls_back_to_uncompressed_when_nothing_fits_cpu():
    torch.manual_seed(0)
    block = _Block()
    compressor, metrics = _calibration(block, budget=1e-7)
    assert compressor.plan == [UNCOMPRESSED] * 3
    assert metrics["actc_uncompressed_fallback"] == 1.0
    assert metrics["actc_plan_stored_fraction"] == 1.0


def test_check_keeps_a_plan_within_budget_and_recalibrates_one_over_it_cpu():
    torch.manual_seed(0)
    block = _Block()
    compressor, _ = _calibration(block, budget=0.02)
    plan = list(compressor.plan)
    x, ids = _block_inputs(seed=7)
    held_x, held_ids = _block_inputs(seed=8)

    def run(plan_):
        return _block_grads(block, x, ids, compressor, plan=plan_)

    def held_out(plan_):
        return _block_grads(block, held_x, held_ids, compressor, plan=plan_)

    metrics = compressor.check(run, held_out)
    assert 0 < metrics["actc_check_error"] <= 0.02 and "actc_recalibrated" not in metrics
    assert compressor.plan == plan
    compressor.error_budget = 1e-7  # the same plan is now over budget
    metrics = compressor.check(run, held_out)
    assert metrics["actc_recalibrated"] == 1.0 and metrics["actc_uncompressed_fallback"] == 1.0
    assert compressor.plan == [UNCOMPRESSED] * 3


def test_plan_state_round_trip_and_settings_check_cpu(tmp_path):
    torch.manual_seed(0)
    block = _Block()
    compressor, _ = _calibration(block, budget=0.02)
    compressor.save(tmp_path)
    assert (tmp_path / PLAN_FILE).is_file()
    restored = ActivationCompressor(block, error_budget=0.02)
    assert restored.load(tmp_path)
    assert restored.plan == compressor.plan and restored.signatures == compressor.signatures
    assert not ActivationCompressor(block, error_budget=0.05).load(tmp_path)
    assert not ActivationCompressor(block, error_budget=0.02, bits=(8,)).load(tmp_path)
    assert not ActivationCompressor(block).load(tmp_path / "missing")


def test_plan_follows_signatures_when_other_slots_disappear_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    compressor = ActivationCompressor(block)
    # Calibrated with an extra (dropped) slot of another shape at position 0;
    # the remaining slots keep their bits by (signature, occurrence).
    compressor.signatures = [("torch.float32", 2, 7), ("torch.float32", 2, 256), ("torch.float32", 2, 512)] + [
        ("torch.float32", 2, 512)
    ]
    compressor.plan = [8, UNCOMPRESSED, 4, 8]
    _block_grads(block, x, ids, compressor)
    stats = compressor.last_capture.stats
    assert stats.compressed_slots == 2 and stats.plan_misses == 0
    assert stats.packed_bytes == 512 * 512 * (4 + 8) // 8


def test_plan_miss_keeps_unexpected_slots_uncompressed_cpu():
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    compressor = ActivationCompressor(block)
    compressor.plan = [8]
    compressor.signatures = [("torch.float32", 2, 999)]
    _block_grads(block, x, ids, compressor)
    stats = compressor.last_capture.stats
    assert stats.compressed_slots == 0 and stats.plan_misses == 3


def test_runtime_config_validates_activation_compression_cpu():
    assert RuntimeConfig().activation_compression == "none"
    runtime = RuntimeConfig(activation_compression="adaptive", activation_compression_bits=[8, 4])
    assert runtime.activation_compression_bits == (8, 4)
    for kwargs, message in (
        ({"activation_compression": "int8"}, "activation_compression must"),
        ({"activation_compression_error_budget": 0.0}, "error_budget"),
        ({"activation_compression_bits": (8, 3)}, "bits"),
        ({"activation_compression_check_interval": -1}, "interval"),
    ):
        with pytest.raises(ValueError, match=message):
            RuntimeConfig(**kwargs)


def test_engine_config_limits_activation_compression_to_one_dense_gpu_cpu(monkeypatch):
    # Validate layouts without the visible-device check of GPU hosts.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runtime = {"activation_compression": "adaptive"}
    dense = ModelConfig(num_attention_heads=4, num_key_value_heads=4, intermediate_size=16, vocab_size=32)
    EngineConfig(model=dense, tp_size=1, devices=[0], runtime=RuntimeConfig(**runtime))
    with pytest.raises(ValueError, match="one CUDA training GPU"):
        EngineConfig(model=dense, tp_size=2, devices=[0, 1], runtime=RuntimeConfig(**runtime))
    with pytest.raises(ValueError, match="one CUDA training GPU"):
        EngineConfig(model=dense, tp_size=1, devices=[0, 1], runtime=RuntimeConfig(**runtime))
    with pytest.raises(ValueError, match="full-parameter"):
        EngineConfig(model=dense, devices=[0], runtime=RuntimeConfig(**runtime), lora=LoraConfig(rank=4, alpha=8))
    moe = ModelConfig(num_attention_heads=4, num_key_value_heads=4, intermediate_size=16, vocab_size=32, num_experts=4)
    with pytest.raises(ValueError, match="dense"):
        EngineConfig(model=moe, devices=[0], runtime=RuntimeConfig(**runtime))
    # Rollout partitions share the runtime config but never compress.
    EngineConfig(model=dense, tp_size=1, devices=[0, 1], runtime=RuntimeConfig(**runtime), role="rollout")


def test_trainer_configs_forward_activation_compression_to_the_runtime_cpu():
    from areno.api.trainer_config import PolicyTrainerConfig, TrainerConfig

    options = dict(
        ckpt="model",
        dataset_path="data",
        backend="cuda",
        activation_compression="adaptive",
        activation_compression_error_budget=0.02,
        activation_compression_bits=(8, 4),
        activation_compression_check_interval=50,
    )
    # RolloutTrainerConfig overrides cuda_config, so check both builders.
    for config in (TrainerConfig(algo="sft", **options), PolicyTrainerConfig(algo="gspo", **options)):
        runtime = config.cuda_config().runtime
        assert runtime["activation_compression"] == "adaptive"
        assert runtime["activation_compression_error_budget"] == 0.02
        assert runtime["activation_compression_bits"] == (8, 4)
        assert runtime["activation_compression_check_interval"] == 50
        RuntimeConfig(**runtime)
    with pytest.raises(ValueError, match="activation_compression must"):
        TrainerConfig(algo="sft", ckpt="m", dataset_path="d", backend="cuda", activation_compression="int4")
    with pytest.raises(ValueError, match="CUDA backend"):
        TrainerConfig(algo="sft", ckpt="m", dataset_path="d", backend="mlx", activation_compression="adaptive")


def test_relative_error_handles_missing_gradients_cpu():
    ref = [torch.ones(3), None, torch.zeros(2)]
    assert relative_error(ref, ref) == 0.0
    assert math.isclose(relative_error([torch.zeros(3), None, torch.zeros(2)], ref), 1.0)
    assert math.isclose(relative_error([torch.ones(3), torch.ones(4), torch.zeros(2)], ref), 2.0 / math.sqrt(3))


def test_microbatch_peaks_span_the_optimizer_step_cpu(monkeypatch):
    from areno.engine import training

    class Accelerator:
        # Allocator stand-in: forward/backward peaks at 70 bytes, the update at 40.
        peak = 0

        def synchronize(self, device):
            pass

        def reset_peak_memory_stats(self, device):
            self.peak = 0

        def max_memory_allocated(self, device):
            return self.peak

        max_memory_reserved = max_memory_allocated

        def memory_allocated(self, device):
            return 10

        def get_device_properties(self, device):
            return SimpleNamespace(total_memory=100)

        def empty_cache(self):
            pass

    accelerator = Accelerator()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))

        def forward(self, input_ids, **kwargs):
            accelerator.peak = max(accelerator.peak, 70)
            return SimpleNamespace(logits_shard=self.weight.expand(input_ids.numel(), -1))

        def finalize_router_expert_bias(self, group, dp_group):
            pass

    def step():
        accelerator.peak = max(accelerator.peak, 40)

    def _dummy_policy_loss():
        pass

    model = Model()
    worker = SimpleNamespace(
        device=torch.device("cuda", 0),
        model=model,
        _train_state_ready=True,
        _global_step=0,
        adapter_registry=None,
        multimodal_lr_schedules={},
        grad_clip_norm=None,
        config=SimpleNamespace(
            runtime=SimpleNamespace(activation_checkpointing=False),
            model=SimpleNamespace(model_type="qwen3"),
            effective_sequence_parallel=False,
        ),
        optimizer=SimpleNamespace(lr=1e-3, step=step, zero_grad=lambda set_to_none: None),
        loss_fn=lambda pack, logprobs: (logprobs.sum(), {}),
    )
    ctx = SimpleNamespace(dp_rank=0, is_rank0=True, world_size=1, dp_size=1, group=None, dp_group=None)
    monkeypatch.setattr(training, "accelerator_module", lambda device: accelerator)
    monkeypatch.setattr(training, "get_tp_context", lambda: ctx)
    monkeypatch.setattr(training, "_pack_train_data", lambda pack: pack)
    monkeypatch.setattr(training, "to_device", lambda pack, device: pack)
    monkeypatch.setattr(training, "_train_meta", lambda *a, **kw: SimpleNamespace(sequence_parallel=False))
    monkeypatch.setattr(training, "packed_next_token_logprobs", lambda logits, *a: logits.sum(-1))
    monkeypatch.setattr(training, "_grad_norms", lambda parameters, groups: {"global": 1.0})
    manager = training.TrainingManager(worker)
    monkeypatch.setattr(manager, "_lr_for_step", lambda step: 1e-3)
    monkeypatch.setattr(manager, "_set_multimodal_lrs", lambda step: None)
    pack = {"input_ids": torch.tensor([1, 2]), "train_cu_seqlens": torch.tensor([0, 2]), "_loss_fn": _dummy_policy_loss}

    metrics = manager._train_step([pack], allow_step=True, grad_scale=1)["metrics"]
    assert metrics["train_peak_allocated_bytes"] == 70.0
    assert metrics["optimizer_peak_allocated_bytes"] == 40.0
    # The auto-tune probe still measures the whole microbatch, update included.
    assert metrics["auto_tune_worker_peak_mem_frac"] == 0.7


def test_capture_offloads_what_it_stores_instead_of_the_decoder_hooks_cpu(monkeypatch):
    from areno.engine.runtime.decoder import decoder_activation_offload

    monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS", raising=False)
    cuda_states, meta = SimpleNamespace(is_cuda=True), SimpleNamespace()
    # Decoders move saved activations to host memory by default. Entered inside the
    # forward, those hooks would shadow the capture's, so under a capture the decoder
    # enters an offload region instead and the capture moves what it stores.
    assert isinstance(decoder_activation_offload(cuda_states, meta), torch.autograd.graph.save_on_cpu)
    with ActivationCompressor(nn.Linear(4, 4)).capture(None):
        region = decoder_activation_offload(cuda_states, meta)
        assert not isinstance(region, torch.autograd.graph.save_on_cpu)
        with region:
            assert offloading()
        assert not offloading()
        monkeypatch.setenv("ARENO_OFFLOAD_ACTIVATIONS", "0")
        with decoder_activation_offload(cuda_states, meta):
            assert not offloading()
    monkeypatch.delenv("ARENO_OFFLOAD_ACTIVATIONS")
    assert isinstance(decoder_activation_offload(cuda_states, meta), torch.autograd.graph.save_on_cpu)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_offload_region_moves_stores_to_host_memory_with_the_same_gradients_cpu(checkpointed):
    torch.manual_seed(0)
    block = _Block()
    x, ids = _block_inputs()
    wide = ("torch.float32", 2, 512)
    signatures = [("torch.float32", 2, 256)] if checkpointed else [("torch.float32", 2, 256), wide, wide]
    plan = [8] if checkpointed else [8, UNCOMPRESSED, 8]

    def run(offload):
        # One capture of a fresh compressor each: the same seed gives the same codes.
        compressor = ActivationCompressor(block, seed=3)
        compressor.signatures = list(signatures)
        block.zero_grad(set_to_none=True)
        with compressor.capture(plan), offload_region() if offload else nullcontext():
            out = checkpoint(block, x * 1.0, ids, use_reentrant=False) if checkpointed else block(x, ids)
        out.square().mean().backward()
        return [p.grad.clone() for p in block.parameters()], compressor.last_capture.stats

    resident, kept = run(offload=False)
    offloaded, moved = run(offload=True)
    assert all(torch.equal(a, b) for a, b in zip(offloaded, resident))
    assert kept.offloaded_bytes == 0
    assert (moved.slots, moved.compressed_slots) == (kept.slots, kept.compressed_slots)
    assert moved.stored_bytes == kept.stored_bytes
    # Every stored slot plus the integer ids the embedding saves; weights and the buffer stay.
    assert moved.offloaded_bytes == moved.stored_bytes + ids.numel() * ids.element_size()


def test_storage_shared_with_an_uncompressed_save_is_a_slot_inside_an_offload_region_cpu():
    compressor = ActivationCompressor(nn.Linear(4, 4))
    base = torch.randn(512, 512)
    for region, slots in ((nullcontext(), []), (offload_region(), [("torch.float32", 2, 512)])):
        with compressor.capture(None) as state, region:
            state.pack(base.t())  # not a slot: non-contiguous
            state.pack(base)  # shares its storage
        # Outside a region the first save keeps the storage alive, so compressing the second
        # would free nothing; inside one both move to host memory and nothing is kept.
        assert state.signatures == slots


def test_offload_region_moves_slots_but_never_weights_or_buffers_cpu():
    block = _Block()
    x = torch.randn(512, 256)
    compressor = ActivationCompressor(block)
    compressor.signatures = [("torch.float32", 2, 256)] * 2
    transposed = block.up.weight.t()
    with compressor.capture([UNCOMPRESSED, 8]) as state, offload_region():
        for resident in (block.up.weight, transposed, block.offset):
            assert state.pack(resident) is resident
        kept = state.pack(x)
        packed = state.pack(x + 1.0)
    assert isinstance(kept, OffloadedActivation) and torch.equal(kept.restore(), x)
    assert isinstance(packed, OffloadedActivation) and isinstance(packed.value, PackedActivation)
    assert packed.value.codes.device.type == "cpu" and packed.device == x.device
    assert torch.equal(dequantize(packed.restore()), dequantize(packed.value))
    assert compressor.last_capture.stats.offloaded_bytes == kept.host_bytes + packed.host_bytes


class _LabelModel(nn.Module):
    def __init__(self, vocab: int = 64, width: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, input_ids, **kwargs):
        hidden = self.embed(input_ids)
        return SimpleNamespace(hidden_states=hidden + self.down(F.silu(self.up(hidden))))


def _rlcd_pack(stage: int, seed: int) -> dict:
    from areno.api.algorithms import get_algorithm
    from areno.api.backend.cuda.training import make_train_pack
    from areno.api.models import TrainSequence

    # Two question groups of two sampled rationales; 528 tokens, so hidden states are slots.
    generator = torch.Generator().manual_seed(seed)
    label = {"ids": [1, 2], "target": [1.0, 0.0], "temperature": 1.0, "rlcd_stage": stage, "samples": 2}
    rows = [
        TrainSequence(
            tokens=torch.randint(3, 64, (132,), generator=generator).tolist(),
            prompt_mask=[True] * 8 + [False] * 124,
            logprobs=[0.0] * 132,
            features={"label_jev": {**label, "group": group}},
        )
        for group in (0, 0, 1, 1)
    ]
    pack = make_train_pack(rows)
    pack.pop("features", None)
    pack["_loss_fn"] = get_algorithm("rlcd").default_loss_fn
    pack["_label_questions"] = [row.features["label_jev"] for row in rows]
    pack["_bi_attn"] = False
    return pack


def test_rlcd_stage_two_compresses_only_the_training_forward_cpu():
    """#718's no-grad reference forward runs before the capture and stays exact."""
    from areno.engine import training

    torch.manual_seed(0)
    model = _LabelModel()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(
            runtime=SimpleNamespace(activation_checkpointing=False),
            model=SimpleNamespace(model_type="qwen3"),
            effective_sequence_parallel=False,
        ),
        loss_fn=lambda pack, logprobs: pack["_loss_fn"](pack, logprobs),
    )

    def backward(compressor, pack, plan="current"):
        manager = training.TrainingManager(worker)
        manager.activation_compression = compressor
        # As after some stage-2 updates: the actor no longer equals its reference snapshot.
        manager._rlcd_reference = {name: param * 1.01 for name, param in before.items()}
        model.zero_grad(set_to_none=True)
        packed, _, _, loss, _ = manager._backward_microbatch(model, dict(pack), grad_scale=1, plan=plan)
        return [param.grad.clone() for param in model.parameters()], packed, loss.detach()

    stage_two, held_out = _rlcd_pack(2, seed=1), _rlcd_pack(2, seed=2)
    exact, packed, exact_loss = backward(None, stage_two)
    reference, actions = packed["_rlcd_reference"], packed["_rlcd_actions"]
    assert reference.grad_fn is None and not torch.equal(reference, actions)

    compressor = ActivationCompressor(model, error_budget=0.02)
    backward(compressor, _rlcd_pack(1, seed=1), plan=None)
    stage_one_slots = compressor.last_capture.signatures
    kept, packed, kept_loss = backward(compressor, stage_two, plan=None)
    # The reference forward adds no slots, and functional_call has restored the actor's
    # weights, which the capture never treats as slots.
    assert compressor.last_capture.signatures == stage_one_slots
    assert len(stage_one_slots) == compressor.last_capture.stats.slots == 3
    assert all(torch.equal(param, before[name]) for name, param in model.named_parameters())
    assert all(torch.equal(a, b) for a, b in zip(kept, exact)) and torch.equal(kept_loss, exact_loss)

    compressor.signatures = list(stage_one_slots)
    eight, packed, loss = backward(compressor, stage_two, plan=[8, 8, 8])
    assert compressor.last_capture.stats.compressed_slots == 3 and compressor.last_capture.stats.plan_misses == 0
    # Forward values, and with them both logprob terms and the loss, do not change; gradients stay close.
    assert torch.equal(packed["_rlcd_reference"], reference) and torch.equal(packed["_rlcd_actions"], actions)
    assert torch.equal(loss, exact_loss)
    assert 0 < relative_error(eight, exact) < 0.05

    metrics = compressor.calibrate(
        lambda plan: backward(compressor, stage_two, plan=plan)[0],
        lambda plan: backward(compressor, held_out, plan=plan)[0],
    )
    assert metrics["actc_uncompressed_fallback"] == 0.0
    assert compressor.calibration["calibration_error"] <= 0.02
    assert compressor.calibration["held_out_error"] <= 0.02

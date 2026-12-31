"""Opt-in adaptive compression of the activations autograd saves for backward.

The compressor is a thin layer over ``torch.autograd.graph.saved_tensors_hooks``:
while :meth:`ActivationCompressor.capture` is active, every tensor a training
forward saves for backward is either kept as it is or stored as a low-bit
GACT-style encoding (Liu et al., ICML 2022) and reconstructed with its original
shape and dtype when backward needs it. The forward math is unchanged.

Encoding
    A compressed tensor is flattened and cut into groups of ``GROUP_SIZE``
    elements. Every group stores an FP32 minimum and step and ``bits``-wide
    unsigned codes (2, 4 or 8 bits) produced with unbiased stochastic rounding
    from a counter-based hash, so results are deterministic for a fixed seed.
    With ``outlier_divisor >= 2``, the ``1 / outlier_divisor`` channels with the
    largest absolute value are kept exactly in the original dtype and excluded
    from the group ranges, because transformer hidden states carry a few
    channels orders of magnitude larger than the rest. ``outlier_divisor=0``
    disables outlier extraction and quantizes every channel. ``outlier_divisor=1``
    is rejected: it would keep every channel exact while still storing codes,
    scales and indices, which is strictly larger than the uncompressed tensor.
    The default remains ``OUTLIER_DIVISOR`` (1/64) for backward compatibility.

Eligibility
    Only floating, contiguous, at least 2-D tensors of at least ``min_numel``
    elements are compressed. Parameters, buffers and their views (matched by
    storage), leaf tensors that require grad, everything saved inside
    :func:`saved_uncompressed` (the training attention kernels) and every save
    while no capture is active stay untouched.

Plan
    Which bit width and outlier divisor each *slot* (the saved tensors numbered
    in forward order) uses is the :class:`CompressionPlan`. ``adaptive`` plans
    come from :func:`calibrate_plan`: every slot is compressed alone at each
    candidate ``(bit width, outlier divisor)`` option to measure its gradient
    sensitivity (relative L2 change of all parameter gradients), a greedy
    monotonic byte-saving selection maximizes saved bytes per squared error
    inside the budget, and the assembled plan is measured on the
    calibration batch and a held-out batch. When either exceeds the budget the
    target is tightened and the selection repeats; an all-uncompressed plan is
    always valid and is the final fallback. Plan files written by the original
    bit-width-only version load with the legacy 1/64 divisor.

Offload
    ``torch.autograd.graph.save_on_cpu`` installs its own saved-tensor hooks,
    which would shadow the capture and silently keep decoder activations out of
    compression. While a capture is active, :func:`decoder_activation_offload`
    therefore returns :func:`offload_region` instead: the capture compresses
    first and then moves what it stores (packed payloads, kept slots and other
    offloadable saves, never weights or buffers) to host memory itself.
"""

from __future__ import annotations

import json
import math
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

GROUP_SIZE = 64
OUTLIER_DIVISOR = 64
MIN_NUMEL = 4096
UNCOMPRESSED = 16
SUPPORTED_BITS = (8, 4, 2)
PLAN_FILENAME = "activation_compression_plan.json"
STATE_VERSION = 1
PLAN_ROUNDS = 6

_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _slot_signature_matches(
    expected_shape: tuple[int, ...], expected_dtype: str, shape: tuple[int, ...], dtype: str
) -> bool:
    """Whether a runtime activation slot still fits a calibrated signature.

    Batch/sequence/token dimensions vary across microbatches in variable-length
    SFT, so only the architecture-defined parts must match: dtype, rank and the
    trailing hidden dimension. A hidden-size or dtype change is a real mismatch
    and callers fall back to exact storage or skip held-out validation.
    """

    if expected_dtype != dtype or len(expected_shape) != len(shape):
        return False
    return int(expected_shape[-1]) == int(shape[-1])


_MASK31 = 0x7FFFFFFF

_ACTIVE: ActivationCompressor | None = None
_OFFLOAD_DEPTH = 0
_UNCOMPRESSED_DEPTH = 0


def capturing() -> bool:
    """Whether a compression capture owns the activations saved right now."""

    return _ACTIVE is not None


def offloading() -> bool:
    """Whether the active capture stores what it keeps in host memory."""

    return _OFFLOAD_DEPTH > 0


@contextmanager
def saved_uncompressed() -> Iterator[None]:
    """Keep tensors saved inside the context out of compression and slot numbering."""

    global _UNCOMPRESSED_DEPTH
    _UNCOMPRESSED_DEPTH += 1
    try:
        yield
    finally:
        _UNCOMPRESSED_DEPTH -= 1


@contextmanager
def offload_region() -> Iterator[None]:
    """Move what the active capture stores for tensors saved inside to host memory."""

    global _OFFLOAD_DEPTH
    _OFFLOAD_DEPTH += 1
    try:
        yield
    finally:
        _OFFLOAD_DEPTH -= 1


def _stochastic_uniform(count: int, *, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic counter-based hash uniforms in [0, 1) for stochastic rounding."""

    index = torch.arange(count, device=device, dtype=torch.int64)
    x = (index * 0x9E3779B1 + (seed & _MASK31) * 0x85EBCA6B + 0x165667B1) & _MASK31
    x = ((x ^ (x >> 15)) * 0x2C1B3C6D) & _MASK31
    x = ((x ^ (x >> 12)) * 0x297A2D39) & _MASK31
    x = x ^ (x >> 15)
    return (x & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


@dataclass(slots=True)
class PackedActivation:
    """Reconstruction metadata and packed codes for one saved tensor."""

    codes: torch.Tensor
    minimum: torch.Tensor
    step: torch.Tensor
    outliers: torch.Tensor | None
    outlier_index: torch.Tensor | None
    shape: tuple[int, ...]
    dtype: torch.dtype
    bits: int
    numel: int
    group_size: int = GROUP_SIZE
    outlier_divisor: int = 0
    # Original device when the payload was moved to host memory; None otherwise.
    device: torch.device | None = None

    @property
    def raw_bytes(self) -> int:
        """Bytes the tensor occupied before compression."""

        return self.numel * torch.empty(0, dtype=self.dtype).element_size()

    @property
    def codes_bytes(self) -> int:
        """Packed low-bit code bytes (``bits``-wide codes, byte-aligned)."""

        return self.codes.numel()

    @property
    def scale_bytes(self) -> int:
        return self.minimum.numel() * self.minimum.element_size() + self.step.numel() * self.step.element_size()

    @property
    def outlier_bytes(self) -> int:
        total = 0
        if self.outlier_index is not None:
            total += self.outlier_index.numel() * self.outlier_index.element_size()
        if self.outliers is not None:
            total += self.outliers.numel() * self.outliers.element_size()
        return total

    @property
    def stored_bytes(self) -> int:
        return self.codes_bytes + self.scale_bytes + self.outlier_bytes

    @property
    def workspace_bytes(self) -> int:
        """Peak FP32 working buffer an unpack materializes while rebuilding the tensor."""

        return self.minimum.numel() * self.group_size * 4


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``bits``-wide unsigned codes (``bits`` divides 8) into uint8 bytes."""

    if bits == 8:
        return codes.contiguous()
    per_byte = 8 // bits
    grouped = codes.reshape(-1, per_byte)
    packed = grouped[:, 0].clone()
    for column in range(1, per_byte):
        packed |= grouped[:, column] << (bits * column)
    return packed


def _unpack_codes(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    """Inverse of :func:`_pack_codes`."""

    if bits == 8:
        return packed[:count]
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    columns = [((packed >> (bits * column)) & mask) for column in range(per_byte)]
    return torch.stack(columns, dim=1).reshape(-1)[:count]


def quantize(
    x: torch.Tensor,
    bits: int,
    *,
    group_size: int = GROUP_SIZE,
    outlier_divisor: int = OUTLIER_DIVISOR,
    seed: int = 0,
) -> PackedActivation:
    """Encode a floating tensor as group-wise ``bits``-wide codes plus FP32 ranges.

    ``outlier_divisor=0`` disables exact outlier-channel preservation; a value
    ``>= 2`` keeps ``channels // outlier_divisor`` channels exact when the
    trailing dimension is divisible by ``group_size`` (e.g. 64 -> 1/64 of the
    channels, 32 -> 1/32). ``outlier_divisor=1`` is rejected because it would
    keep every channel exact while still storing codes, scales and indices.
    """

    if bits not in SUPPORTED_BITS:
        raise ValueError(f"unsupported activation compression bits: {bits}")
    if x.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"only floating tensors can be compressed, got {x.dtype}")
    if x.numel() == 0:
        raise ValueError("cannot compress an empty tensor")
    if group_size < 8 or group_size % 8:
        raise ValueError("group_size must be a positive multiple of 8")
    if (
        isinstance(outlier_divisor, bool)
        or not isinstance(outlier_divisor, int)
        or outlier_divisor < 0
        or outlier_divisor == 1
    ):
        raise ValueError("outlier_divisor must be 0 or an integer >= 2")
    if not x.is_contiguous():
        x = x.contiguous()
    shape = tuple(x.shape)
    numel = x.numel()
    levels = 1 << bits
    device = x.device

    outlier_index: torch.Tensor | None = None
    outliers: torch.Tensor | None = None
    flat_mask: torch.Tensor | None = None
    channels = shape[-1] if x.ndim >= 2 else 0
    if outlier_divisor > 0 and channels >= outlier_divisor and channels % group_size == 0:
        rows = numel // channels
        outlier_k = channels // outlier_divisor
        channel_max = x.reshape(rows, channels).abs().amax(dim=0)
        outlier_index = torch.topk(channel_max, outlier_k, sorted=False).indices.sort().values.to(torch.int32)
        outliers = x.reshape(rows, channels).index_select(1, outlier_index.to(torch.int64)).clone()
        mask = torch.zeros(rows, channels, dtype=torch.bool, device=device)
        mask[:, outlier_index.to(torch.int64)] = True
        flat_mask = mask.reshape(numel)

    groups = (numel + group_size - 1) // group_size
    padded = groups * group_size
    flat = x.reshape(numel).to(torch.float32)
    if padded > numel:
        flat = torch.cat((flat, flat.new_zeros(padded - numel)))
        if flat_mask is not None:
            flat_mask = torch.cat((flat_mask, flat_mask.new_zeros(padded - numel)))
    grouped = flat.view(groups, group_size)

    if flat_mask is not None:
        mask_groups = flat_mask.view(groups, group_size)
        minimum = grouped.masked_fill(mask_groups, float("inf")).amin(dim=1)
        maximum = grouped.masked_fill(mask_groups, float("-inf")).amax(dim=1)
        empty = ~torch.isfinite(minimum) | ~torch.isfinite(maximum)
        if bool(empty.any()):
            minimum = torch.where(empty, torch.zeros_like(minimum), minimum)
            maximum = torch.where(empty, torch.zeros_like(maximum), maximum)
    else:
        mask_groups = None
        minimum = grouped.amin(dim=1)
        maximum = grouped.amax(dim=1)

    step = (maximum - minimum) / float(levels - 1)
    positive = step > 0
    safe_step = torch.where(positive, step, torch.ones_like(step))
    scaled = (grouped - minimum.unsqueeze(1)) / safe_step.unsqueeze(1)
    scaled = torch.where(positive.unsqueeze(1), scaled, torch.zeros_like(scaled)).clamp_(0.0, float(levels - 1))
    lower = scaled.floor()
    fraction = scaled - lower
    threshold = _stochastic_uniform(padded, seed=seed, device=device).view(groups, group_size)
    codes = (lower + (threshold < fraction).to(torch.float32)).clamp_(0.0, float(levels - 1)).to(torch.uint8)
    if mask_groups is not None:
        codes = codes.masked_fill(mask_groups, 0)

    return PackedActivation(
        codes=_pack_codes(codes.reshape(-1), bits),
        minimum=minimum.to(torch.float32),
        step=step.to(torch.float32),
        outliers=outliers,
        outlier_index=outlier_index,
        shape=shape,
        dtype=x.dtype,
        bits=bits,
        numel=numel,
        group_size=group_size,
        outlier_divisor=outlier_divisor,
    )


def dequantize(packed: PackedActivation) -> torch.Tensor:
    """Rebuild a tensor with the shape and dtype it was saved with."""

    groups = packed.minimum.numel()
    total = groups * packed.group_size
    values = _unpack_codes(packed.codes, packed.bits, total).view(groups, packed.group_size).to(torch.float32)
    values.mul_(packed.step.unsqueeze(1)).add_(packed.minimum.unsqueeze(1))
    out = values.reshape(-1)[: packed.numel].view(packed.shape).to(packed.dtype)
    if packed.outliers is not None and packed.outlier_index is not None:
        channels = packed.shape[-1]
        rows = packed.numel // channels
        out.view(rows, channels)[:, packed.outlier_index.to(torch.int64)] = packed.outliers.to(packed.dtype)
    return out


def quantize_dequantize(
    x: torch.Tensor,
    bits: int,
    *,
    group_size: int = GROUP_SIZE,
    outlier_divisor: int = OUTLIER_DIVISOR,
    seed: int = 0,
) -> torch.Tensor:
    """Quantize and immediately rebuild ``x`` (the round-trip the hooks perform)."""

    return dequantize(quantize(x, bits, group_size=group_size, outlier_divisor=outlier_divisor, seed=seed))


@dataclass(slots=True)
class SlotRecord:
    """What one saved tensor cost during a capture."""

    index: int
    shape: tuple[int, ...]
    dtype: str
    numel: int
    elem_size: int
    bits: int
    raw_bytes: int
    outlier_divisor: int = 0
    stored_bytes: int = 0
    codes_bytes: int = 0
    scale_bytes: int = 0
    outlier_bytes: int = 0
    offloaded: bool = False


class _HostTensor:
    """An uncompressed tensor parked in host memory until backward."""

    __slots__ = ("tensor", "device")

    def __init__(self, tensor: torch.Tensor, device: torch.device):
        self.tensor = tensor
        self.device = device


def _pin(tensor: torch.Tensor) -> torch.Tensor:
    try:
        return tensor.pin_memory()
    except RuntimeError:
        return tensor


class _CaptureState:
    """Per-capture hook pair and the records of everything it stored."""

    def __init__(
        self,
        compressor: ActivationCompressor,
        model: nn.Module | None,
        override: Callable[[int], int | tuple[int, int]] | None,
    ):
        self.compressor = compressor
        self.override = override
        self.slots: list[SlotRecord] = []
        self.plan_mismatches = 0
        self.offloaded_bytes = 0
        # Saved tensors are deduplicated by identity of the live Python tensor
        # object, never by storage address: once a packed tensor is dropped by
        # the forward its storage can be freed and reused by a later save of
        # the same shape, which a pointer key would silently alias. The weak
        # reference also keeps the original storage free to be reclaimed.
        self._handles: dict[int, tuple[weakref.ref[torch.Tensor], Any]] = {}
        self._excluded: set[int] = set()
        if model is not None:
            for parameter in model.parameters():
                self._excluded.add(parameter.untyped_storage().data_ptr())
            for buffer in model.buffers():
                self._excluded.add(buffer.untyped_storage().data_ptr())

    # -- hook side ---------------------------------------------------------
    @torch.no_grad()
    def pack(self, tensor: torch.Tensor) -> Any:
        key = id(tensor)
        entry = self._handles.get(key)
        if entry is not None and entry[0]() is tensor:
            return entry[1]
        handle = self._pack_new(tensor)
        self._handles[key] = (weakref.ref(tensor), handle)
        return handle

    @torch.no_grad()
    def unpack(self, handle: Any) -> torch.Tensor:
        if isinstance(handle, PackedActivation):
            return dequantize(_payload_to_device(handle))
        if isinstance(handle, _HostTensor):
            return handle.tensor.to(handle.device)
        return handle

    # -- packing -----------------------------------------------------------
    def _is_weight(self, tensor: torch.Tensor) -> bool:
        return tensor.untyped_storage().data_ptr() in self._excluded

    def _eligible(self, tensor: torch.Tensor) -> bool:
        if _UNCOMPRESSED_DEPTH > 0:
            return False
        if tensor.dtype not in _FLOAT_DTYPES:
            return False
        if tensor.ndim < 2 or tensor.numel() < self.compressor.min_numel:
            return False
        if not tensor.is_contiguous():
            return False
        if self._is_weight(tensor):
            return False
        if tensor.is_leaf and tensor.requires_grad:
            return False
        return True

    def _choice_for(self, index: int, shape: tuple[int, ...], dtype: str) -> tuple[int, int]:
        """Return ``(bits, outlier_divisor)`` for one slot.

        Calibration overrides may return either the legacy bit-width integer
        (which uses the original 1/64 outlier divisor) or a ``(bits, divisor)``
        tuple for a calibrated two-dimensional option.
        """

        if self.override is not None:
            raw = self.override(index)
            if isinstance(raw, (tuple, list)):
                if len(raw) != 2:
                    raise ValueError("activation compression override tuple must be (bits, outlier_divisor)")
                bits, divisor = int(raw[0]), raw[1]
                if isinstance(divisor, bool) or not isinstance(divisor, int) or divisor < 0 or divisor == 1:
                    raise ValueError("outlier_divisor must be 0 or an integer >= 2")
            else:
                bits, divisor = int(raw), OUTLIER_DIVISOR
            if bits not in SUPPORTED_BITS:
                return UNCOMPRESSED, 0
            return bits, divisor
        plan = self.compressor.plan
        if plan is None or index >= len(plan.bits):
            return UNCOMPRESSED, 0
        if not self._plan_matches(plan.signatures[index], shape, dtype):
            self.plan_mismatches += 1
            return UNCOMPRESSED, 0
        if plan.bits[index] == UNCOMPRESSED:
            return UNCOMPRESSED, 0
        return plan.bits[index], plan.outlier_divisors[index]

    @staticmethod
    def _plan_matches(expected: tuple[tuple[int, ...], str], shape: tuple[int, ...], dtype: str) -> bool:
        """Check a runtime slot against a calibrated plan signature.

        Batch/sequence/token dimensions vary between microbatches in normal
        SFT (variable-length rows), so only the architecture-defined parts must
        match: dtype, rank and the trailing hidden dimension. Everything else
        changing (e.g. hidden size or dtype) is a real mismatch and falls back
        to exact storage.
        """

        expected_shape, expected_dtype = expected
        return _slot_signature_matches(expected_shape, expected_dtype, shape, dtype)

    def _pack_new(self, tensor: torch.Tensor) -> Any:
        if not self._eligible(tensor):
            return self._keep(tensor)
        index = len(self.slots)
        shape = tuple(tensor.shape)
        dtype_name = str(tensor.dtype).replace("torch.", "")
        bits, outlier_divisor = self._choice_for(index, shape, dtype_name)
        numel = tensor.numel()
        elem_size = tensor.element_size()
        record = SlotRecord(
            index=index,
            shape=shape,
            dtype=dtype_name,
            numel=numel,
            elem_size=elem_size,
            bits=bits,
            raw_bytes=numel * elem_size,
            outlier_divisor=outlier_divisor if bits != UNCOMPRESSED else 0,
        )
        self.slots.append(record)
        if bits == UNCOMPRESSED:
            record.stored_bytes = record.raw_bytes
            return self._keep(tensor)
        packed = quantize(
            tensor,
            bits,
            group_size=self.compressor.group_size,
            outlier_divisor=outlier_divisor,
            seed=self.compressor.seed + index,
        )
        record.stored_bytes = packed.stored_bytes
        record.codes_bytes = packed.codes_bytes
        record.scale_bytes = packed.scale_bytes
        record.outlier_bytes = packed.outlier_bytes
        if _OFFLOAD_DEPTH > 0 and tensor.device.type != "cpu":
            packed = _payload_to_host(packed)
            record.offloaded = True
            self.offloaded_bytes += packed.stored_bytes
        return packed

    def _keep(self, tensor: torch.Tensor) -> Any:
        """Store a tensor as it is (host memory inside an offload region)."""

        if _OFFLOAD_DEPTH > 0 and tensor.device.type != "cpu" and not self._is_weight(tensor):
            host = _pin(tensor.detach().to("cpu", copy=True))
            self.offloaded_bytes += host.numel() * host.element_size()
            return _HostTensor(host, tensor.device)
        return tensor

    # -- reporting ---------------------------------------------------------
    def release(self) -> None:
        """Drop dedupe references; from here on only the autograd graph owns the payloads."""

        self._handles.clear()

    def metrics(self) -> dict[str, float]:
        compressed = [slot for slot in self.slots if slot.bits != UNCOMPRESSED]
        raw = sum(slot.raw_bytes for slot in self.slots)
        stored = sum(slot.stored_bytes for slot in self.slots)
        return {
            "actc_slots": float(len(self.slots)),
            "actc_slots_compressed": float(len(compressed)),
            "actc_raw_bytes": float(raw),
            "actc_stored_bytes": float(stored),
            "actc_codes_bytes": float(sum(slot.codes_bytes for slot in compressed)),
            "actc_scale_bytes": float(sum(slot.scale_bytes for slot in compressed)),
            "actc_outlier_bytes": float(sum(slot.outlier_bytes for slot in compressed)),
            "actc_workspace_bytes": float(
                sum(slot.numel + (-slot.numel % self.compressor.group_size) for slot in compressed) * 4
            ),
            "actc_offloaded_bytes": float(self.offloaded_bytes),
            "actc_ratio": float(stored / raw) if raw else 0.0,
        }


def _payload_to_host(packed: PackedActivation) -> PackedActivation:
    """Copy a packed payload to CPU, remembering where it came from."""

    device = packed.device if packed.device is not None else packed.codes.device
    return PackedActivation(
        codes=_pin(packed.codes.to("cpu")),
        minimum=_pin(packed.minimum.to("cpu")),
        step=_pin(packed.step.to("cpu")),
        outliers=None if packed.outliers is None else _pin(packed.outliers.to("cpu")),
        outlier_index=None if packed.outlier_index is None else _pin(packed.outlier_index.to("cpu")),
        shape=packed.shape,
        dtype=packed.dtype,
        bits=packed.bits,
        numel=packed.numel,
        group_size=packed.group_size,
        outlier_divisor=packed.outlier_divisor,
        device=device,
    )


def _payload_to_device(packed: PackedActivation) -> PackedActivation:
    if packed.device is None:
        return packed
    device = packed.device
    packed.codes = packed.codes.to(device)
    packed.minimum = packed.minimum.to(device)
    packed.step = packed.step.to(device)
    if packed.outliers is not None:
        packed.outliers = packed.outliers.to(device)
    if packed.outlier_index is not None:
        packed.outlier_index = packed.outlier_index.to(device)
    packed.device = None
    return packed


@dataclass(slots=True)
class CompressionPlan:
    """Per-slot bit widths and outlier divisors chosen by calibration.

    ``outlier_divisors`` matches ``bits`` positionally and defaults to the
    legacy 1/64 divisor when omitted, so plans built by the original
    bit-width-only code and version-1 plan files without per-slot divisors keep
    their exact compression behavior.
    """

    bits: list[int]
    signatures: list[tuple[tuple[int, ...], str]]
    error_budget: float = 0.01
    calibration_error: float = 0.0
    validation_error: float | None = None
    step: int = 0
    rounds: int = 1
    outlier_divisors: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.bits) != len(self.signatures):
            raise ValueError("plan bits and signatures must have the same length")
        if not self.outlier_divisors:
            self.outlier_divisors = [OUTLIER_DIVISOR] * len(self.bits)
        else:
            self.outlier_divisors = list(self.outlier_divisors)
        if len(self.outlier_divisors) != len(self.bits):
            raise ValueError("plan bits, outlier divisors and signatures must have the same length")
        for bits in self.bits:
            if bits != UNCOMPRESSED and bits not in SUPPORTED_BITS:
                raise ValueError(f"unsupported bit width in plan: {bits}")
        for divisor in self.outlier_divisors:
            if isinstance(divisor, bool) or not isinstance(divisor, int) or divisor < 0 or divisor == 1:
                raise ValueError(f"unsupported outlier divisor in plan: {divisor}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "error_budget": self.error_budget,
            "calibration_error": self.calibration_error,
            "validation_error": self.validation_error,
            "step": self.step,
            "rounds": self.rounds,
            "slots": [
                {"shape": list(shape), "dtype": dtype, "bits": bits, "outlier_divisor": divisor}
                for bits, divisor, (shape, dtype) in zip(self.bits, self.outlier_divisors, self.signatures, strict=True)
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompressionPlan:
        if int(data.get("version", 0)) != STATE_VERSION:
            raise ValueError(f"unsupported activation compression plan version: {data.get('version')}")
        slots = data.get("slots")
        if not isinstance(slots, list):
            raise ValueError("activation compression plan is missing its slots")
        bits: list[int] = []
        divisors: list[int] = []
        signatures: list[tuple[tuple[int, ...], str]] = []
        for slot in slots:
            shape = slot.get("shape")
            dtype = slot.get("dtype")
            value = slot.get("bits")
            divisor = slot.get("outlier_divisor", OUTLIER_DIVISOR)
            if (
                not isinstance(shape, list)
                or not isinstance(dtype, str)
                or not isinstance(value, int)
                or not isinstance(divisor, int)
                or isinstance(divisor, bool)
                or divisor < 0
                or divisor == 1
            ):
                raise ValueError("malformed activation compression plan slot")
            bits.append(value)
            divisors.append(divisor)
            signatures.append((tuple(int(dim) for dim in shape), dtype))
        validation_error = data.get("validation_error")
        return cls(
            bits=bits,
            signatures=signatures,
            outlier_divisors=divisors,
            error_budget=float(data.get("error_budget", 0.01)),
            calibration_error=float(data.get("calibration_error", 0.0)),
            validation_error=None if validation_error is None else float(validation_error),
            step=int(data.get("step", 0)),
            rounds=int(data.get("rounds", 1)),
        )


class ActivationCompressor:
    """Owns the plan, the saved-tensor hooks and the per-step accounting."""

    def __init__(
        self,
        *,
        error_budget: float = 0.01,
        candidate_bits: tuple[int, ...] = SUPPORTED_BITS,
        candidate_outlier_divisors: tuple[int, ...] = (OUTLIER_DIVISOR,),
        group_size: int = GROUP_SIZE,
        min_numel: int = MIN_NUMEL,
        check_interval: int = 50,
        seed: int = 0,
    ):
        if not 0.0 < float(error_budget) <= 1.0:
            raise ValueError("activation compression error_budget must be in (0, 1]")
        bits = tuple(sorted(set(int(value) for value in candidate_bits), reverse=True))
        if not bits:
            raise ValueError("at least one candidate bit width is required")
        for value in bits:
            if value not in SUPPORTED_BITS:
                raise ValueError(f"unsupported candidate bit width: {value}")
        raw_divisors = tuple(candidate_outlier_divisors)
        for value in raw_divisors:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value == 1:
                raise ValueError(f"unsupported candidate outlier divisor: {value}")
        divisors = tuple(sorted(set(raw_divisors), reverse=True))
        if not divisors:
            raise ValueError("at least one candidate outlier divisor is required")
        if group_size < 8 or group_size % 8:
            raise ValueError("group_size must be a positive multiple of 8")
        if min_numel < group_size:
            raise ValueError("min_numel must be at least one group")
        if check_interval < 0:
            raise ValueError("check_interval must be non-negative")
        self.error_budget = float(error_budget)
        self.candidate_bits = bits
        self.candidate_outlier_divisors = divisors
        self.group_size = int(group_size)
        self.min_numel = int(min_numel)
        self.check_interval = int(check_interval)
        self.seed = int(seed)
        self.plan: CompressionPlan | None = None
        self.skipped_calibrations = 0
        self.last_stats: dict[str, float] = {}
        self.active_state: _CaptureState | None = None

    @property
    def candidate_options(self) -> tuple[tuple[int, int], ...]:
        """The calibrated options: every ``(bit width, outlier divisor)`` pair."""

        return tuple((bits, divisor) for bits in self.candidate_bits for divisor in self.candidate_outlier_divisors)

    @contextmanager
    def capture(
        self,
        *,
        model: nn.Module | None = None,
        override: Callable[[int], int | tuple[int, int]] | None = None,
    ) -> Iterator[_CaptureState]:
        """Install the saved-tensor hooks for one training forward.

        ``override`` maps a slot index to either a bit width (legacy 1/64
        outlier divisor) or a ``(bits, outlier_divisor)`` pair for calibration
        trials; without it the current :attr:`plan` decides (uncalibrated
        slots stay uncompressed).
        """

        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("an activation compression capture is already active")
        state = _CaptureState(self, model, override)
        _ACTIVE = self
        self.active_state = state
        try:
            with torch.autograd.graph.saved_tensors_hooks(state.pack, state.unpack):
                yield state
        finally:
            _ACTIVE = None
            self.active_state = None
            self.last_stats = state.metrics()
            state.release()

    # -- plan persistence --------------------------------------------------
    def save_plan(self, path: str | Path) -> Path:
        """Write the current plan next to a checkpoint and return its path."""

        if self.plan is None:
            raise RuntimeError("there is no activation compression plan to save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.plan.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def load_plan(self, path: str | Path) -> bool:
        """Load a plan file into this compressor; returns False when it is absent."""

        path = Path(path)
        if not path.is_file():
            return False
        plan = CompressionPlan.from_dict(json.loads(path.read_text()))
        if abs(plan.error_budget - self.error_budget) > 1e-12:
            # The run's budget differs from the saved plan's; only reuse it
            # when it is at least as strict as what was asked for.
            if plan.error_budget > self.error_budget:
                return False
        self.plan = plan
        return True


# -- calibration -----------------------------------------------------------


@dataclass(slots=True)
class SlotSensitivity:
    """Measured gradient sensitivity of one slot at each quantization option.

    ``errors`` and ``stored`` are keyed by ``(bits, outlier_divisor)`` options;
    an ``outlier_divisor`` of 0 means outlier extraction is disabled.
    """

    index: int
    shape: tuple[int, ...]
    dtype: str
    raw_bytes: int
    errors: dict[tuple[int, int], float] = field(default_factory=dict)
    stored: dict[tuple[int, int], int] = field(default_factory=dict)


@dataclass(slots=True)
class CalibrationOutcome:
    plan: CompressionPlan
    sensitivities: list[SlotSensitivity]
    calibration_error: float
    validation_error: float | None
    rounds: int
    skipped: bool = False


def _grad_norm(grads: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for grad in grads.values():
        grad_f = grad.float()
        total += float(grad_f.pow(2).sum())
    return math.sqrt(total)


def relative_grad_error(grads: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> float:
    """||grads - reference||_2 / ||reference||_2 over every parameter gradient."""

    numerator = 0.0
    denominator = 0.0
    for name, ref in reference.items():
        ref_f = ref.float()
        denominator += float(ref_f.pow(2).sum())
        got = grads.get(name)
        diff = -ref_f if got is None else got.float() - ref_f
        numerator += float(diff.pow(2).sum())
    if denominator == 0.0:
        return 0.0
    return math.sqrt(numerator / denominator)


def _select_options(sensitivities: list[SlotSensitivity], budget: float) -> list[tuple[int, int]]:
    """Greedy monotonic byte-saving downgrade over ``(bits, outlier_divisor)``.

    Every slot starts uncompressed and each step moves one slot to a feasible
    ``(bits, outlier_divisor)`` option that **strictly reduces stored bytes**
    (``cur_stored - stored > 0``) and has the largest saved-bytes / added-squared-
    error ratio, until no such move fits the remaining squared error budget.
    Because moves must save bytes at every step, this is not a general 2-D
    multiple-choice knapsack: it will not make a non-monotonic multi-step
    exchange such as first moving ``(8, 64) -> (8, 32)`` (spending extra bytes
    on outlier channels) to later downgrade another slot from 16 to 8 bits.
    ``outlier_divisor=0`` (no exact outliers) or a smaller divisor can still be
    chosen directly from the uncompressed state when it saves bytes.
    """

    chosen = {item.index: (UNCOMPRESSED, 0) for item in sensitivities}
    current_stored = {item.index: item.raw_bytes for item in sensitivities}
    current_error = {item.index: 0.0 for item in sensitivities}
    spent = 0.0
    limit = budget * budget
    while True:
        best_key: tuple[float, int, float, int] | None = None
        best: tuple[int, tuple[int, int], float, float, int] | None = None
        for item in sensitivities:
            cur_stored = current_stored[item.index]
            cur_error = current_error[item.index]
            cur_error_sq = cur_error * cur_error
            for option, error in item.errors.items():
                if isinstance(option, int):
                    normalized = (option, OUTLIER_DIVISOR)
                    stored = item.stored.get(option, item.raw_bytes)
                else:
                    normalized = (int(option[0]), int(option[1]))
                    stored = item.stored.get(option, item.raw_bytes)
                saved = cur_stored - stored
                if saved <= 0:
                    continue
                error_sq = error * error
                delta_error = max(error_sq - cur_error_sq, 0.0)
                new_spent = max(spent + error_sq - cur_error_sq, 0.0)
                if new_spent > limit + 1e-18:
                    continue
                ratio = math.inf if delta_error <= 1e-18 else saved / delta_error
                key = (ratio, saved, -error, -item.index)
                if best_key is None or key > best_key:
                    best_key = key
                    best = (item.index, normalized, new_spent, error, stored)
        if best is None:
            break
        index, option, spent, error, stored = best
        chosen[index] = option
        current_error[index] = error
        current_stored[index] = stored
    return [chosen[item.index] for item in sorted(sensitivities, key=lambda value: value.index)]


def _select_bits(sensitivities: list[SlotSensitivity], budget: float) -> list[int]:
    """Backward-compatible bit-width-only view of :func:`_select_options`."""

    return [bits for bits, _ in _select_options(sensitivities, budget)]


def calibrate_plan(
    compressor: ActivationCompressor,
    run_trial: Callable[[Callable[[int], int | tuple[int, int]] | None], tuple[dict[str, torch.Tensor], _CaptureState]],
    *,
    step: int = 0,
    run_holdout: Callable[
        [Callable[[int], int | tuple[int, int]] | None], tuple[dict[str, torch.Tensor], _CaptureState]
    ]
    | None = None,
    logger: Callable[[str], None] | None = None,
) -> CalibrationOutcome:
    """Measure per-slot gradient sensitivity and select a plan inside the budget.

    ``run_trial(override)`` must run one calibration-batch forward/backward
    under ``compressor.capture(override=override)`` and return the parameter
    gradients plus the capture state; ``run_holdout`` does the same for an
    independent batch. Both are invoked several times; the caller owns
    restoring RNG state so every trial sees the same inputs and randomness.
    """

    def note(message: str) -> None:
        if logger is not None:
            logger(message)

    def uncompressed(_: int) -> int:
        return UNCOMPRESSED

    base_grads, base_state = run_trial(uncompressed)
    slots = list(base_state.slots)
    sensitivities = [
        SlotSensitivity(index=slot.index, shape=slot.shape, dtype=slot.dtype, raw_bytes=slot.raw_bytes)
        for slot in slots
    ]
    if slots and _grad_norm(base_grads) == 0.0:
        # A zero-advantage calibration batch (or any other zero-gradient step)
        # carries no sensitivity signal: every compression error would be
        # 0/0 = 0 and the greedy selector would pick the lowest bit width for
        # every slot.  Leave the plan uncompressed and let the caller decide
        # whether to retry on a later step with non-zero gradients.
        signatures = [(slot.shape, slot.dtype) for slot in slots]
        plan = CompressionPlan(
            bits=[UNCOMPRESSED] * len(slots),
            signatures=signatures,
            error_budget=float(compressor.error_budget),
            calibration_error=0.0,
            validation_error=None,
            step=step,
            rounds=0,
        )
        compressor.plan = plan
        note(f"actc calibration skipped step={step}: reference gradients are zero")
        return CalibrationOutcome(
            plan=plan,
            sensitivities=sensitivities,
            calibration_error=0.0,
            validation_error=None,
            rounds=0,
            skipped=True,
        )
    for slot in slots:
        for bits, divisor in compressor.candidate_options:
            grads, state = run_trial(
                lambda index, slot_index=slot.index, b=bits, d=divisor: (
                    (b, d) if index == slot_index else (UNCOMPRESSED, 0)
                )
            )
            if len(state.slots) != len(slots):
                raise RuntimeError("activation compression calibration saw an unstable slot layout")
            option = (bits, divisor)
            sensitivities[slot.index].errors[option] = relative_grad_error(grads, base_grads)
            sensitivities[slot.index].stored[option] = state.slots[slot.index].stored_bytes
        measured = " ".join(
            f"{bits}bit/{divisor}={sensitivities[slot.index].errors[(bits, divisor)]:.4%}"
            for bits, divisor in compressor.candidate_options
        )
        note(f"actc sensitivity slot={slot.index} shape={tuple(slot.shape)} dtype={slot.dtype} {measured}")

    holdout_reference: dict[str, torch.Tensor] | None = None
    if run_holdout is not None:
        holdout_reference, holdout_state = run_holdout(uncompressed)
        if len(holdout_state.slots) != len(slots) or any(
            not _slot_signature_matches(tuple(slot.shape), slot.dtype, tuple(record.shape), record.dtype)
            for record, slot in zip(holdout_state.slots, slots, strict=True)
        ):
            note("actc held-out batch has a different slot layout; validation skipped")
            holdout_reference = None
            run_holdout = None

    signatures = [(slot.shape, slot.dtype) for slot in slots]
    target = float(compressor.error_budget)
    budget = target
    choices = [(UNCOMPRESSED, 0)] * len(slots)
    bits = [UNCOMPRESSED] * len(slots)
    divisors = [0] * len(slots)
    calibration_error = 0.0
    validation_error: float | None = None
    rounds = 0
    for rounds in range(1, PLAN_ROUNDS + 1):
        choices = _select_options(sensitivities, budget)
        bits = [choice[0] for choice in choices]
        divisors = [choice[1] for choice in choices]
        grads, _ = run_trial(lambda index, chosen=choices: chosen[index])
        calibration_error = relative_grad_error(grads, base_grads)
        validation_error = None
        if run_holdout is not None and holdout_reference is not None:
            holdout_grads, _ = run_holdout(lambda index, chosen=choices: chosen[index])
            validation_error = relative_grad_error(holdout_grads, holdout_reference)
        worst = max(calibration_error, validation_error if validation_error is not None else 0.0)
        note(
            f"actc calibration round={rounds} budget={target:.4%} "
            f"calibration_error={calibration_error:.4%} "
            f"validation_error={'n/a' if validation_error is None else f'{validation_error:.4%}'} "
            f"bits={bits} outlier_divisors={divisors}"
        )
        if worst <= target:
            break
        if all(value == UNCOMPRESSED for value in bits) or worst <= 0.0:
            break
        # Closed-loop tightening: the quadrature model under-predicted the
        # measured joint error, so scale the selection target accordingly.
        budget = budget * min(target / worst, 1.0) * 0.95
    else:
        # Ran out of rounds without meeting the budget: fall back to exact.
        if max(calibration_error, validation_error if validation_error is not None else 0.0) > target:
            choices = [(UNCOMPRESSED, 0)] * len(slots)
            bits = [UNCOMPRESSED] * len(slots)
            divisors = [0] * len(slots)
            calibration_error = 0.0
            validation_error = None if validation_error is None else 0.0
            note("actc calibration exhausted its rounds; falling back to uncompressed")

    plan = CompressionPlan(
        bits=list(bits),
        signatures=signatures,
        error_budget=target,
        calibration_error=calibration_error,
        validation_error=validation_error,
        step=step,
        rounds=rounds,
        outlier_divisors=list(divisors),
    )
    compressor.plan = plan
    return CalibrationOutcome(
        plan=plan,
        sensitivities=sensitivities,
        calibration_error=calibration_error,
        validation_error=validation_error,
        rounds=rounds,
    )


def measure_plan_error(
    compressor: ActivationCompressor,
    run_trial: Callable[[Callable[[int], int | tuple[int, int]] | None], tuple[dict[str, torch.Tensor], _CaptureState]],
    *,
    run_holdout: Callable[
        [Callable[[int], int | tuple[int, int]] | None], tuple[dict[str, torch.Tensor], _CaptureState]
    ]
    | None = None,
) -> tuple[float, float | None]:
    """Measure the current plan's gradient error against the uncompressed path."""

    def uncompressed(_: int) -> int:
        return UNCOMPRESSED

    base_grads, _ = run_trial(uncompressed)
    plan_grads, _ = run_trial(None)
    calibration_error = relative_grad_error(plan_grads, base_grads)
    validation_error: float | None = None
    if run_holdout is not None:
        holdout_reference, _ = run_holdout(uncompressed)
        holdout_grads, _ = run_holdout(None)
        validation_error = relative_grad_error(holdout_grads, holdout_reference)
    return calibration_error, validation_error


__all__ = [
    "ActivationCompressor",
    "CalibrationOutcome",
    "CompressionPlan",
    "GROUP_SIZE",
    "MIN_NUMEL",
    "OUTLIER_DIVISOR",
    "PLAN_FILENAME",
    "PackedActivation",
    "SlotRecord",
    "SlotSensitivity",
    "SUPPORTED_BITS",
    "UNCOMPRESSED",
    "calibrate_plan",
    "capturing",
    "dequantize",
    "measure_plan_error",
    "offload_region",
    "offloading",
    "quantize",
    "quantize_dequantize",
    "relative_grad_error",
    "saved_uncompressed",
]

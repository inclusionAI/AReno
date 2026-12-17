"""Direct GPU policy synchronization between train and rollout partitions."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby

import torch
import torch.distributed as dist

from areno.adapters.lora import AdapterRegistry, LoraSlot, RoutedExpertLoraSlot
from areno.engine.checkpoints.io import PolicyTensorLayout, PolicyTensorPiece, PolicyTensorStore
from areno.engine.parallel.context import get_tp_context
from areno.engine.protocol import PolicySyncPayload
from areno.models.registry import build_policy_weight_plan


@dataclass(slots=True, frozen=True)
class PolicyTensorMeta:
    """Canonical metadata shared by every train and rollout rank."""

    key: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


def build_policy_plan(worker) -> tuple[dict[str, object], tuple[PolicyTensorMeta, ...]]:
    """Build and cache live policy tasks plus transport metadata."""

    plan = (
        build_adapter_policy_plan(worker.adapter_registry)
        if worker.adapter_registry is not None
        else build_policy_weight_plan(worker.model, worker.config.model)
    )
    metadata = []
    for key, task in plan.items():
        layout = task.policy_layout()
        metadata.append(
            PolicyTensorMeta(
                key=key,
                shape=layout.shape,
                dtype=str(layout.dtype).removeprefix("torch."),
                nbytes=layout.nbytes,
            )
        )
    worker._policy_sync_plan = plan
    worker._policy_sync_metadata = tuple(metadata)
    return plan, tuple(metadata)


def build_adapter_policy_plan(registry: AdapterRegistry) -> PolicyTensorStore:
    """Describe canonical A/B tensors without materializing frozen base weights."""

    ctx = get_tp_context()
    plan = PolicyTensorStore()
    for logical_name, slot in registry.slots.items():
        key_a = f"{logical_name}.lora_A.weight"
        key_b = f"{logical_name}.lora_B.weight"
        if isinstance(slot, RoutedExpertLoraSlot):
            global_experts = slot.local_num_experts * ctx.world_size
            plan.add_layout(
                key_a,
                _sharded_layout(
                    slot.lora_A,
                    (global_experts, slot.rank, slot.in_features),
                    dim=0,
                    start=slot.local_expert_start,
                ),
            )
            plan.add_layout(
                key_b,
                _sharded_layout(
                    slot.lora_B,
                    (global_experts, slot.out_features, slot.rank),
                    dim=0,
                    start=slot.local_expert_start,
                ),
            )
        elif slot.row_parallel:
            plan.add_layout(
                key_a,
                _sharded_layout(
                    slot.lora_A,
                    (slot.rank, slot.global_in_features),
                    dim=1,
                    start=ctx.rank * slot.local_in_features,
                ),
            )
            plan.add_layout(key_b, _replicated_layout(slot.lora_B))
        else:
            plan.add_layout(key_a, _replicated_layout(slot.lora_A))
            shape = (slot.global_out_features, slot.rank)
            pieces = []
            local_start = 0
            for start, end in slot.output_ranges:
                local_end = local_start + end - start
                pieces.append(
                    PolicyTensorPiece(
                        slot.lora_B.detach()[local_start:local_end],
                        shape,
                        0,
                        start,
                        end,
                        publish=_column_range_publisher(slot, ctx.rank, ctx.world_size),
                    )
                )
                local_start = local_end
            plan.add_layout(
                key_b,
                PolicyTensorLayout(shape=shape, dtype=slot.lora_B.dtype, pieces=tuple(pieces)),
            )
    return plan


def _sharded_layout(
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    *,
    dim: int,
    start: int,
    publish: bool = True,
) -> PolicyTensorLayout:
    local_size = tensor.shape[dim]
    return PolicyTensorLayout(
        shape=shape,
        dtype=tensor.dtype,
        pieces=(PolicyTensorPiece(tensor.detach(), shape, dim, start, start + local_size, publish=publish),),
    )


def _column_range_publisher(slot: LoraSlot, tp_rank: int, tp_size: int) -> bool:
    if not slot.output_replicated:
        return True
    unique_shards = slot.global_out_features // slot.local_out_features
    ranks_per_shard = tp_size // unique_shards
    owner_rank = (slot.output_start // slot.local_out_features) * ranks_per_shard
    return tp_rank == owner_rank


def _replicated_layout(tensor: torch.Tensor) -> PolicyTensorLayout:
    shape = tuple(tensor.shape)
    return PolicyTensorLayout(
        shape=shape,
        dtype=tensor.dtype,
        pieces=(PolicyTensorPiece(tensor.detach(), shape, 0, 0, shape[0]),),
        replicated=True,
    )


def policy_plan_metadata(worker) -> tuple[PolicyTensorMeta, ...]:
    """Return canonical metadata without transferring weights."""

    _, metadata = build_policy_plan(worker)
    return metadata


def assign_policy_owners(metadata: tuple[PolicyTensorMeta, ...], train_dp_size: int) -> tuple[int, ...]:
    """Greedily balance canonical bytes over train DP publishers."""

    if train_dp_size < 1:
        raise ValueError("train_dp_size must be positive")
    loads = [0] * train_dp_size
    owners = [0] * len(metadata)
    for index in sorted(range(len(metadata)), key=lambda item: (-metadata[item].nbytes, metadata[item].key)):
        owner = min(range(train_dp_size), key=lambda candidate: (loads[candidate], candidate))
        owners[index] = owner
        loads[owner] += metadata[index].nbytes
    return tuple(owners)


def _packed_policy_buckets(
    layouts: Iterable[PolicyTensorLayout], capacity: int
) -> Iterator[tuple[list[tuple[PolicyTensorLayout, int, int, int]], int]]:
    """Yield (tensor layout, tensor offset, bucket start, bucket stop) spans."""
    spans = []
    used = 0
    for layout in layouts:
        offset = 0
        remaining = layout.numel
        while remaining:
            count = min(remaining, capacity - used)
            spans.append((layout, offset, used, used + count))
            used += count
            offset += count
            remaining -= count
            if used == capacity:
                yield spans, used
                spans, used = [], 0
    if spans:
        yield spans, used


@torch.no_grad()
def transfer_policy_weights(worker, payload: PolicySyncPayload) -> dict[str, object]:
    """Publish or receive packed canonical chunks through NCCL groups."""

    ctx = get_tp_context()
    if not ctx.policy_publisher_groups:
        raise RuntimeError("policy synchronization requires partitioned publisher groups")
    plan = getattr(worker, "_policy_sync_plan", None)
    metadata = getattr(worker, "_policy_sync_metadata", None)
    if plan is None or metadata is None:
        plan, metadata = build_policy_plan(worker)
    train_dp_size = len(ctx.policy_publisher_groups)
    owners = assign_policy_owners(metadata, train_dp_size)
    bucket_bytes = int(payload.bucket_bytes)
    if bucket_bytes < 1:
        raise ValueError("policy sync bucket_bytes must be positive")
    started = time.perf_counter()
    published_by_dp = [0] * train_dp_size
    buffer = None

    # Keep the validated plan order. Adjacent tensors can share a collective
    # only when they use the same publisher and reduction dtype.
    plan_order = zip(metadata, owners, strict=True)
    for (owner, dtype_name), entries in groupby(plan_order, key=lambda entry: (entry[1], entry[0].dtype)):
        if ctx.role == "train" and ctx.dp_rank != owner:
            continue
        dtype = getattr(torch, dtype_name)
        element_size = torch.empty((), dtype=dtype).element_size()
        capacity = max(bucket_bytes // element_size, 1)
        publisher_group = ctx.policy_publisher_groups[owner]
        source_rank = ctx.policy_source_ranks[owner]
        bridge_rank = ctx.policy_bridge_ranks[owner]
        bridge_dp_rank = ctx.policy_bridge_dp_ranks[owner]
        layouts = (plan[meta.key].policy_layout() for meta, _ in entries)
        for spans, used in _packed_policy_buckets(layouts, capacity):
            if buffer is None or buffer.dtype != dtype:
                buffer = torch.empty(capacity, dtype=dtype, device=ctx.device)
            chunk = buffer[:used]
            if ctx.role == "train":
                for layout, offset, start, stop in spans:
                    layout.read_chunk(offset, chunk[start:stop], include_replicated=ctx.global_rank == source_rank)
                if ctx.world_size > 1:
                    dist.reduce(chunk, dst=source_rank, group=ctx.group)
            if ctx.global_rank in (source_rank, bridge_rank):
                if publisher_group is None:
                    raise RuntimeError(f"rank {ctx.global_rank} is missing policy relay group {owner}")
                dist.broadcast(chunk, src=source_rank, group=publisher_group)
            if ctx.role == "rollout":
                # The bridge first fans the canonical chunk across its rollout
                # TP row. Each TP column then broadcasts down its rollout DP
                # group, so every rollout rank receives the chunk without ever
                # putting duplicate physical GPUs in one NCCL communicator.
                if ctx.dp_rank == bridge_dp_rank and ctx.world_size > 1:
                    dist.broadcast(chunk, src=bridge_rank, group=ctx.group)
                if ctx.dp_size > 1:
                    dp_source = ctx.partition_global_rank(bridge_dp_rank * ctx.world_size + ctx.rank)
                    dist.broadcast(chunk, src=dp_source, group=ctx.dp_group)
                for layout, offset, start, stop in spans:
                    layout.write_chunk(offset, chunk[start:stop])
            published_by_dp[owner] += used * element_size

    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)
    return {
        "version": payload.version,
        "bytes": sum(meta.nbytes for meta in metadata),
        "tensors": len(metadata),
        "elapsed_s": time.perf_counter() - started,
        "published_bytes_by_train_dp": tuple(published_by_dp),
    }

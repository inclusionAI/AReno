"""Per-batch mutable state used by the rollout scheduler.

`InferenceBatchState` is the bookkeeping object that walks a list of prompts
through the paged-KV decode loop. It admits prompts under both a sequence
budget (`max_running_seqs`) and a paged-block budget (`num_cache_blocks`),
packs admitted prompts into varlen prefill payloads, and converts the
finished Python rows back into the padded tensors that `RolloutOutput`
exposes to the user.
"""

from __future__ import annotations

import hashlib

import torch

from areno.engine.data import RolloutOutput
from areno.engine.runtime.common import ceil_div, pad_rollout_rows
from areno.engine.runtime.metadata import InferMeta


def _prompt_feature_key(value: object) -> tuple:
    """Identify processor contents, including positions and media order."""

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest = hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).digest()
        return (str(tensor.dtype), tuple(tensor.shape), digest)
    if isinstance(value, dict):
        return ("dict", tuple((key, _prompt_feature_key(part)) for key, part in sorted(value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_prompt_feature_key(part) for part in value))
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value).__name__, value)
    raise TypeError(f"unsupported prompt feature type {type(value).__name__}")


def _prompt_groups(
    prompts: list[list[int]],
    *,
    share_prompt_kv: bool,
    max_running_seqs: int,
    prompt_features: list[dict | None] | None = None,
) -> list[list[int]]:
    """Return ordered prompt groups, leaving groups too large to admit independent."""

    if not share_prompt_kv:
        return [[seq_id] for seq_id in range(len(prompts))]
    rows_by_prompt: dict[tuple, list[int]] = {}
    for seq_id, prompt in enumerate(prompts):
        features = prompt_features[seq_id] if prompt_features is not None else None
        key = (tuple(prompt), _prompt_feature_key(features))
        rows_by_prompt.setdefault(key, []).append(seq_id)
    groups = sorted(rows_by_prompt.values(), key=lambda rows: rows[0])
    result = []
    for group in groups:
        if len(group) <= max_running_seqs:
            result.append(group)
        else:
            result.extend([[seq_id] for seq_id in group])
    return result


def estimate_shared_kv_blocks(
    prompts: list[list[int]],
    *,
    max_new_tokens: int,
    max_running_seqs: int,
    kv_block_size: int,
    prompt_features: list[dict | None] | None = None,
) -> int:
    """Bound pages when completed siblings leave a partially active prompt group."""

    groups = _prompt_groups(
        prompts, share_prompt_kv=True, max_running_seqs=max_running_seqs, prompt_features=prompt_features
    )
    pages_by_capacity = [0] * (max_running_seqs + 1)
    for group in groups:
        prompt_len = len(prompts[group[0]])
        shared_prompt_pages = prompt_len // kv_block_size
        pages_per_sequence = ceil_div(prompt_len + max_new_tokens, kv_block_size) - shared_prompt_pages
        previous_pages = pages_by_capacity.copy()
        for active_rows in range(1, len(group) + 1):
            group_pages = shared_prompt_pages + active_rows * pages_per_sequence
            for capacity in range(active_rows, max_running_seqs + 1):
                pages_by_capacity[capacity] = max(
                    pages_by_capacity[capacity],
                    previous_pages[capacity - active_rows] + group_pages,
                )
    return max(pages_by_capacity)


class InferenceBatchState:
    """Mutable scheduler state for one rollout batch.

    It tracks prompt admission, paged KV block ownership, generated tokens, and
    finished sequences. Prefill admits new prompts into free blocks; decode only
    advances currently active sequence ids.
    """

    def __init__(
        self,
        prompts: list[list[int]],
        max_new_tokens: int,
        *,
        max_running_seqs: int | None = None,
        max_cache_len: int | None = None,
        max_prefill_tokens: int = 8192,
        kv_block_size: int = 256,
        num_cache_blocks: int | None = None,
        prompt_features: list[dict | None] | None = None,
        share_prompt_kv: bool = False,
        collect_metrics: bool = False,
    ):
        """Create rollout state and reserve bookkeeping for paged KV blocks."""

        self.prompts = prompts
        self.prompt_features = _normalize_prompt_features(prompt_features, len(prompts))
        self.share_prompt_kv = share_prompt_kv
        self.generated = [[] for _ in prompts]
        self.logprobs = [[] for _ in prompts]
        self._routing_buffer: torch.Tensor | None = None
        self._routing_capacity = 0
        self.max_new_tokens = max_new_tokens
        self.finished = [False for _ in prompts]
        self.finish_reason = ["" for _ in prompts]
        self.metrics: dict[str, float] = {}
        self.collect_metrics = collect_metrics
        self.max_running_seqs = max_running_seqs or len(prompts)
        self._max_cache_len = max_cache_len or max(len(prompt) + max_new_tokens for prompt in prompts)
        self.max_prefill_tokens = max_prefill_tokens
        self.kv_block_size = kv_block_size
        self.max_blocks_per_seq = ceil_div(self.max_cache_len, kv_block_size)
        self.num_cache_blocks = num_cache_blocks or self.max_running_seqs * self.max_blocks_per_seq
        self._prefill_groups = _prompt_groups(
            prompts,
            share_prompt_kv=self.share_prompt_kv,
            max_running_seqs=self.max_running_seqs,
            prompt_features=self.prompt_features,
        )
        self._pending_group_index = 0
        self._free_blocks = list(range(self.num_cache_blocks))
        self._block_refcounts = [0] * self.num_cache_blocks
        self._block_kinds = [""] * self.num_cache_blocks
        self._live_blocks_by_kind = {"prompt_full": 0, "prompt_tail": 0, "response": 0}
        self._seq_to_blocks: dict[int, list[int]] = {}
        self._free_recurrent_slots = list(range(self.max_running_seqs))
        self._seq_to_recurrent_slot: dict[int, int] = {}
        self._prefill_cursor_by_seq: dict[int, int] = {}
        self._last_active_ids: list[int] = []
        self.metrics["prefill_scheduled_tokens"] = 0.0
        self.metrics["prefill_attention_tokens"] = 0.0
        self.metrics["prefill_time_s"] = 0.0
        self.metrics["decode_time_s"] = 0.0
        self.metrics["shared_prompt_groups"] = 0.0
        self.metrics["shared_prompt_tokens_avoided"] = 0.0
        self.metrics["kv_cache_pages"] = float(self.num_cache_blocks)
        for kind in self._live_blocks_by_kind:
            self.metrics[f"kv_{kind}_peak_pages"] = 0.0
        self._stage_timing_events: dict[str, list[tuple[object, object]]] = {"prefill": [], "decode": []}

    def append_prompts(self, prompts: list[list[int]], prompt_features: list[dict | None] | None = None) -> list[int]:
        """Append newly arrived prompts and return their row ids."""

        if not prompts:
            return []
        start = len(self.prompts)
        self.prompts.extend(prompts)
        self.prompt_features.extend(_normalize_prompt_features(prompt_features, len(prompts)))
        self.generated.extend([] for _ in prompts)
        self.logprobs.extend([] for _ in prompts)
        self.finished.extend(False for _ in prompts)
        self.finish_reason.extend("" for _ in prompts)
        self._prefill_groups.extend([[seq_id] for seq_id in range(start, start + len(prompts))])
        return list(range(start, start + len(prompts)))

    @property
    def max_cache_len(self) -> int:
        """Maximum prompt-plus-response tokens allowed per sequence."""

        return self._max_cache_len

    @property
    def batch_size(self) -> int:
        """Maximum number of concurrently active sequences."""

        return self.max_running_seqs

    @property
    def has_pending_prompts(self) -> bool:
        """Whether there are prompts that have not fully entered decode."""

        return self._pending_group_index < len(self._prefill_groups)

    def _allocate_block(self, kind: str) -> int:
        if not self._free_blocks:
            raise RuntimeError("paged KV cache exhausted")
        block_id = self._free_blocks.pop(0)
        self._block_refcounts[block_id] = 1
        self._block_kinds[block_id] = kind
        self._live_blocks_by_kind[kind] += 1
        metric = f"kv_{kind}_peak_pages"
        self.metrics[metric] = max(self.metrics[metric], float(self._live_blocks_by_kind[kind]))
        return block_id

    def _retain_block(self, block_id: int) -> None:
        if self._block_refcounts[block_id] < 1:
            raise RuntimeError(f"cannot retain unowned KV block {block_id}")
        self._block_refcounts[block_id] += 1

    def _release_block(self, block_id: int) -> None:
        refcount = self._block_refcounts[block_id]
        if refcount < 1:
            raise RuntimeError(f"cannot release unowned KV block {block_id}")
        refcount -= 1
        self._block_refcounts[block_id] = refcount
        if refcount == 0:
            kind = self._block_kinds[block_id]
            self._live_blocks_by_kind[kind] -= 1
            self._block_kinds[block_id] = ""
            self._free_blocks.append(block_id)

    def release_sequence(self, seq_id: int) -> int:
        """Release one row's KV references and recurrent slot, returning the slot id."""

        for block_id in self._seq_to_blocks.pop(seq_id, []):
            self._release_block(block_id)
        recurrent_slot = self._seq_to_recurrent_slot.pop(seq_id)
        self._free_recurrent_slots.append(recurrent_slot)
        return recurrent_slot

    def build_prefill_payload(self) -> dict | None:
        """Admit as many pending prompts as the block and token budgets allow.

        The returned tensors are already packed for a varlen prefill call and
        include enough block metadata for the model to write each prompt token
        into its paged KV cache slot.
        """
        if not self._free_blocks or not self.has_pending_prompts:
            return None
        # Packed prefill layout: `input_ids` and `position_ids` are flat 1-D
        # tensors of total tokens; `cu_seqlens` is the prefix sum boundary
        # of every admitted prompt (length B+1), and `sample_indices` points
        # at the last token of each prompt so the model only computes logits
        # for the next-token positions.
        input_ids: list[int] = []
        position_ids: list[int] = []
        mrope_position_parts: list[torch.Tensor] = []
        has_mrope_positions = False
        feature_mask: list[bool] = []
        image_features: list[dict] = []
        image_sequence_modes: list[bool] = []
        cu_seqlens = [0]
        sample_indices: list[int] = []
        block_table: list[list[int]] = []
        cache_block_ids: list[int] = []
        cache_block_offsets: list[int] = []
        recurrent_slots: list[int] = []
        active_ids: list[int] = []
        prefill_seq_ids: list[int] = []
        duplicate_token_count = 0

        while self.has_pending_prompts:
            group = self._prefill_groups[self._pending_group_index]
            shared_group = self.share_prompt_kv and len(group) > 1
            seq_id = group[0]
            prompt = self.prompts[seq_id]
            if len(prompt) + self.max_new_tokens > self.max_cache_len:
                raise ValueError("request exceeds configured max_cache_len")
            if shared_group and len(self._seq_to_blocks) + len(group) > self.max_running_seqs:
                break
            if (
                not shared_group
                and seq_id not in self._seq_to_blocks
                and len(self._seq_to_blocks) >= self.max_running_seqs
            ):
                break
            cursor = self._prefill_cursor_by_seq.get(seq_id, 0)
            remaining_budget = self.max_prefill_tokens - len(input_ids) - duplicate_token_count
            if remaining_budget <= 0:
                break
            if shared_group and len(prompt) * len(group) > remaining_budget:
                if input_ids:
                    break
                raise RuntimeError("shared prompt exceeds the configured prefill token budget")
            chunk_len = len(prompt) if shared_group else min(len(prompt) - cursor, remaining_budget)
            if chunk_len <= 0:
                break
            blocks = self._seq_to_blocks.get(seq_id)
            if blocks is None:
                if shared_group:
                    prompt_blocks = ceil_div(len(prompt), self.kv_block_size)
                    if prompt_blocks > len(self._free_blocks):
                        if input_ids:
                            break
                        raise RuntimeError("paged KV cache exhausted while admitting a shared prompt")
                    if len(self._free_recurrent_slots) < len(group):
                        raise RuntimeError("recurrent state slots exhausted during shared prefill")
                    shared_blocks = [
                        self._allocate_block(
                            "prompt_full" if index < len(prompt) // self.kv_block_size else "prompt_tail"
                        )
                        for index in range(prompt_blocks)
                    ]
                    for member in group:
                        self._seq_to_blocks[member] = shared_blocks.copy()
                        self._seq_to_recurrent_slot[member] = self._free_recurrent_slots.pop(0)
                        if member != seq_id:
                            for block_id in shared_blocks:
                                self._retain_block(block_id)
                    blocks = self._seq_to_blocks[seq_id]
                else:
                    blocks = []
                    self._seq_to_blocks[seq_id] = blocks
                    if not self._free_recurrent_slots:
                        raise RuntimeError("recurrent state slots exhausted during prefill")
                    self._seq_to_recurrent_slot[seq_id] = self._free_recurrent_slots.pop(0)
            required_blocks = ceil_div(cursor + chunk_len, self.kv_block_size)
            while len(blocks) < required_blocks:
                if not self._free_blocks:
                    if not input_ids:
                        raise RuntimeError("paged KV cache exhausted during prefill")
                    return (
                        None
                        if not input_ids
                        else self._prefill_payload(
                            input_ids,
                            position_ids,
                            mrope_position_parts if has_mrope_positions else None,
                            feature_mask,
                            image_features,
                            image_sequence_modes,
                            cu_seqlens,
                            sample_indices,
                            block_table,
                            cache_block_ids,
                            cache_block_offsets,
                            recurrent_slots,
                            active_ids,
                            prefill_seq_ids,
                        )
                    )
                kind = "prompt_full" if len(blocks) < len(prompt) // self.kv_block_size else "prompt_tail"
                blocks.append(self._allocate_block(kind))
            chunk = prompt[cursor : cursor + chunk_len]
            prefill_seq_ids.append(seq_id)
            input_ids.extend(chunk)
            local_mask, local_features = _slice_prompt_image_features(
                self.prompt_features[seq_id],
                prompt,
                cursor,
                chunk_len,
            )
            feature_mask.extend(local_mask)
            image_sequence_modes.append(_prompt_has_image(self.prompt_features[seq_id], prompt))
            if local_features is not None:
                image_features.append(local_features)
            local_mrope_positions = _slice_prompt_mrope_positions(
                self.prompt_features[seq_id],
                cursor,
                chunk_len,
            )
            if local_mrope_positions is not None:
                has_mrope_positions = True
                mrope_position_parts.append(local_mrope_positions)
            else:
                mrope_position_parts.append(
                    torch.arange(cursor, cursor + chunk_len, dtype=torch.long).view(1, -1).expand(3, -1)
                )
            position_ids.extend(range(cursor, cursor + chunk_len))
            # Per-token mapping from this prompt's token index to (block, offset)
            # inside the paged KV cache.
            for token_idx in range(cursor, cursor + chunk_len):
                cache_block_ids.append(blocks[token_idx // self.kv_block_size])
                cache_block_offsets.append(token_idx % self.kv_block_size)
            cu_seqlens.append(len(input_ids))
            # Pad the per-sequence block table to a uniform width so the model
            # can treat the entire batch as one rectangular tensor.
            block_table.append(_pad_blocks(blocks, self.max_blocks_per_seq))
            recurrent_slots.append(self._seq_to_recurrent_slot[seq_id])
            cursor += chunk_len
            if cursor >= len(prompt):
                sample_indices.extend([len(input_ids) - 1] * len(group))
                active_ids.extend(group)
                self._prefill_cursor_by_seq.pop(seq_id, None)
                self._pending_group_index += 1
                if shared_group:
                    self.metrics["shared_prompt_groups"] += 1.0
                    self.metrics["shared_prompt_tokens_avoided"] += float(len(prompt) * (len(group) - 1))
                    duplicate_token_count += len(prompt) * (len(group) - 1)
            else:
                self._prefill_cursor_by_seq[seq_id] = cursor
                break

        if not input_ids:
            return None

        return self._prefill_payload(
            input_ids,
            position_ids,
            mrope_position_parts if has_mrope_positions else None,
            feature_mask,
            image_features,
            image_sequence_modes,
            cu_seqlens,
            sample_indices,
            block_table,
            cache_block_ids,
            cache_block_offsets,
            recurrent_slots,
            active_ids,
            prefill_seq_ids,
        )

    def _prefill_payload(
        self,
        input_ids: list[int],
        position_ids: list[int],
        mrope_position_parts: list[torch.Tensor] | None,
        feature_mask: list[bool],
        image_features: list[dict],
        image_sequence_modes: list[bool],
        cu_seqlens: list[int],
        sample_indices: list[int],
        block_table: list[list[int]],
        cache_block_ids: list[int],
        cache_block_offsets: list[int],
        recurrent_slots: list[int],
        active_ids: list[int],
        prefill_seq_ids: list[int],
    ) -> dict:
        self._last_active_ids = active_ids
        self.metrics["prefill_attention_tokens"] += float(len(input_ids))
        payload = {
            "mode": "prefill",
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "position_ids": torch.tensor(position_ids, dtype=torch.long),
            "sample_indices": torch.tensor(sample_indices, dtype=torch.long),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
            "max_seqlen": max((cu_seqlens[idx + 1] - cu_seqlens[idx] for idx in range(len(cu_seqlens) - 1)), default=0),
            "block_table": torch.tensor(block_table, dtype=torch.int32),
            "cache_block_ids": torch.tensor(cache_block_ids, dtype=torch.long),
            "cache_block_offsets": torch.tensor(cache_block_offsets, dtype=torch.long),
            "recurrent_slots": torch.tensor(recurrent_slots, dtype=torch.long),
            "prefill_seq_ids": list(prefill_seq_ids),
            "sequence_lengths": torch.tensor(
                [
                    max(len(self.prompts[seq_id]), position_ids[cu_seqlens[row + 1] - 1] + 1)
                    for row, seq_id in enumerate(prefill_seq_ids)
                ],
                dtype=torch.int32,
            ),
        }
        if self.share_prompt_kv and len(active_ids) > len(prefill_seq_ids):
            payload["batch_invariant_prefill"] = True
            groups_by_blocks: dict[tuple[int, ...], list[int]] = {}
            for member in active_ids:
                block_key = tuple(self._seq_to_blocks[member])
                groups_by_blocks.setdefault(block_key, []).append(member)
            payload["prefill_seq_groups"] = [
                groups_by_blocks[tuple(self._seq_to_blocks[seq_id])] for seq_id in prefill_seq_ids
            ]
            payload["prefill_logits_indices"] = torch.tensor(
                [cu_seqlens[index + 1] - 1 for index in range(len(prefill_seq_ids))], dtype=torch.long
            )
            payload["sample_logits_indices"] = torch.tensor(
                [group_index for group_index, group in enumerate(payload["prefill_seq_groups"]) for _ in group],
                dtype=torch.long,
            )
        self.metrics["prefill_scheduled_tokens"] += float(payload["input_ids"].numel())
        if any(feature_mask) or image_features or any(image_sequence_modes) or mrope_position_parts is not None:
            payload["features"] = _prefill_multimodal_features(
                feature_mask,
                image_features,
                mrope_position_parts,
                image_sequence_modes,
            )
        return payload

    def block_table_for_sequences(self, seq_ids: list[int]) -> torch.Tensor:
        """Build one padded decode block-table row per sequence."""

        return torch.tensor(
            [_pad_blocks(self._seq_to_blocks[seq_id], self.max_blocks_per_seq) for seq_id in seq_ids],
            dtype=torch.int32,
        )

    def ensure_decode_blocks(self, seq_ids: list[int], next_positions: list[int]) -> list[tuple[int, int, int]]:
        """Allocate decode pages and copy shared partial prompt tails before writes."""

        copy_ops = []
        for seq_id, next_position in zip(seq_ids, next_positions, strict=True):
            if next_position < 0:
                continue
            blocks = self._seq_to_blocks.get(int(seq_id))
            if blocks is None:
                continue
            required_blocks = next_position // self.kv_block_size + 1
            block_index = required_blocks - 1
            if block_index < len(blocks) and self._block_refcounts[blocks[block_index]] > 1:
                source_block = blocks[block_index]
                destination_block = self._allocate_block("prompt_tail")
                blocks[block_index] = destination_block
                self._release_block(source_block)
                copy_ops.append((source_block, destination_block, next_position % self.kv_block_size))
            while len(blocks) < required_blocks:
                blocks.append(self._allocate_block("response"))
        return copy_ops

    def build_cache_reprefill_payload(
        self,
        seq_ids: list[int],
        generated: torch.Tensor,
        response_lens: torch.Tensor,
    ) -> dict:
        """Rebuild selected live KV rows from their complete token history.

        Models may request this when a cache representation becomes invalid at a
        sequence-length boundary.  The scheduler owns token/block history, so
        the rebuild stays runtime-generic and reuses each row's existing pages.
        """

        input_ids: list[int] = []
        position_ids: list[int] = []
        mrope_position_parts: list[torch.Tensor] = []
        has_mrope_positions = False
        feature_mask: list[bool] = []
        image_features: list[dict] = []
        image_sequence_modes: list[bool] = []
        cu_seqlens = [0]
        sample_indices: list[int] = []
        block_table: list[list[int]] = []
        cache_block_ids: list[int] = []
        cache_block_offsets: list[int] = []
        recurrent_slots: list[int] = []
        for seq_id in seq_ids:
            response_len = int(response_lens[seq_id].item())
            history = self.prompts[seq_id] + generated[seq_id, :response_len].detach().cpu().tolist()
            if not history:
                raise ValueError("cache re-prefill requires at least one token")
            blocks = self._seq_to_blocks[seq_id]
            if len(blocks) < ceil_div(len(history), self.kv_block_size):
                raise RuntimeError("cache re-prefill is missing paged KV blocks")
            input_ids.extend(history)
            position_ids.extend(range(len(history)))
            prompt_mask, prompt_image_features = _slice_prompt_image_features(
                self.prompt_features[seq_id], self.prompts[seq_id], 0, len(self.prompts[seq_id])
            )
            feature_mask.extend(prompt_mask)
            feature_mask.extend([False] * response_len)
            if prompt_image_features is not None:
                image_features.append(prompt_image_features)
            image_sequence_modes.append(_prompt_has_image(self.prompt_features[seq_id], self.prompts[seq_id]))
            prompt_mrope = _slice_prompt_mrope_positions(self.prompt_features[seq_id], 0, len(self.prompts[seq_id]))
            if prompt_mrope is not None:
                has_mrope_positions = True
                generated_positions = (
                    torch.arange(len(self.prompts[seq_id]), len(history), dtype=torch.long).view(1, -1).expand(3, -1)
                )
                generated_positions.add_(
                    _prompt_mrope_position_delta(self.prompt_features[seq_id], len(self.prompts[seq_id]))
                )
                mrope_position_parts.append(torch.cat((prompt_mrope, generated_positions), dim=1))
            else:
                mrope_position_parts.append(torch.arange(len(history), dtype=torch.long).view(1, -1).expand(3, -1))
            for token_idx in range(len(history)):
                cache_block_ids.append(blocks[token_idx // self.kv_block_size])
                cache_block_offsets.append(token_idx % self.kv_block_size)
            cu_seqlens.append(len(input_ids))
            sample_indices.append(len(input_ids) - 1)
            block_table.append(_pad_blocks(blocks, self.max_blocks_per_seq))
            recurrent_slots.append(self._seq_to_recurrent_slot[seq_id])
        return self._prefill_payload(
            input_ids,
            position_ids,
            mrope_position_parts if has_mrope_positions else None,
            feature_mask,
            image_features,
            image_sequence_modes,
            cu_seqlens,
            sample_indices,
            block_table,
            cache_block_ids,
            cache_block_offsets,
            recurrent_slots,
            [],
            seq_ids,
        )

    def decode_position_deltas(self, seq_ids: list[int]) -> list[int]:
        """Return per-sequence MRoPE decode position deltas."""

        return [
            _prompt_mrope_position_delta(self.prompt_features[int(seq_id)], len(self.prompts[int(seq_id)]))
            for seq_id in seq_ids
        ]

    def record_prefill_routing(self, payload: dict, routes: torch.Tensor | None) -> None:
        """Record packed-prefill routes without synchronizing them to CPU."""

        if routes is None:
            return
        routing_buffer = self._ensure_routing_buffer(routes)
        cu_seqlens = payload["cu_seqlens"].tolist()
        seq_ids = payload.get("prefill_seq_ids") or []
        if len(seq_ids) + 1 != len(cu_seqlens):
            raise RuntimeError("prefill routing sequence metadata is misaligned")
        if int(routes.shape[0]) != int(cu_seqlens[-1]):
            raise RuntimeError("prefill routing token count does not match packed prefill tokens")
        seq_groups = payload.get("prefill_seq_groups")
        if seq_groups is not None and len(seq_groups) != len(seq_ids):
            raise RuntimeError("prefill routing groups do not match packed prefill rows")
        for index, seq_id in enumerate(seq_ids):
            start, end = int(cu_seqlens[index]), int(cu_seqlens[index + 1])
            token_start = int(payload["position_ids"][start].item())
            route_rows = seq_groups[index] if seq_groups is not None else [seq_id]
            route_tokens = routes[start:end].detach().to(dtype=torch.int16)
            for route_row in route_rows:
                routing_buffer[int(route_row), token_start : token_start + end - start].copy_(route_tokens)

    def record_decode_routing(
        self,
        rows: torch.Tensor,
        positions: torch.Tensor,
        routes: torch.Tensor | None,
    ) -> None:
        """Record one decode-input route per active row entirely on device."""

        if routes is None:
            return
        routing_buffer = self._ensure_routing_buffer(routes)
        if int(routes.shape[0]) < int(rows.numel()):
            raise RuntimeError("decode routing capture has fewer rows than the active batch")
        if positions.numel() != rows.numel():
            raise RuntimeError("decode routing positions do not match the active batch")
        routing_buffer[rows, positions.to(dtype=torch.long)] = routes[: rows.numel()].detach().to(dtype=torch.int16)

    @property
    def routing_buffer(self) -> torch.Tensor | None:
        """Dense device-side R3 buffer used by final and continuous outputs."""

        return self._routing_buffer

    @property
    def has_routing(self) -> bool:
        return self._routing_buffer is not None

    def _ensure_routing_buffer(self, routes: torch.Tensor) -> torch.Tensor:
        if routes.ndim != 3:
            raise RuntimeError("captured routing must have shape (tokens, layers, top_k)")
        route_shape = tuple(routes.shape[1:])
        if self._routing_buffer is not None and tuple(self._routing_buffer.shape[2:]) != route_shape:
            raise RuntimeError("captured routing layer/top-k shape changed during rollout")
        required_rows = len(self.prompts)
        if self._routing_buffer is None:
            capacity = max(required_rows, 1)
            self._routing_buffer = torch.empty(
                (capacity, self.max_cache_len, *route_shape),
                device=routes.device,
                dtype=torch.int16,
            )
            self._routing_capacity = capacity
        elif required_rows > self._routing_capacity:
            capacity = max(required_rows, self._routing_capacity * 2)
            expanded = torch.empty(
                (capacity, self.max_cache_len, *route_shape),
                device=self._routing_buffer.device,
                dtype=self._routing_buffer.dtype,
            )
            expanded[: self._routing_capacity].copy_(self._routing_buffer)
            self._routing_buffer = expanded
            self._routing_capacity = capacity
        return self._routing_buffer

    def to_rollout(self) -> RolloutOutput:
        """Materialize Python rollout state into padded tensors for the API."""
        input_ids, attention_mask, response_mask, logprobs = pad_rollout_rows(
            self.prompts, self.generated, self.logprobs
        )
        reasons = [reason or "unknown" for reason in self.finish_reason]
        routed_experts = None
        if self._routing_buffer is not None:
            expected = [
                max(len(prompt) + len(response) - 1, 0) for prompt, response in zip(self.prompts, self.generated)
            ]
            max_expected = max(expected, default=0)
            materialized = self._routing_buffer[: len(self.prompts), :max_expected].cpu()
            routed_experts = [materialized[row, :count].contiguous() for row, count in enumerate(expected)]
        return RolloutOutput(
            prompt_ids=self.prompts,
            response_ids=self.generated,
            input_ids=input_ids,
            attention_mask=attention_mask,
            response_mask=response_mask,
            logprobs=logprobs,
            finish_reason=reasons,
            metrics=self.metrics,
            routed_experts=routed_experts,
        )


def _normalize_prompt_features(features: list[dict | None] | None, count: int) -> list[dict | None]:
    if features is None:
        return [None for _ in range(count)]
    if len(features) != count:
        raise ValueError(f"prompt_features length mismatch: got {len(features)} for {count} prompts")
    return list(features)


def _slice_prompt_image_features(
    features: dict | None,
    prompt: list[int],
    cursor: int,
    chunk_len: int,
) -> tuple[list[bool], dict | None]:
    if features is None:
        return [False] * chunk_len, None
    image_embeds = _feature_tensor(features, "image_embeds")
    if image_embeds is None:
        image_embeds = _feature_tensor(features, "image_features")
    if image_embeds is None:
        image_embeds = _feature_tensor(features, "projected_image_embeds")
    if image_embeds is None:
        if not any(
            key in features
            for key in (
                "pixel_values",
                "input_image_embeds",
                "image_sizes",
                "image_attention_mask",
                "image_grid_thw",
                "target_sizes",
                "pixel_values_videos",
                "input_features",
                "multimodal_feature_rows",
            )
        ):
            return [False] * chunk_len, None
    full_mask = _prompt_image_mask(features, prompt)
    local_mask = full_mask[cursor : cursor + chunk_len]
    local_count = sum(local_mask)
    if local_count == 0:
        return local_mask, None
    start = sum(full_mask[:cursor])
    end = start + local_count
    if image_embeds is None:
        payload_features = dict(features)
        modality_token_ids = dict(features.get("modality_token_ids") or {})
        if features.get("image_token_id") is not None:
            modality_token_ids.setdefault("image", int(features["image_token_id"]))
        modality_offsets = {}
        modality_counts = {}
        chunk = prompt[cursor : cursor + chunk_len]
        for modality, token_id in modality_token_ids.items():
            token_id = int(token_id)
            modality_offsets[modality] = sum(int(token) == token_id for token in prompt[:cursor])
            modality_counts[modality] = sum(int(token) == token_id for token in chunk)
        payload_features.update(
            {
                "multimodal_token_offset": start,
                "multimodal_token_count": local_count,
                "modality_token_offsets": modality_offsets,
                "modality_token_counts": modality_counts,
                "multimodal_token_ids": [token for token in chunk if token in modality_token_ids.values()],
                "image_token_offset": start,
                "image_token_count": local_count,
            }
        )
        for key in (
            "pixel_values",
            "input_image_embeds",
            "image_sizes",
            "image_attention_mask",
            "image_grid_thw",
            "target_sizes",
            "num_patches_per_image",
            "downsample_mode",
            "processor_expanded_image_tokens",
            "image_token_id",
        ):
            if features.get(key) is not None:
                payload_features[key] = features[key]
        return local_mask, payload_features
    if image_embeds.ndim != 2:
        raise ValueError("image_embeds must have shape (num_image_tokens, hidden_size)")
    if int(image_embeds.shape[0]) < end:
        raise ValueError("image_embeds has fewer rows than image placeholder tokens")
    return local_mask, {"image_embeds": image_embeds[start:end]}


def _slice_prompt_mrope_positions(features: dict | None, cursor: int, chunk_len: int) -> torch.Tensor | None:
    if features is None or features.get("mrope_position_ids") is None:
        return None
    positions = _feature_tensor(features, "mrope_position_ids")
    if positions is None:
        return None
    if positions.ndim == 3 and int(positions.shape[0]) == 3 and int(positions.shape[1]) == 1:
        positions = positions[:, 0, :]
    elif positions.ndim == 3 and int(positions.shape[0]) == 1 and int(positions.shape[1]) == 3:
        positions = positions[0]
    if positions.ndim != 2 or int(positions.shape[0]) != 3:
        raise ValueError("mrope_position_ids must have shape (3, prompt_len)")
    end = cursor + chunk_len
    if int(positions.shape[-1]) < end:
        raise ValueError("mrope_position_ids length must cover the full prompt")
    return positions[:, cursor:end].to(dtype=torch.long).cpu()


def _prompt_mrope_position_delta(features: dict | None, prompt_len: int) -> int:
    positions = _slice_prompt_mrope_positions(features, 0, prompt_len)
    if positions is None or positions.numel() == 0:
        return 0
    return int(positions.max().item()) + 1 - int(prompt_len)


def _prefill_multimodal_features(
    feature_mask: list[bool],
    image_features: list[dict],
    mrope_position_parts: list[torch.Tensor] | None = None,
    image_sequence_modes: list[bool] | None = None,
) -> dict:
    features = {}
    if image_sequence_modes is not None and any(image_sequence_modes):
        features["image_sequence_mask"] = torch.tensor(image_sequence_modes, dtype=torch.bool)
    if mrope_position_parts is not None:
        features["mrope_position_ids"] = torch.cat(mrope_position_parts, dim=1).to(dtype=torch.long)
    if not image_features:
        if any(feature_mask):
            features.update(
                {"image_token_mask": torch.tensor(feature_mask, dtype=torch.bool), "image_embeds": torch.empty(0, 0)}
            )
        return features
    features.update(
        {
            "image_token_mask": torch.tensor(feature_mask, dtype=torch.bool),
            "image_feature_rows": image_features,
        }
    )
    return features


def _feature_tensor(features: dict, key: str) -> torch.Tensor | None:
    value = features.get(key)
    if value is None:
        return None
    return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)


def _prompt_image_mask(features: dict, prompt: list[int]) -> list[bool]:
    mask = features.get("image_token_mask")
    if mask is not None:
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask)
        mask_list = [bool(item) for item in mask.reshape(-1).tolist()]
        if len(mask_list) != len(prompt):
            raise ValueError("image_token_mask length must match prompt length")
        return mask_list
    token_ids = dict(features.get("modality_token_ids") or {})
    if features.get("image_token_id") is not None:
        token_ids.setdefault("image", int(features["image_token_id"]))
    if not token_ids:
        raise ValueError("multimodal features require a token mask or modality token ids")
    values = {int(value) for value in token_ids.values()}
    return [int(token) in values for token in prompt]


def _prompt_has_image(features: dict | None, prompt: list[int]) -> bool:
    if features is None:
        return False
    mask = features.get("image_token_mask")
    if mask is not None:
        return bool(torch.as_tensor(mask, dtype=torch.bool).any())
    image_token_id = features.get("image_token_id")
    if image_token_id is None:
        image_token_id = (features.get("modality_token_ids") or {}).get("image")
    return image_token_id is not None and any(int(token) == int(image_token_id) for token in prompt)


def payload_to_infer_meta(payload: dict, device: torch.device) -> InferMeta:
    """Move a scheduler payload to device and expose it as model metadata."""

    if payload["mode"] == "prefill":
        # Prefill consumes a packed-varlen layout: `cu_seqlens` and `max_seqlen`
        # drive the attention kernel, while `cache_block_ids/offsets` tell the
        # KV writer where each prompt token's KV should be stored.
        prefix_lengths = payload["position_ids"][payload["cu_seqlens"][:-1].long()].to(dtype=torch.int32)
        cached_prefix = prefix_lengths.to(device, non_blocking=True) if bool(prefix_lengths.any()) else None
        return InferMeta(
            mode="prefill",
            sample_indices=payload["sample_indices"].to(device, non_blocking=True),
            cu_seqlens=payload["cu_seqlens"].to(device, non_blocking=True),
            max_seqlen=int(payload["max_seqlen"]),
            cache_seqlens=cached_prefix,
            sequence_lengths=(
                payload["sequence_lengths"].to(device, non_blocking=True)
                if payload.get("sequence_lengths") is not None
                else None
            ),
            block_table=payload["block_table"].to(device, non_blocking=True),
            cache_block_ids=payload["cache_block_ids"].to(device, non_blocking=True),
            cache_block_offsets=payload["cache_block_offsets"].to(device, non_blocking=True),
            recurrent_slots=payload["recurrent_slots"].to(device, non_blocking=True),
            prefill_logits_indices=(
                payload["prefill_logits_indices"].to(device, non_blocking=True)
                if "prefill_logits_indices" in payload
                else None
            ),
        )
    # Decode runs one token per active sequence and reads previously written
    # KV through the same `block_table`, with `cache_seqlens` giving how many
    # tokens have already been written into each block table row.
    return InferMeta(
        mode="decode",
        sample_indices=payload["sample_indices"].to(device, non_blocking=True),
        cache_seqlens=payload["cache_seqlens"].to(device, non_blocking=True),
        block_table=payload["block_table"].to(device, non_blocking=True),
        recurrent_slots=(
            payload["recurrent_slots"].to(device, non_blocking=True)
            if payload.get("recurrent_slots") is not None
            else None
        ),
    )


def load_tokenizer(model_path: str | None):
    """Load tokenizer when a checkpoint path is available."""

    if model_path is None:
        return None
    from areno.engine.data.tokenizer import load_tokenizer as _load_tokenizer

    return _load_tokenizer(model_path)


def _pad_blocks(blocks: list[int], width: int) -> list[int]:
    if not blocks:
        raise ValueError("block table row cannot be empty")
    return blocks + [blocks[-1]] * (width - len(blocks))

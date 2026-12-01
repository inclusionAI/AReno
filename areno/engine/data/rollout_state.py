"""Per-batch mutable state used by the rollout scheduler.

`InferenceBatchState` is the bookkeeping object that walks a list of prompts
through the paged-KV decode loop. It admits prompts under both a sequence
budget (`max_running_seqs`) and a paged-block budget (`num_cache_blocks`),
packs admitted prompts into varlen prefill payloads, and converts the
finished Python rows back into the padded tensors that `RolloutOutput`
exposes to the user.
"""

from __future__ import annotations

import torch

from areno.engine.data import RolloutOutput
from areno.engine.runtime.common import ceil_div, pad_rollout_rows
from areno.engine.runtime.metadata import InferMeta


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
    ):
        """Create rollout state and reserve bookkeeping for paged KV blocks."""

        self.prompts = prompts
        self.prompt_features = _normalize_prompt_features(prompt_features, len(prompts))
        self.generated = [[] for _ in prompts]
        self.logprobs = [[] for _ in prompts]
        self._routing_buffer: torch.Tensor | None = None
        self._routing_capacity = 0
        self.max_new_tokens = max_new_tokens
        self.finished = [False for _ in prompts]
        self.finish_reason = ["" for _ in prompts]
        self.metrics: dict[str, float] = {}
        self.max_running_seqs = max_running_seqs or len(prompts)
        self._max_cache_len = max_cache_len or max(len(prompt) + max_new_tokens for prompt in prompts)
        self.max_prefill_tokens = max_prefill_tokens
        self.kv_block_size = kv_block_size
        self.max_blocks_per_seq = ceil_div(self.max_cache_len, kv_block_size)
        self.num_cache_blocks = num_cache_blocks or self.max_running_seqs * self.max_blocks_per_seq
        self._pending_seq_id = 0
        self._free_blocks = list(range(self.num_cache_blocks))
        self._seq_to_blocks: dict[int, list[int]] = {}
        self._free_recurrent_slots = list(range(self.max_running_seqs))
        self._seq_to_recurrent_slot: dict[int, int] = {}
        self._prefill_cursor_by_seq: dict[int, int] = {}
        self._last_active_ids: list[int] = []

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

        return self._pending_seq_id < len(self.prompts)

    def build_prefill_payload(self) -> dict | None:
        """Admit as many pending prompts as the block and token budgets allow.

        The returned tensors are already packed for a varlen prefill call and
        include enough block metadata for the model to write each prompt token
        into its paged KV cache slot.
        """
        if self._pending_seq_id >= len(self.prompts):
            return None
        if not self._free_blocks and self._pending_seq_id not in self._seq_to_blocks:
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
        audio_feature_mask: list[bool] = []
        image_features: list[dict] = []
        image_sequence_modes: list[bool] = []
        audio_sequence_modes: list[bool] = []
        cu_seqlens = [0]
        sample_indices: list[int] = []
        block_table: list[list[int]] = []
        cache_block_ids: list[int] = []
        cache_block_offsets: list[int] = []
        recurrent_slots: list[int] = []
        active_ids: list[int] = []
        prefill_seq_ids: list[int] = []

        while self._pending_seq_id < len(self.prompts):
            seq_id = self._pending_seq_id
            if seq_id not in self._seq_to_blocks and len(self._seq_to_blocks) >= self.max_running_seqs:
                break
            prompt = self.prompts[seq_id]
            if len(prompt) + self.max_new_tokens > self.max_cache_len:
                raise ValueError("request exceeds configured max_cache_len")
            cursor = self._prefill_cursor_by_seq.get(seq_id, 0)
            remaining_budget = self.max_prefill_tokens - len(input_ids)
            if remaining_budget <= 0:
                break
            chunk_len = min(len(prompt) - cursor, remaining_budget)
            if chunk_len <= 0:
                break
            blocks = self._seq_to_blocks.get(seq_id)
            if blocks is None:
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
                            audio_feature_mask,
                            image_features,
                            image_sequence_modes,
                            audio_sequence_modes,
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
                blocks.append(self._free_blocks.pop(0))
            chunk = prompt[cursor : cursor + chunk_len]
            prefill_seq_ids.append(seq_id)
            input_ids.extend(chunk)
            local_mask, local_audio_mask, local_features = _slice_prompt_multimodal_features(
                self.prompt_features[seq_id],
                prompt,
                cursor,
                chunk_len,
            )
            feature_mask.extend(local_mask)
            audio_feature_mask.extend(local_audio_mask)
            image_sequence_modes.append(_prompt_has_image(self.prompt_features[seq_id], prompt))
            audio_sequence_modes.append(_prompt_has_audio(self.prompt_features[seq_id], prompt))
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
                sample_indices.append(len(input_ids) - 1)
                active_ids.append(seq_id)
                self._prefill_cursor_by_seq.pop(seq_id, None)
                self._pending_seq_id += 1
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
            audio_feature_mask,
            image_features,
            image_sequence_modes,
            audio_sequence_modes,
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
        audio_feature_mask: list[bool],
        image_features: list[dict],
        image_sequence_modes: list[bool],
        audio_sequence_modes: list[bool],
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
        if (
            any(feature_mask)
            or image_features
            or any(image_sequence_modes)
            or any(audio_sequence_modes)
            or mrope_position_parts is not None
        ):
            payload["features"] = _prefill_multimodal_features(
                feature_mask,
                image_features,
                mrope_position_parts,
                image_sequence_modes,
                audio_sequence_modes,
                audio_feature_mask,
            )
        return payload

    def ensure_decode_blocks(self, seq_ids: list[int], next_positions: list[int]) -> None:
        """Allocate one decode KV block for rows whose next token starts a block."""

        for seq_id, next_position in zip(seq_ids, next_positions, strict=True):
            if next_position < 0 or next_position % self.kv_block_size != 0:
                continue
            blocks = self._seq_to_blocks.get(int(seq_id))
            if blocks is None:
                continue
            required_blocks = next_position // self.kv_block_size + 1
            while len(blocks) < required_blocks:
                if not self._free_blocks:
                    raise RuntimeError("paged KV cache exhausted during decode")
                blocks.append(self._free_blocks.pop(0))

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
        audio_feature_mask: list[bool] = []
        image_features: list[dict] = []
        image_sequence_modes: list[bool] = []
        audio_sequence_modes: list[bool] = []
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
            prompt_mask, prompt_audio_mask, prompt_image_features = _slice_prompt_multimodal_features(
                self.prompt_features[seq_id], self.prompts[seq_id], 0, len(self.prompts[seq_id])
            )
            feature_mask.extend(prompt_mask)
            feature_mask.extend([False] * response_len)
            audio_feature_mask.extend(prompt_audio_mask)
            audio_feature_mask.extend([False] * response_len)
            if prompt_image_features is not None:
                image_features.append(prompt_image_features)
            image_sequence_modes.append(_prompt_has_image(self.prompt_features[seq_id], self.prompts[seq_id]))
            audio_sequence_modes.append(_prompt_has_audio(self.prompt_features[seq_id], self.prompts[seq_id]))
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
            audio_feature_mask,
            image_features,
            image_sequence_modes,
            audio_sequence_modes,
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
        for index, seq_id in enumerate(seq_ids):
            start, end = int(cu_seqlens[index]), int(cu_seqlens[index + 1])
            token_start = int(payload["position_ids"][start].item())
            routing_buffer[int(seq_id), token_start : token_start + end - start].copy_(
                routes[start:end].detach().to(dtype=torch.int16)
            )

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
    """Backward-compatible image-only view of multimodal feature slicing."""

    image_mask, _audio_mask, payload = _slice_prompt_multimodal_features(features, prompt, cursor, chunk_len)
    return image_mask, payload


def _slice_prompt_multimodal_features(
    features: dict | None,
    prompt: list[int],
    cursor: int,
    chunk_len: int,
) -> tuple[list[bool], list[bool], dict | None]:
    """Slice image and audio processor features for one prefill chunk."""

    if features is None:
        empty = [False] * chunk_len
        return empty, empty.copy(), None
    image_embeds = _feature_tensor(features, "image_embeds")
    if image_embeds is None:
        image_embeds = _feature_tensor(features, "image_features")
    if image_embeds is None:
        image_embeds = _feature_tensor(features, "projected_image_embeds")
    audio_embeds = _feature_tensor(features, "audio_embeds")
    if image_embeds is None and audio_embeds is None:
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
                "input_audio_embeds",
                "audio_embeds",
                "audio_embed_sizes",
                "audio_attention_mask",
                "multimodal_feature_rows",
            )
        ):
            empty = [False] * chunk_len
            return empty, empty.copy(), None

    image_mask = _prompt_modality_mask(features, prompt, "image")
    audio_mask = _prompt_modality_mask(features, prompt, "audio")
    local_image_mask = image_mask[cursor : cursor + chunk_len]
    local_audio_mask = audio_mask[cursor : cursor + chunk_len]
    image_count = sum(local_image_mask)
    audio_count = sum(local_audio_mask)
    if image_count == 0 and audio_count == 0:
        return local_image_mask, local_audio_mask, None

    payload_features = dict(features)
    modality_token_ids = dict(features.get("modality_token_ids") or {})
    for modality in ("image", "audio"):
        token_id = features.get(f"{modality}_token_id")
        if token_id is not None:
            modality_token_ids.setdefault(modality, int(token_id))
    chunk = prompt[cursor : cursor + chunk_len]
    modality_offsets = {
        modality: sum(int(token) == int(token_id) for token in prompt[:cursor])
        for modality, token_id in modality_token_ids.items()
    }
    modality_counts = {
        modality: sum(int(token) == int(token_id) for token in chunk)
        for modality, token_id in modality_token_ids.items()
    }
    payload_features["modality_token_offsets"] = modality_offsets
    payload_features["modality_token_counts"] = modality_counts
    # The shared visual embedding stream may also contain video tokens, as
    # indicated by the processor's explicit visual token mask.
    image_start = sum(image_mask[:cursor])
    payload_features["image_token_offset"] = image_start
    payload_features["image_token_count"] = image_count
    payload_features["audio_token_offset"] = modality_offsets.get("audio", 0)
    payload_features["audio_token_count"] = modality_counts.get("audio", 0)

    if image_embeds is not None:
        if image_embeds.ndim != 2:
            raise ValueError("image_embeds must have shape (num_image_tokens, hidden_size)")
        image_end = image_start + image_count
        if int(image_embeds.shape[0]) < image_end:
            raise ValueError("image_embeds has fewer rows than image placeholder tokens")
        payload_features["image_embeds"] = (
            image_embeds
            if image_start == 0 and image_end == int(image_embeds.shape[0])
            else image_embeds[image_start:image_end]
        )
    if audio_embeds is not None:
        if audio_embeds.ndim != 2:
            raise ValueError("audio_embeds must have shape (num_audio_tokens, hidden_size)")
        audio_start = sum(audio_mask[:cursor])
        audio_end = audio_start + audio_count
        if int(audio_embeds.shape[0]) < audio_end:
            raise ValueError("audio_embeds has fewer rows than audio placeholder tokens")
        payload_features["audio_embeds"] = (
            audio_embeds
            if audio_start == 0 and audio_end == int(audio_embeds.shape[0])
            else audio_embeds[audio_start:audio_end]
        )
    return local_image_mask, local_audio_mask, payload_features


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
    audio_sequence_modes: list[bool] | None = None,
    audio_feature_mask: list[bool] | None = None,
) -> dict:
    features = {}
    if image_sequence_modes is not None and any(image_sequence_modes):
        features["image_sequence_mask"] = torch.tensor(image_sequence_modes, dtype=torch.bool)
    if audio_sequence_modes is not None and any(audio_sequence_modes):
        features["audio_sequence_mask"] = torch.tensor(audio_sequence_modes, dtype=torch.bool)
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
            "audio_feature_rows": image_features,
        }
    )
    if audio_feature_mask is not None:
        audio_mask = torch.tensor(audio_feature_mask, dtype=torch.bool)
        features["audio_token_mask"] = audio_mask
        features["image_token_mask"] &= ~audio_mask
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
    image_token_id = features.get("image_token_id")
    if image_token_id is None:
        image_token_id = (features.get("modality_token_ids") or {}).get("image")
    if image_token_id is None:
        raise ValueError("multimodal features require a token mask or modality token ids")
    return [int(token) == int(image_token_id) for token in prompt]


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


def _prompt_has_audio(features: dict | None, prompt: list[int]) -> bool:
    if features is None:
        return False
    mask = features.get("audio_token_mask")
    if mask is not None:
        return bool(torch.as_tensor(mask, dtype=torch.bool).any())
    audio_token_id = features.get("audio_token_id")
    if audio_token_id is None:
        audio_token_id = (features.get("modality_token_ids") or {}).get("audio")
    return audio_token_id is not None and any(int(token) == int(audio_token_id) for token in prompt)


def _prompt_modality_mask(features: dict | None, prompt: list[int], modality: str) -> list[bool]:
    if features is None:
        return [False] * len(prompt)
    mask = features.get(f"{modality}_token_mask")
    if mask is not None:
        values = [bool(item) for item in torch.as_tensor(mask).reshape(-1).tolist()]
        if len(values) != len(prompt):
            raise ValueError(f"{modality}_token_mask length must match prompt length")
        return values
    token_id = features.get(f"{modality}_token_id")
    if token_id is None:
        token_id = (features.get("modality_token_ids") or {}).get(modality)
    if token_id is None:
        return [False] * len(prompt)
    return [int(token) == int(token_id) for token in prompt]


def payload_to_infer_meta(payload: dict, device: torch.device) -> InferMeta:
    """Move a scheduler payload to device and expose it as model metadata."""

    if payload["mode"] == "prefill":
        # Prefill consumes a packed-varlen layout: `cu_seqlens` and `max_seqlen`
        # drive the attention kernel, while `cache_block_ids/offsets` tell the
        # KV writer where each prompt token's KV should be stored.
        prefix_lengths = payload["position_ids"][payload["cu_seqlens"][:-1].long()].to(dtype=torch.int32)
        cached_prefix = prefix_lengths.to(device, non_blocking=True) if bool(prefix_lengths.any()) else None
        kv_lengths = prefix_lengths + payload["cu_seqlens"].diff() if cached_prefix is not None else None
        cu_seqlens_k = (
            torch.cat((torch.zeros(1, dtype=torch.int32), kv_lengths.cumsum(0, dtype=torch.int32)))
            if kv_lengths is not None
            else None
        )
        return InferMeta(
            mode="prefill",
            sample_indices=payload["sample_indices"].to(device, non_blocking=True),
            cu_seqlens=payload["cu_seqlens"].to(device, non_blocking=True),
            max_seqlen=int(payload["max_seqlen"]),
            cache_seqlens=cached_prefix,
            cu_seqlens_k=cu_seqlens_k.to(device, non_blocking=True) if cu_seqlens_k is not None else None,
            max_seqlen_k=int(kv_lengths.max()) if kv_lengths is not None else None,
            sequence_lengths=(
                payload["sequence_lengths"].to(device, non_blocking=True)
                if payload.get("sequence_lengths") is not None
                else None
            ),
            block_table=payload["block_table"].to(device, non_blocking=True),
            cache_block_ids=payload["cache_block_ids"].to(device, non_blocking=True),
            cache_block_offsets=payload["cache_block_offsets"].to(device, non_blocking=True),
            recurrent_slots=payload["recurrent_slots"].to(device, non_blocking=True),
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

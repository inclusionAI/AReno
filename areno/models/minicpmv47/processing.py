"""Pack image and video crops in prompt order and assign canvas M-RoPE positions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, groupby
from typing import Any

import torch


def configure_video_decoder(processor: Any) -> None:
    """Use PyAV directly where Transformers cannot use TorchCodec."""
    from transformers.utils import is_av_available, is_torchcodec_available
    from transformers.video_utils import load_video

    if is_torchcodec_available() or not is_av_available():
        return

    def fetch_videos(references, sample_indices_fn=None):
        if isinstance(references, list):
            return list(zip(*(fetch_videos(ref, sample_indices_fn) for ref in references)))
        return load_video(references, backend="pyav", sample_indices_fn=sample_indices_fn)

    processor.video_processor.fetch_videos = fetch_videos


@dataclass(frozen=True)
class Crop:
    start: int
    stop: int
    modality: int
    height: int
    width: int


def _media_groups(
    tokens: Sequence[int], types: list[int], sizes: dict[int, list[list[int]]], markers: set[int], slice_start: int
) -> list[list[list[Crop]]]:
    grids = {modality: iter(values) for modality, values in sizes.items()}
    groups: list[list[list[Crop]]] = []
    previous_end = 0
    offset = 0
    for modality, run in groupby(types):
        end = offset + sum(1 for _ in run)
        if modality:
            grid = next(grids[modality], None) if modality in grids else None
            if grid is None or offset == 0:
                raise ValueError("MiniCPM-V 4.7 crop does not match the supplied media grids")
            crop = Crop(offset, end, modality, *grid)
            if groups and tokens[offset - 1] == slice_start:
                groups[-1][-1].append(crop)
            elif groups and all(token in markers for token in tokens[previous_end : offset - 1]):
                groups[-1].append([crop])
            else:
                groups.append([[crop]])
            previous_end = end
        offset = end
    if any(next(grids_for_media, None) is not None for grids_for_media in grids.values()):
        raise ValueError("MiniCPM-V 4.7 received media grids without matching prompt tokens")
    return groups


def _crop_positions(
    positions: torch.Tensor,
    crop: Crop,
    origin: int,
    merge: int,
    *,
    canvas: tuple[int, int] | None = None,
    offset: tuple[int, int] = (0, 0),
) -> None:
    height, width = crop.height // merge, crop.width // merge
    if height * width != crop.stop - crop.start:
        raise ValueError("MiniCPM-V 4.7 crop token count does not match its merged patch grid")
    canvas_height, canvas_width = canvas or (height, width)
    rows = torch.linspace(0, canvas_height - 1, height).round().long() + origin + offset[0]
    cols = torch.linspace(0, canvas_width - 1, width).round().long() + origin + offset[1]
    positions[1, crop.start : crop.stop] = rows.repeat_interleave(width)
    positions[2, crop.start : crop.stop] = cols.repeat(height)


def _frame_positions(positions: torch.Tensor, frame: list[Crop], frame_end: int, origin: int, merge: int) -> int:
    thumbnail, *slices = frame
    first = thumbnail.start - 1
    positions[:, first:frame_end] = origin
    positions[1:, first] = max(origin - 1, 0)
    height, width = thumbnail.height // merge, thumbnail.width // merge
    if slices:
        columns = next((i for i, (a, b) in enumerate(zip(slices, slices[1:]), 1) if b.start - a.stop > 2), len(slices))
        if len(slices) % columns:
            columns = len(slices)
        tile_height, tile_width = slices[0].height // merge, slices[0].width // merge
        height, width = (len(slices) // columns) * tile_height, columns * tile_width
    positions[1:, thumbnail.stop] = torch.tensor([origin + height, origin + width])
    _crop_positions(positions, thumbnail, origin, merge, canvas=(height, width))
    for i, crop in enumerate(slices):
        row, col = divmod(i, columns)
        top, left = row * tile_height, col * tile_width
        positions[1:, crop.start - 1] = torch.tensor([origin + top, origin + left])
        positions[1:, crop.stop] = torch.tensor(
            [origin + top + crop.height // merge - 1, origin + left + crop.width // merge - 1]
        )
        _crop_positions(positions, crop, origin, merge, offset=(top, left))
        if i + 1 < len(slices) and slices[i + 1].start - crop.stop > 2:
            gap = slice(crop.stop + 1, slices[i + 1].start - 1)
            positions[1, gap] = origin + top + tile_height - 1
            positions[2, gap] = origin + width
    return origin + max(height, width) + 1


def canvas_positions(
    tokens: Sequence[int],
    groups: list[list[list[Crop]]],
    markers: set[int],
    merge: int,
) -> torch.Tensor:
    """Return temporal, height, and width positions for one unpadded prompt."""
    positions = torch.empty((3, len(tokens)), dtype=torch.long)
    cursor = origin = 0
    for group in groups:
        for i, frame in enumerate(group):
            start = frame[0].start - 1
            if start > cursor:
                positions[:, cursor:start] = torch.arange(origin, origin + start - cursor)
                origin += start - cursor + int(i > 0)
            end = frame[-1].stop
            while end < len(tokens) and tokens[end] in markers:
                end += 1
            if frame[0].stop >= end:
                raise ValueError("MiniCPM-V 4.7 media crop is missing its closing marker")
            origin = _frame_positions(positions, frame, end, origin, merge)
            cursor = end
    positions[:, cursor:] = torch.arange(origin, origin + len(tokens) - cursor)
    return positions


def prepare_media_features(processor: Any, tokens: list[int], features: dict[str, Any]) -> None:
    """Unify processor image/video crops as ordered inputs to the shared vision tower."""
    types = torch.as_tensor(features.pop("mm_token_type_ids")).reshape(-1)
    if types.numel() != len(tokens):
        raise ValueError("MiniCPM-V 4.7 media types do not align with prompt tokens")
    if not types.any():
        return
    tokenizer = processor.tokenizer
    markers = {
        tokenizer.convert_tokens_to_ids(getattr(processor, attr))
        for attr in ("image_start_token", "image_end_token", "slice_start_token", "slice_end_token")
    }
    markers.update(tokenizer.encode("\n", add_special_tokens=False))
    slice_start = tokenizer.convert_tokens_to_ids(processor.slice_start_token)
    sizes: dict[int, list[list[int]]] = {}
    pixels = {}
    modes = set()
    for modality, pixel_key, size_key, media_processor in (
        (1, "pixel_values", "target_sizes", processor.image_processor),
        (2, "pixel_values_videos", "target_sizes_videos", processor.video_processor),
    ):
        if pixel_key in features:
            sizes[modality] = torch.as_tensor(features.pop(size_key)).reshape(-1, 2).tolist()
            pixels[modality] = torch.as_tensor(features.pop(pixel_key))
            modes.add(media_processor.downsample_mode)
    if len(modes) != 1:
        raise ValueError("MiniCPM-V 4.7 requires a common image/video downsampling mode")
    mode = modes.pop()
    groups = _media_groups(tokens, types.tolist(), sizes, markers, slice_start)
    features["mrope_position_ids"] = canvas_positions(tokens, groups, markers, 2 if mode == "4x" else 4)
    media_chunks = {}
    for modality, tensor in pixels.items():
        patch_size = tensor.shape[-2]
        boundaries = list(accumulate((h * w * patch_size for h, w in sizes[modality]), initial=0))
        if tensor.ndim != 4 or tensor.shape[-1] != boundaries[-1]:
            raise ValueError("MiniCPM-V 4.7 processor pixels do not match their target sizes")
        media_chunks[modality] = iter([tensor[..., start:end] for start, end in zip(boundaries, boundaries[1:])])
    ordered = [crop for group in groups for frame in group for crop in frame]
    features["target_sizes"] = torch.tensor([(crop.height, crop.width) for crop in ordered])
    features["pixel_values"] = torch.cat([next(media_chunks[crop.modality]) for crop in ordered], dim=-1)
    features["image_token_mask"] = types != 0
    features["downsample_mode"] = mode
    features["processor_expanded_image_tokens"] = True

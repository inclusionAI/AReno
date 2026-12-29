"""Qwen4 per-layer embeddings and packed, slot-local history."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from areno.accel.normalization import areno_optional_scale_rmsnorm
from areno.engine.layers.linear import native_projection


def normalize(x, eps):
    # A fixed reduction per row keeps the last BF16 bit independent of
    # the number of prompt, decode or recompute rows.
    x = x.float()
    if x.is_cuda:
        return areno_optional_scale_rmsnorm(x, None, eps)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class Projection(nn.Linear):
    def forward(self, x):
        if x.is_cuda:
            return native_projection(self, x)
        return super().forward(x)


class StreamNorm(nn.Module):
    """Zero-centered RMS scale, with independent statistics per stream."""

    def __init__(self, width, group, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.group = group
        self.eps = eps

    def forward(self, x):
        scaled = normalize(x.unflatten(-1, (-1, self.group)), self.eps)
        return (scaled.flatten(-2) * (1 + self.weight.float())).to(x.dtype)


def _history(x, depth, stride, pad, cu, cache, slots):
    """Return current and delayed rows without crossing packed or request boundaries."""
    flat = x.flatten(0, 1)
    device = x.device
    if cu is None:
        rows = x.shape[0] if slots is None else slots.numel()
        cu = torch.arange(rows + 1, device=device) * (len(flat) // rows)
    else:
        cu = cu.long()
    positions = torch.arange(len(flat), device=device)
    seq = torch.bucketize(positions, cu[1:], right=True)
    start = cu[seq]
    history = cache.index_select(0, slots) if slots is not None else None
    if history is not None:
        # Include the previous suffix for chunks shorter than the history window.
        offsets = torch.arange(-depth, 0, device=device)
        source = cu[1:, None] + offsets
        local = source - cu[:-1, None]
        old = history[torch.arange(len(slots), device=device)[:, None], local.clamp_max(-1)]
        mask = (local >= 0).view(*local.shape, *([1] * (flat.ndim - 1)))
        cache.index_copy_(0, slots, torch.where(mask, flat[source.clamp_min(0)], old))
    yield x
    for delay in range(stride, depth + 1, stride):
        source = positions - delay
        local = source - start
        old = pad if history is None else history[seq, local.clamp_max(-1)]
        valid = (local >= 0).view(-1, *([1] * (flat.ndim - 1)))
        yield torch.where(valid, flat[source.clamp_min(0)], old).view_as(x)


class NGramEmbedding(nn.Module):
    def __init__(self, text):
        super().__init__()
        self.order = text["ngram_size"]
        self.heads = text["heads_per_ngram"]
        count = self.heads * (self.order - 1)
        self.width = text["ple_embed_dim"] // count
        eos = text["eos_token_id"]
        self.eos = eos[0] if isinstance(eos, list) else eos
        self.register_buffer("layer_multipliers", torch.empty(self.order, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.empty(count, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.empty(count, dtype=torch.long))
        # Frozen safetensors views stay memory mapped on the host. Keeping
        # them outside buffers prevents model.to() from copying the whole table.
        self.shards = ()
        self.cache = None

    def _lookup(self, rows):
        host = rows.flatten().cpu()
        stride = len(self.shards[0])
        order = host.argsort()
        sorted_rows = host[order]
        parts, counts = torch.unique_consecutive(sorted_rows // stride, return_counts=True)
        output = self.shards[0].new_empty(len(host), self.width)
        start = 0
        for part, count in zip(parts.tolist(), counts.tolist(), strict=True):
            end = start + count
            output[order[start:end]] = self.shards[part].index_select(0, sorted_rows[start:end] - part * stride)
            start = end
        return output.to(rows.device).view(*rows.shape[:-1], -1)

    def forward(self, ids, cu, slots):
        history = _history(ids.long(), self.order - 1, 1, self.eos, cu, self.cache, slots)
        mixed = next(history) * self.layer_multipliers[0]
        valid = torch.ones_like(ids, dtype=torch.bool)
        blocks = []
        for i, prev in enumerate(history, 1):
            valid = valid & (prev != self.eos)
            mixed = mixed ^ (torch.where(valid, prev, self.eos) * self.layer_multipliers[i])
            blocks.append(mixed)
        hashes = torch.stack(blocks, dim=-1).repeat_interleave(self.heads, dim=-1)
        rows = hashes.remainder(self.ngram_heads_vocab_sizes) + self.ngram_heads_offsets
        return self._lookup(rows)


class PerLayerEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        text = config.hf_text_config
        self.ple_embedding = NGramEmbedding(text)
        width = config.hidden_size
        channels = width * text["hc_count"]
        self.width = width
        self.key_proj = Projection(text["ple_embed_dim"], channels, bias=False)
        self.value_proj = Projection(text["ple_embed_dim"], width, bias=False)
        self.norm_key = StreamNorm(channels, width, config.rms_norm_eps)
        self.norm_query = StreamNorm(channels, width, config.rms_norm_eps)
        self.norm_conv = StreamNorm(channels, width, config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            channels, channels, text["ple_conv_kernel_size"], groups=channels, dilation=text["ngram_size"], bias=False
        )
        self.stride = text["ngram_size"]
        self.depth = self.stride * (text["ple_conv_kernel_size"] - 1)
        self.cache = None

    def allocate(self, count):
        table = self.ple_embedding
        self.cache = self.conv1d.weight.new_zeros(count, self.depth, self.conv1d.in_channels)
        table.cache = table.layer_multipliers.new_full((count, table.order - 1), table.eos)

    def reset(self, slots=None):
        if self.cache is None:
            return
        table = self.ple_embedding
        if slots is None:
            self.cache.zero_()
            table.cache.fill_(table.eos)
        else:
            self.cache.index_fill_(0, slots.long(), 0)
            table.cache.index_fill_(0, slots.long(), table.eos)

    def forward(self, hidden, emb, train_meta, infer_meta):
        meta = infer_meta if infer_meta is not None else train_meta
        cu = getattr(meta, "cu_seqlens", None)
        slots = None
        if infer_meta is not None:
            slots = infer_meta.recurrent_slots
            slots = (slots if slots is not None else infer_meta.block_table[:, 0]).long()
        key = self.norm_key(self.key_proj(emb))
        query = self.norm_query(hidden)
        score = (key * query).unflatten(-1, (-1, self.width)).sum(-1, keepdim=True) / math.sqrt(self.width)
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt())
        value = (gate * self.value_proj(emb).unsqueeze(-2)).flatten(-2)
        taps = _history(self.norm_conv(value), self.depth, self.stride, 0, cu, self.cache, slots)
        conv = sum(row.float() * self.conv1d.weight[:, 0, -1 - i].float() for i, row in enumerate(taps))
        return value + F.silu(conv.to(value.dtype))

"""Grouped key selection for Qwen4 sparse attention."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .ple import Projection, StreamNorm


def _selected_attention(q, k, v, indices, valid):
    # One query per row. Keep KV heads grouped to avoid expanding the cache.
    keys = k[indices].transpose(1, 2).float()
    values = v[indices].transpose(1, 2).float()
    q = q.unflatten(1, (k.shape[1], -1))
    scores = (q.float() @ keys.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    probs = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
    return (probs @ values).flatten(1, 2).to(q.dtype)


class GroupIndexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        text = config.hf_text_config
        if text["indexer_kv_heads"] != 1:
            raise ValueError("Qwen4 requires a single index key head")
        self.dim = text["indexer_head_dim"]
        self.group = text["indexer_compress_ratio"]
        self.budget = text["indexer_budget"]
        self.index_qk_proj = Projection(config.hidden_size, (text["indexer_n_heads"] + 1) * self.dim, bias=False)
        self.q_layernorm = StreamNorm(self.dim, self.dim, config.rms_norm_eps)
        self.k_layernorm = StreamNorm(self.dim, self.dim, config.rms_norm_eps)

    def _select(self, queries, keys, lengths):
        # A group becomes visible at its last token. The incomplete tail is
        # always visible and does not consume a slot in the top-k budget.
        g = self.group
        scores = (queries.float() @ keys.float().transpose(1, 2)).relu().sum(1)
        complete = lengths[:, None] // g
        groups = torch.arange(keys.size(1), device=keys.device)
        scores.masked_fill_(groups >= complete, -torch.inf)
        chosen = scores.topk(self.budget // g, dim=-1).indices
        offsets = torch.arange(g, device=keys.device)
        full = (chosen.unsqueeze(-1) * g + offsets).flatten(1)
        tail = complete * g + offsets[:-1]
        return torch.cat((full, tail), 1), torch.cat((full < complete * g, tail < lengths[:, None]), 1)

    @torch.no_grad()
    def _plan(self, attn, x, positions, train, infer):
        g = self.group
        n = positions.numel()
        meta = infer if infer is not None else train
        cu = getattr(meta, "cu_seqlens", None)
        decode = infer is not None and infer.mode == "decode"
        if decode:
            length = infer.block_table.size(1) * attn.k_cache.size(1)
        else:
            length = getattr(meta, "max_seqlen_k", None) or getattr(meta, "max_seqlen", None) or x.shape[1]
        limit = self.budget + g - 1
        if infer is None and length <= limit:
            return None
        projected = self.index_qk_proj(x).view(n, -1, self.dim)
        raw = projected[:, -1]
        device = x.device
        pos = positions.flatten().long()
        if infer is not None:
            page = attn.k_cache.size(1)
            if decode:
                rows = torch.arange(n, device=device) // infer.tokens_per_seq
                pages, offsets = infer.block_table[rows, pos // page], pos % page
            else:
                pages, offsets = infer.cache_block_ids, infer.cache_block_offsets
            attn.index_cache[pages.long(), offsets.long()] = raw
            if length <= limit:
                return None
            raw = attn.index_cache.flatten(0, 1)

        span = torch.arange(length, device=device)
        if cu is None:
            width = infer.tokens_per_seq if decode else x.shape[1]
            cu = torch.arange(n // width + 1, device=device) * width
        if infer is None:
            physical = (cu[:-1, None] + span).clamp_max(n - 1)
        else:
            physical = infer.block_table[:, span // page].long().clamp_min(0) * page + span % page
        # Average before normalization and rotate at the first position of each group.
        starts = span[: length // g * g : g]
        pooled = raw[physical[:, : len(starts) * g]].unflatten(1, (-1, g)).float().mean(2).to(raw.dtype)
        keys = self.k_layernorm(pooled).unsqueeze(2)
        keys, _ = attn.rope(keys, keys, starts[None])
        query = self.q_layernorm(projected[:, :-1]).unsqueeze(0)
        query, _ = attn.rope(query, query, pos[None])
        rows = torch.bucketize(torch.arange(n, device=device), cu[1:], right=True)
        # Decode must have static shapes during graph replay. Mask the dense
        # prefix below instead of making a data-dependent CUDA allocation.
        active = torch.arange(n, device=device) if decode else torch.where(pos >= limit)[0]
        return active, rows, query[0], keys.squeeze(2), physical, pos + 1

    def apply_sparse(self, attn, x, positions, q, k, v, dense, train, infer):
        plan = self._plan(attn, x, positions, train, infer)
        if plan is None:
            return dense
        active, rows, query, keys, physical, lengths = plan
        if infer is not None:
            k, v = attn.k_cache, attn.v_cache
        q, k, v = (t.flatten(0, 1) for t in (q, k, v))
        result = dense.flatten(0, 1).clone()
        for start in range(0, len(active), 16):
            tokens = active[start : start + 16]
            seq = rows[tokens]
            indices, valid = self._select(query[tokens], keys[seq], lengths[tokens])
            indices = physical[seq[:, None], indices.masked_fill(~valid, 0)]
            args = q[tokens], k, v, indices, valid
            if torch.is_grad_enabled():
                out = checkpoint(_selected_attention, *args, use_reentrant=False)
            else:
                out = _selected_attention(*args)
            sparse = lengths[tokens] >= self.budget + self.group
            result[tokens] = torch.where(sparse[:, None, None], out, result[tokens])
        return result.view_as(dense)

"""Qwen4 packed history, native adapter and checkpoint tests."""

import json

import pytest
import torch

from areno.adapters import LoraConfig, initialize_lora
from areno.adapters.config import QWEN35_TARGETS
from areno.engine.parallel.context import TPContext, get_tp_context, set_tp_context
from areno.engine.runtime.metadata import InferMeta, TrainMeta
from areno.models.qwen4.checkpoint import _views, load_weights, save_weights
from areno.models.qwen4.model import Qwen4MoeAdapter
from areno.models.registry import build_model, config_from_hf


@pytest.fixture(autouse=True)
def _isolate_tp_context():
    previous = get_tp_context()
    set_tp_context(TPContext(rank=0, world_size=1, device=torch.device("cpu"), group=None))
    try:
        yield
    finally:
        set_tp_context(previous)


def tiny_text():
    return dict(
        model_type="qwen4_moe_text",
        vocab_size=128,
        dtype="float32",
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        head_dim=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=13,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        eos_token_id=1,
        bos_token_id=1,
        partial_rotary_factor=0.25,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    )


def tiny_model():
    torch.manual_seed(439)
    cfg = Qwen4MoeAdapter().config_from_hf({"model_type": "qwen4_moe", "text_config": tiny_text()})
    model = build_model(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.05)
        table = model.layers[0].ple.ple_embedding
        table.shards = torch.randn(80, 16).chunk(2)
        table.layer_multipliers.copy_(torch.tensor([37, 93, 47]))
        table.ngram_heads_vocab_sizes.copy_(torch.tensor([13, 17, 19, 23]))
        table.ngram_heads_offsets.copy_(torch.tensor([0, 13, 30, 49]))
    return model


def test_qwen4_checkpoint_cpu(tmp_path):
    model = tiny_model()
    save_weights(model, tmp_path, None)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": tiny_text()}))
    config = config_from_hf(tmp_path)
    assert config.model_type == "qwen4_moe"
    restored = build_model(config)
    load_weights(restored, tmp_path)
    expected = dict(_views(model))
    for key, tensor in _views(restored):
        assert torch.equal(tensor, expected.pop(key)), key
    assert not expected
    for got, want in zip(
        model.layers[0].ple.ple_embedding.shards, restored.layers[0].ple.ple_embedding.shards, strict=True
    ):
        assert torch.equal(got, want)
    initialize_lora(restored, LoraConfig(target_modules=QWEN35_TARGETS, rank=4), seed=42)
    assert all(layer.mlp.experts.has_lora() for layer in restored.layers)
    assert any("lora" in name for name, p in restored.named_parameters() if p.requires_grad)


@torch.no_grad()
def test_qwen4_ple_packed_and_reordered_decode_cpu():
    model = tiny_model()
    layer = model.layers[0].ple

    def ple(hidden, ids, train_meta, infer_meta):
        if getattr(infer_meta, "mode", None) == "decode":
            emb = model.prepare_decode_inputs(ids, infer_meta)["ple_inputs"][0]
        else:
            emb = model._lookup(ids, train_meta, infer_meta)[0]
        return layer(hidden, emb, train_meta, infer_meta)

    ids = torch.tensor([[4, 1, 7, 5, 6, 5, 9, 8, 3, 1, 9, 2], [4, 3, 1, 8, 9, 7, 10, 2, 8, 6, 4, 7]])
    hidden = torch.randn(2, 12, 256)
    want = ple(hidden, ids, None, None)
    cu = torch.tensor([0, 12, 24])
    packed = ple(hidden.view(1, 24, -1), ids.view(1, 24), TrainMeta(packed=True, cu_seqlens=cu), None)
    torch.testing.assert_close(packed.view_as(want), want)
    layer.allocate(4)
    order = torch.tensor([2, 0])
    for left, right in [(0, 1), (1, 5), (5, 11)]:
        meta = InferMeta(mode="prefill", recurrent_slots=order, cu_seqlens=torch.arange(3) * (right - left))
        got = ple(hidden[:, left:right].reshape(1, -1, 256), ids[:, left:right].reshape(1, -1), None, meta)
        torch.testing.assert_close(got.view(2, -1, 256), want[:, left:right])
    decode = InferMeta(mode="decode", recurrent_slots=order.flip(0))
    got = ple(hidden.flip(0)[:, 11:], ids.flip(0)[:, 11:], None, decode)
    torch.testing.assert_close(got, want.flip(0)[:, 11:])
    layer.reset(order)
    assert not layer.cache.any()
    assert (layer.ple_embedding.cache == 1).all()


def test_qwen4_ngram_eos_cpu():
    table = tiny_model().layers[0].ple.ple_embedding
    a = table(torch.tensor([[5, 7, 1, 9, 2]]), None, None)
    b = table(torch.tensor([[9, 2]]), None, None)
    assert torch.equal(a[:, 3:], b)


def test_qwen4_mst_cpu(monkeypatch):
    mlp = tiny_model().layers[0].mlp

    # The grouped CUDA kernels have no CPU implementation. Keep the actual
    # router, dispatch and recompute boundaries around dense test projections.
    def routed(x, ids, weights):
        projected = (mlp.experts.gate_up_weight[ids] @ x[:, None, :, None]).squeeze(-1)
        gate, up = projected.chunk(2, -1)
        out = mlp.experts.down_weight[ids] @ (torch.nn.functional.silu(gate) * up).unsqueeze(-1)
        return (out.squeeze(-1) * weights.unsqueeze(-1)).sum(1)

    def shared(x):
        e = mlp.shared_expert
        return (torch.nn.functional.silu(x @ e.gate_proj.weight.T) * (x @ e.up_proj.weight.T)) @ e.down_proj.weight.T

    monkeypatch.setattr(mlp.experts, "forward", routed)
    monkeypatch.setattr(mlp.shared_expert, "forward", shared)
    x = torch.randn(1, 11, 64, requires_grad=True)
    targets = (x, *mlp.parameters())
    ref = mlp(x, None)
    gradients = torch.autograd.grad(ref.square().sum(), targets)
    actual = mlp(x, TrainMeta(mst_chunk_size=4))
    torch.testing.assert_close(actual, ref)
    for grad, want in zip(torch.autograd.grad(actual.square().sum(), targets), gradients, strict=True):
        torch.testing.assert_close(grad, want, atol=1e-6, rtol=1e-4)


def test_qwen4_sparse_group_budget_and_tail_cpu():
    indexer = tiny_model().layers[1].attention.indexer
    # One query at the end of a group, one partway through the next.
    query = torch.ones(2, 2, 16)
    keys = torch.tensor([1.0, 4.0, 2.0, 9.0])[None, :, None].expand(2, -1, 16)
    rows, valid = indexer._select(query, keys, torch.tensor([12, 14]))
    # The fourth key scores highest but its group is still incomplete.
    assert rows[0][valid[0]].sort().values.tolist() == list(range(4, 12))
    assert rows[1][valid[1]].sort().values.tolist() == list(range(4, 14))

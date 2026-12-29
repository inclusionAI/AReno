"""Qwen4 reference and native training checks."""

import pytest
import torch
from safetensors.torch import save_file

from areno.adapters import LoraConfig, initialize_lora
from areno.adapters.config import QWEN35_TARGETS
from areno.adapters.qlora import initialize_qlora
from areno.engine.runtime.metadata import TrainMeta
from areno.models.qwen4.checkpoint import load_weights
from areno.models.qwen4.model import Qwen4MoeAdapter
from areno.models.registry import build_model
from tests.test_qwen4_cpu import tiny_text

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Qwen4 native kernels require CUDA")


@pytest.mark.parametrize("qlora", [False, True])
def test_qwen4_reference_cuda(tmp_path, qlora):
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.manual_seed(49)
    text = dict(
        tiny_text(),
        dtype="bfloat16",
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        head_dim=128,
        indexer_head_dim=64,
        hidden_size=128,
        hc_lowrank=64,
        ple_embed_dim=128,
    )
    ref_config = hf.Qwen4MoeTextConfig(**text)
    ref_config._attn_implementation = "eager"
    ref_config._experts_implementation = "eager"
    ref = hf.Qwen4MoeForCausalLM(ref_config).to(device="cuda", dtype=torch.bfloat16).eval()
    weights = ref.state_dict()
    base = "model.layers.0.ple.ple_embedding.ngram_embedding"
    for i, shard in enumerate(weights.pop(base + ".weight").chunk(2)):
        weights[f"{base}.shard_{i}.weight"] = shard
    save_file(weights, tmp_path / "model.safetensors")
    cfg = Qwen4MoeAdapter().config_from_hf(text)
    model = build_model(cfg).to(device="cuda", dtype=torch.bfloat16)
    load_weights(model, tmp_path)
    ids = torch.tensor([[4, 1, 7, 5, 6, 5, 9, 8, 3, 1, 9, 2]], device="cuda")
    meta = TrainMeta(cu_seqlens=torch.tensor([0, 12], device="cuda", dtype=torch.int32), packed=True, max_seqlen=12)
    with torch.no_grad():
        expected = ref(ids, use_cache=False).logits.float()
        actual = model(ids, train_meta=meta).logits_shard.float()
        similarity = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
        print("HF logits cosine", similarity.mean().item(), "max error", (actual - expected).abs().max().item())
        assert similarity.min() > 0.99
    initialize_lora(model, LoraConfig(rank=8, target_modules=QWEN35_TARGETS, qlora=qlora), seed=44)
    if qlora:
        initialize_qlora(model)
    meta.activation_checkpointing = True
    meta.mst_chunk_size = 5
    result = model(ids, train_meta=meta).logits_shard
    result.float().square().mean().backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients and all(g is not None and g.isfinite().all() for g in gradients)
    assert all(layer.mlp.experts.lora_slots["down_proj"].lora_B.grad.abs().sum() > 0 for layer in model.layers)
    _check_graph(model, ids, result.detach())


@torch.inference_mode()
def _check_graph(model, ids, expected):
    from areno.engine.runtime.decode_graph import DecodeGraph

    device = ids.device
    model.eval()
    model.set_kv_caches(model.allocate_kv_caches(2, 256, device), num_slots=2)
    graph = DecodeGraph(model, 1, 1, 1, 1, device)
    graph.warmup()
    graph.capture()
    table = torch.zeros(1, 1, device=device, dtype=torch.int32)
    slots = torch.zeros(1, device=device, dtype=torch.long)
    outputs = []
    for i, token in enumerate(ids.unbind(1)):
        positions = slots + i
        outputs.append(graph.replay_tensors(token, positions, positions.int(), table, slots).clone())
    torch.testing.assert_close(torch.cat(outputs, dim=1), expected, atol=0, rtol=0)


def test_qwen4_stream_norm_matches_single_token_cuda():
    from areno.models.qwen4.ple import StreamNorm

    torch.manual_seed(635)
    norm = StreamNorm(4 * 2048, 2048, 1e-6).cuda()
    torch.nn.init.normal_(norm.weight)
    x = torch.randn(1, 166, 4 * 2048, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        packed = norm(x)
        decoded = torch.cat([norm(token) for token in x.split(1, dim=1)], dim=1)
        torch.testing.assert_close(decoded, packed, rtol=0, atol=0)

"""CUDA numerical contracts for unfiltered cut selected log-probabilities."""

import pytest
import torch
import torch.nn.functional as F

from areno.accel.cce import cut_logprobs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CCE requires CUDA")


def reference(x, w, labels, cap):
    logits = F.linear(x, w)
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return logits.float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cap", [0.0, 3.0])
@pytest.mark.parametrize("train_weight", [False, True])
def test_cce_outputs_and_all_gradients(dtype, cap, train_weight):
    torch.manual_seed(32)
    # Odd sizes exercise token, vocabulary, and reduction-tail masks.
    x = (torch.randn(35, 65, device="cuda", dtype=dtype) * 0.3).requires_grad_()
    w = (torch.randn(259, 65, device="cuda", dtype=dtype) * 0.2).requires_grad_(train_weight)
    labels = torch.randint(259, (35,), device="cuda")
    labels[:4] = torch.tensor([0, 127, 128, 258], device="cuda")
    upstream = torch.randn(35, device="cuda")
    # Include negative and masked upstream values, as required by policy losses.
    upstream[::3] = 0
    expected = reference(x, w, labels, cap)
    params = (x, w) if train_weight else (x,)
    ref_grads = torch.autograd.grad(expected, params, upstream)
    actual = cut_logprobs(x, w, labels, softcap=cap)
    grads = torch.autograd.grad(actual, params, upstream)
    atol = 2e-5 if dtype == torch.float32 else (8e-3 if dtype == torch.bfloat16 else 1e-3)
    rtol = 2e-4 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 4e-3)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    for grad, ref in zip(grads, ref_grads, strict=True):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("shift", [0.0, 32.0, -32.0])
@pytest.mark.parametrize("target", [0, 128])
@pytest.mark.parametrize("dtype,grad_rtol", [(torch.float32, 1e-4), (torch.bfloat16, 2e-2)])
def test_cce_small_target_residual(shift, target, dtype, grad_rtol):
    # The two largest logits straddle a vocabulary tile boundary. Absolute
    # tolerances alone can hide a percent-level error in this small gradient.
    x = torch.ones(1, 1, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.full((129, 1), shift - 32, device="cuda", dtype=dtype)
    w[127 if target == 128 else 128], w[target] = shift - 12, shift
    w.requires_grad_()
    labels = torch.tensor([target], device="cuda")
    expected = reference(x, w, labels, 0)
    actual = cut_logprobs(x, w, labels)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    dx, dw = torch.autograd.grad(actual.sum(), (x, w))
    ref_dx, ref_dw = torch.autograd.grad(expected.sum(), (x, w))
    for grad, ref in ((dw, ref_dw), (dx, ref_dx)):
        assert (grad.float() - ref.float()).norm() <= grad_rtol * ref.float().norm()


@pytest.mark.parametrize("vocab,target,gap", [(32768, 0, 24), (65536, 8192, 21), (151936, -1, 22)])
def test_cce_wide_fp32_residual(vocab, target, gap):
    # Include ordinary rows in both a replayed block and a separate block.
    x = torch.zeros(33, 64, device="cuda")
    w = torch.zeros(vocab, 64, device="cuda")
    labels = torch.zeros(33, device="cuda", dtype=torch.long)
    x[1, 0], w[target, 0], labels[1] = 1, gap, target % vocab
    x.requires_grad_()
    w.requires_grad_()
    actual = cut_logprobs(x, w, labels)
    expected = reference(x, w, labels, 0.0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    # Isolate the small gradient so larger gradients cannot hide the error.
    grads = torch.autograd.grad(-actual[1] / 64, (x, w))
    refs = torch.autograd.grad(-expected[1] / 64, (x, w))
    for grad, ref in zip(grads, refs):
        assert (grad - ref).norm() <= 1e-4 * ref.norm()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("target_logit", [7.0, 20.0])
def test_cce_high_confidence_target_gradient(dtype, target_logit):
    x = torch.tensor([[1.0]], device="cuda", dtype=dtype, requires_grad=True)
    w = torch.tensor([[target_logit], [0.0]], device="cuda", dtype=dtype, requires_grad=True)
    labels = torch.tensor([0], device="cuda")
    # The upstream weight rounds differently in FP16 and BF16.
    upstream = torch.tensor([1.003], device="cuda", dtype=torch.float32)
    expected = reference(x, w, labels, 0)
    actual = cut_logprobs(x, w, labels)

    expected_grads = torch.autograd.grad(expected, (x, w), upstream)
    actual_grads = torch.autograd.grad(actual, (x, w), upstream)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-3)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-2)


def test_cce_noncontiguous_empty_and_graph():
    torch.manual_seed(42)
    x = torch.randn(64, 8, device="cuda").T.requires_grad_()
    w = torch.randn(64, 257, device="cuda").T.requires_grad_()
    labels = torch.arange(8, device="cuda")
    torch.testing.assert_close(cut_logprobs(x, w, labels), reference(x, w, labels, 0), atol=2e-5, rtol=2e-5)
    empty = cut_logprobs(x[:0], w, labels[:0])
    dx, dw = torch.autograd.grad(empty.sum(), (x, w))
    assert not dx.count_nonzero() and not dw.count_nonzero()
    # Use fresh leaves: previous autograd nodes were created on the default stream.
    x = x.detach().contiguous().requires_grad_()
    w = w.detach().contiguous().requires_grad_()
    # Warm up on a side stream before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            cut_logprobs(x, w, labels).sum().backward()
            x.grad = w.grad = None
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = cut_logprobs(x, w, labels)
        out.sum().backward()
    graph.replay()
    torch.testing.assert_close(out, reference(x, w, labels, 0), atol=2e-5, rtol=2e-5)


def test_cce_large_vocab_ling_fp32_head():
    torch.manual_seed(12)
    x = torch.randn(37, 1536, device="cuda", requires_grad=True)
    w = torch.randn(157184, 1536, device="cuda") * 0.02
    labels = torch.randint(w.shape[0], (37,), device="cuda")
    expected = reference(x, w, labels, 0)
    actual = cut_logprobs(x, w, labels)
    upstream = torch.randn_like(expected)
    (dx_ref,) = torch.autograd.grad(expected, x, upstream)
    (dx,) = torch.autograd.grad(actual, x, upstream)
    print({"logprob_max_abs": (actual - expected).abs().max().item(), "dx_max_abs": (dx - dx_ref).abs().max().item()})
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(dx, dx_ref, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("algo", ["sft", "dpo", "gspo", "grpo", "ppo"])
def test_cce_real_losses_and_adapter_gradients(algo):
    from areno.api.backend.cuda import losses

    torch.manual_seed(19)
    x = torch.randn(12, 64, device="cuda")
    adapter = (torch.randn(64, 64, device="cuda") * 0.02).requires_grad_()
    w = torch.randn(257, 64, device="cuda") * 0.1
    labels = torch.randint(257, (12,), device="cuda")
    hidden = x @ adapter
    expected = reference(hidden, w, labels, 0)
    pack = {
        "packed_response_mask": torch.tensor([0, 0, 1, 1, 0, 1] * 2, device="cuda"),
        "packed_logprobs": expected.detach() + 0.05,
        "packed_ref_logprobs": expected.detach() - 0.1,
        "packed_advantages": torch.tensor([1.0] * 6 + [-0.7] * 6, device="cuda"),
        "packed_seq_ids": torch.tensor([0] * 6 + [1] * 6, device="cuda"),
        "packed_num_sequences": 2,
    }
    fn = getattr(losses, f"{algo}_loss_fn")
    kwargs = {"use_kl_loss": True} if algo == "ppo" else {}
    ref_loss, _ = fn(pack, expected, **kwargs)
    (ref_grad,) = torch.autograd.grad(ref_loss, adapter, retain_graph=True)
    actual = cut_logprobs(hidden, w, labels)
    loss, _ = fn(pack, actual, **kwargs)
    (grad,) = torch.autograd.grad(loss, adapter)
    torch.testing.assert_close(loss, ref_loss, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(grad, ref_grad, atol=2e-5, rtol=2e-4)


def test_cce_qwen_model_deferred_head_parity():
    from areno.adapters import LoraConfig
    from areno.adapters.lora import initialize_lora
    from areno.engine.config import ModelConfig
    from areno.engine.runtime.logprobs import packed_cut_logprobs, packed_next_token_logprobs
    from areno.engine.runtime.metadata import TrainMeta
    from areno.models.qwen3.model import Qwen3ForCausalLM

    torch.manual_seed(71)
    config = ModelConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        dtype=torch.bfloat16,
        attn_backend="native",
    )
    model = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    initialize_lora(model, LoraConfig(rank=8), seed=1)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    tokens = torch.randint(256, (1, 16), device="cuda")
    cu = torch.tensor([0, 7, 16], device="cuda", dtype=torch.int32)
    positions = torch.cat((torch.arange(7), torch.arange(9))).cuda()[None]
    meta = TrainMeta(cu_seqlens=cu, max_seqlen=9, packed=True, activation_checkpointing=True)
    expected_out = model(tokens, position_ids=positions, train_meta=meta)
    expected = packed_next_token_logprobs(expected_out.logits_shard, tokens, cu)
    upstream = torch.linspace(-1, 1, expected.numel(), device="cuda")
    expected_grads = torch.autograd.grad(expected, params, upstream)
    actual_out = model(tokens, position_ids=positions, train_meta=meta, defer_lm_head=True)
    assert actual_out.logits_shard is None
    actual = packed_cut_logprobs(actual_out.hidden_states, tokens, cu, model.lm_head)
    grads = torch.autograd.grad(actual, params, upstream)
    torch.testing.assert_close(actual, expected, atol=8e-3, rtol=2e-2)
    for got, ref in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=8e-3, rtol=2e-2)

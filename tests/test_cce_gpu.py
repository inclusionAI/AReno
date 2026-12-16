"""CCE comparisons against an independent materialized-logits reference."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from areno.accel.cce import linear_selected_logprobs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def relative_l2(actual, expected):
    return (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [(1, 1, 1), (7, 33, 129), (65, 96, 2053), (64, 128, 151936), (4096, 1024, 32768), (4096, 1024, 65536)],
)
@pytest.mark.parametrize("trainable_head", [False, True])
def test_forward_and_gradients(dtype, shape, trainable_head):
    n, h, vocab = shape
    torch.manual_seed(42)
    x = (torch.randn(n, h, device="cuda", dtype=dtype) / h**0.5).requires_grad_()
    weight = torch.randn(vocab, h, device="cuda", dtype=dtype).requires_grad_(trainable_head)
    reference_x = x.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_(trainable_head)
    labels = torch.randint(vocab, (n,), device="cuda")
    labels[0] = vocab - 1
    upstream = torch.randn(n, device="cuda")
    upstream[::3] = 0
    actual = linear_selected_logprobs(x, weight, labels)
    expected = F.linear(reference_x, reference_weight).float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    tolerance = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(-(actual * upstream).sum(), -(expected * upstream).sum(), atol=tolerance, rtol=tolerance)
    actual.backward(upstream)
    expected.backward(upstream)
    limit = 1e-4 if dtype == torch.float32 else 0.02
    assert relative_l2(x.grad, reference_x.grad) <= limit
    if trainable_head:
        assert relative_l2(weight.grad, reference_weight.grad) <= limit
    else:
        assert weight.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("target_logit", [7.0, 20.0])
def test_high_confidence_target_gradients(dtype, target_logit):
    x = torch.ones(3, 1, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.tensor([[target_logit], [0.0]], device="cuda", dtype=dtype, requires_grad=True)
    labels = torch.zeros(3, device="cuda", dtype=torch.long)
    upstream = torch.tensor([1.003, -0.7, 0.0], device="cuda")
    expected = F.linear(x, weight).float().log_softmax(-1)[:, 0]
    actual = linear_selected_logprobs(x, weight, labels)
    expected_grads = torch.autograd.grad(expected, (x, weight), upstream)
    actual_grads = torch.autograd.grad(actual, (x, weight), upstream)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, reference, atol=1e-10, rtol=1e-4 if dtype == torch.float32 else 0.02)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("algorithm", ["sft", "dpo", "grpo", "gspo", "ppo"])
def test_packed_cce_native_losses_and_gradients(dtype, algorithm):
    from areno.api.backend.cuda import losses
    from areno.engine.runtime.logprobs import packed_cce_logprobs

    torch.manual_seed(73)
    hidden = (torch.randn(1, 13, 33, device="cuda", dtype=dtype) / 33**0.5).requires_grad_()
    weight = torch.randn(129, 33, device="cuda", dtype=dtype, requires_grad=True)
    tokens = torch.randint(129, (1, 13), device="cuda")
    cu = torch.tensor([0, 5, 13], device="cuda", dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11], device="cuda")
    mask = torch.tensor([False, True, False, True, False, False, True, True, True, True, True], device="cuda")
    expected = F.linear(hidden[0, positions], weight).float().log_softmax(-1)
    expected = expected.gather(1, tokens[0, positions + 1, None]).squeeze(1)
    actual = packed_cce_logprobs(hidden, tokens, cu, weight)

    def loss_fn(pack, logprobs):
        kwargs = {"use_kl_loss": True} if algorithm == "ppo" else {}
        return getattr(losses, f"{algorithm}_loss_fn")(pack, logprobs, **kwargs)

    pack = {
        "_loss_fn": loss_fn,
        "packed_response_mask": mask,
        "packed_seq_ids": torch.tensor([0] * 4 + [1] * 7, device="cuda"),
        "packed_num_sequences": 2,
        "packed_logprobs": expected.detach() + torch.linspace(-0.4, 0.4, 11, device="cuda"),
        "packed_ref_logprobs": expected.detach() + 0.15,
        "packed_advantages": torch.tensor([1.25] * 4 + [-0.75] * 7, device="cuda"),
    }
    expected_loss, _ = losses.dispatch_loss(pack, expected)
    actual_loss, _ = losses.dispatch_loss(pack, actual)
    expected_grads = torch.autograd.grad(expected_loss, (hidden, weight))
    actual_grads = torch.autograd.grad(actual_loss, (hidden, weight))

    tolerance = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_loss, expected_loss, atol=tolerance, rtol=tolerance)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        assert reference.norm() > 0
        assert relative_l2(grad, reference) <= (1e-4 if dtype == torch.float32 else 0.02)
    active = torch.zeros(13, device="cuda", dtype=torch.bool)
    active[positions[mask]] = True
    assert torch.count_nonzero(actual_grads[0][0, ~active]) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tied_noncontiguous_and_reduction(dtype):
    torch.manual_seed(11)
    weight = torch.randn(257, 64, device="cuda", dtype=dtype).T.contiguous().T.requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    ids = torch.tensor([1, 5, 1, 256], device="cuda")
    labels = torch.tensor([256, 0, 2, 1], device="cuda")
    x = F.embedding(ids, weight) / 8
    reference_x = F.embedding(ids, reference_weight) / 8
    actual = linear_selected_logprobs(x, weight, labels)
    expected = F.linear(reference_x, reference_weight).float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    (-actual.mean()).backward()
    (-expected.mean()).backward()
    tolerance = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert relative_l2(weight.grad, reference_weight.grad) <= (1e-4 if dtype == torch.float32 else 0.02)


@pytest.mark.parametrize("vocab", [32768, 65536])
def test_cce_does_not_materialize_full_logits(vocab):
    class RejectFullLogits(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            tensors = output if isinstance(output, (tuple, list)) else (output,)
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor):
                    assert tensor.shape != (4096, vocab), "CCE materialized full token-by-vocabulary logits"
            return output

    x = torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(vocab, (4096,), device="cuda")
    with RejectFullLogits():
        linear_selected_logprobs(x, weight, labels).sum().backward()


def test_empty_and_frozen_hidden():
    weight = torch.randn(129, 33, device="cuda", requires_grad=True)
    x = torch.empty(0, 33, device="cuda", requires_grad=True)
    linear_selected_logprobs(x, weight, torch.empty(0, device="cuda", dtype=torch.long)).sum().backward()
    assert x.grad.shape == x.shape
    assert torch.count_nonzero(weight.grad) == 0
    weight.grad = None
    x = torch.randn(7, 33, device="cuda")
    labels = torch.arange(7, device="cuda")
    linear_selected_logprobs(x, weight, labels).sum().backward()
    reference_weight = weight.detach().clone().requires_grad_()
    F.linear(x, reference_weight).float().log_softmax(-1).gather(1, labels[:, None]).sum().backward()
    assert relative_l2(weight.grad, reference_weight.grad) <= 1e-4


def test_packed_cce_excludes_sequence_tails():
    from areno.engine.runtime.logprobs import packed_cce_logprobs

    torch.manual_seed(42)
    hidden = torch.randn(1, 7, 33, device="cuda", requires_grad=True)
    weight = torch.randn(129, 33, device="cuda", requires_grad=True)
    tokens = torch.tensor([[1, 128, 2, 8, 5, 9, 3]], device="cuda")
    cu = torch.tensor([0, 3, 4, 7], device="cuda", dtype=torch.int32)
    positions = torch.tensor([0, 1, 4, 5], device="cuda")
    result = packed_cce_logprobs(hidden, tokens, cu, weight)
    expected = F.linear(hidden[0, positions], weight).float().log_softmax(-1)
    expected = expected.gather(1, tokens[0, positions + 1, None]).squeeze(1)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    actual_grads = torch.autograd.grad(result.sum(), (hidden, weight), retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), (hidden, weight))
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        assert relative_l2(actual, reference) <= 1e-4


def test_cce_cuda_graph_capture_and_replay():
    x = torch.randn(33, 64, device="cuda", requires_grad=True)
    weight = torch.randn(257, 64, device="cuda", requires_grad=True)
    labels = torch.arange(33, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            x.grad = weight.grad = None
            linear_selected_logprobs(x, weight, labels).sum().backward()
    torch.cuda.current_stream().wait_stream(stream)
    x.grad = weight.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = linear_selected_logprobs(x, weight, labels)
        result.sum().backward()
    graph.replay()
    torch.cuda.synchronize()
    expected = F.linear(x, weight).float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()


def test_cce_training_dispatch(monkeypatch):
    from areno.engine.layers.vocab import VocabParallelLMHead
    from areno.engine.training import _use_cce

    monkeypatch.setenv("ARENO_CCE", "1")
    worker = SimpleNamespace(
        config=SimpleNamespace(model=SimpleNamespace(model_type="qwen3"), runtime=SimpleNamespace(compile_model=False))
    )
    model = SimpleNamespace(lm_head=VocabParallelLMHead(64, 257, dtype=torch.bfloat16).cuda())
    context = SimpleNamespace(world_size=1)
    packed = {"train_cu_seqlens": object()}
    assert _use_cce(worker, context, packed, model)
    worker.config.runtime.compile_model = True
    with pytest.warns(UserWarning, match="unsupported"):
        assert not _use_cce(worker, context, packed, model)


def test_chunked_scorer_casts_hidden_to_head_dtype():
    from areno.engine.layers.vocab import VocabParallelLMHead
    from areno.engine.runtime.logprobs import packed_next_token_logprobs_from_hidden

    hidden = torch.randn(1, 5, 33, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    head = VocabParallelLMHead(33, 129, dtype=torch.float32).cuda()
    tokens = torch.tensor([1, 128, 2, 8, 5], device="cuda")
    cu = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
    values = packed_next_token_logprobs_from_hidden(hidden, tokens, cu, head, chunk_size=2)
    reference = F.linear(hidden[0, :4].float(), head.weight).float().log_softmax(-1)
    reference = reference.gather(1, tokens[1:, None]).squeeze(1)
    torch.testing.assert_close(values, reference, atol=1e-5, rtol=1e-5)
    values.sum().backward()
    assert hidden.grad.dtype == torch.bfloat16
    assert head.weight.grad.dtype == torch.float32

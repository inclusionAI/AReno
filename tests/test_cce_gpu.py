"""CCE comparisons against an independent materialized-logits reference."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from areno.accel.cce import linear_selected_logprobs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def relative_l2(actual, expected):
    return (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 33, 129), (65, 96, 2053), (64, 128, 151936), (4096, 1024, 32768)])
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

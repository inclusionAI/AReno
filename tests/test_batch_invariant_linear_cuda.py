from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from areno.engine.layers.linear import _areno_linear_forward, batch_invariant_prefill_context

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_bf16_linear_is_invariant_to_row_count_and_matches_linear_reference():
    pytest.importorskip("triton")
    from areno.accel.kernels.batch_invariant_linear import batch_invariant_linear

    generator = torch.Generator(device="cuda").manual_seed(42)
    compact_input = torch.randn((257, 129), device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn((192, 129), device="cuda", dtype=torch.bfloat16, generator=generator)
    bias = torch.randn((192,), device="cuda", dtype=torch.bfloat16, generator=generator)
    full_input = torch.cat((compact_input, compact_input), dim=0)

    with torch.inference_mode():
        compact_output = batch_invariant_linear(compact_input, weight, bias)
        full_output = batch_invariant_linear(full_input, weight, bias)
        reference_output = F.linear(compact_input, weight, bias)

    assert torch.equal(full_output[: compact_input.shape[0]], compact_output)
    torch.testing.assert_close(compact_output, reference_output, rtol=1e-2, atol=1e-2)


def test_prefill_context_dispatches_to_batch_invariant_linear():
    pytest.importorskip("triton")
    from areno.accel.kernels.batch_invariant_linear import batch_invariant_linear

    generator = torch.Generator(device="cuda").manual_seed(43)
    input_tensor = torch.randn((65, 80), device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn((96, 80), device="cuda", dtype=torch.bfloat16, generator=generator)
    bias = torch.randn((96,), device="cuda", dtype=torch.bfloat16, generator=generator)

    with torch.inference_mode():
        expected = batch_invariant_linear(input_tensor, weight, bias)
        with batch_invariant_prefill_context(True):
            actual = _areno_linear_forward(input_tensor, weight, bias)

    assert torch.equal(actual, expected)


def test_large_vocab_output_uses_64_bit_offsets():
    pytest.importorskip("triton")
    from areno.accel.kernels.batch_invariant_linear import batch_invariant_linear

    # The final row starts beyond the signed 32-bit element offset limit.
    rows, output_features = 32769, 65536
    output_bytes = rows * output_features * 2
    if torch.cuda.mem_get_info()[0] < output_bytes + 1024**3:
        pytest.skip("large-output indexing check requires 5 GiB of free CUDA memory")
    input_tensor = torch.ones((rows, 1), device="cuda", dtype=torch.bfloat16)
    input_tensor[-1] = 2
    weight = torch.ones((output_features, 1), device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        output = batch_invariant_linear(input_tensor, weight)

    assert torch.all(output[0] == 1)
    assert torch.all(output[-2] == 1)
    assert torch.all(output[-1] == 2)

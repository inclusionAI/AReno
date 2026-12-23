"""Audit a linear selected-logprob callable against materialized logits (single CUDA GPU)."""

from __future__ import annotations

import argparse
import importlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

Scorer = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def native(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs

    return vocab_parallel_selected_logprobs(F.linear(hidden, weight), labels)


def materialized(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, weight)
    return F.log_softmax(logits.float(), dim=-1).gather(1, labels[:, None]).squeeze(1)


@dataclass
class Case:
    hidden: torch.Tensor
    weight: torch.Tensor
    labels: torch.Tensor
    upstream: torch.Tensor
    embedding_ids: torch.Tensor | None = None

    def evaluate(self, score: Scorer) -> dict[str, torch.Tensor]:
        hidden = self.hidden
        if self.embedding_ids is not None:
            # Rebuild the embedding branch for each VJP so dW includes both uses of the same leaf.
            hidden = hidden + F.embedding(self.embedding_ids, self.weight)
        logp = score(hidden, self.weight, self.labels)
        if logp.shape != self.labels.shape or logp.dtype != torch.float32:
            raise ValueError("Expected one FP32 log probability per label")
        # A masked mean loss alone cannot exercise the signed VJP used by policy objectives.
        inputs = {"dx": self.hidden, "dw": self.weight}
        inputs = {key: tensor for key, tensor in inputs.items() if tensor.requires_grad}
        grads = torch.autograd.grad(logp, tuple(inputs.values()), self.upstream)
        return {"logp": logp.detach(), **dict(zip(inputs, grads, strict=True))}


def random_case(shape: tuple[int, int, int], dtype: torch.dtype, device: str, *, frozen: bool = False) -> Case:
    n, h, v = shape
    x = torch.randn(n, h, device=device, dtype=dtype).requires_grad_()
    w = (torch.randn(v, h, device=device, dtype=dtype) * 0.02).requires_grad_(not frozen)
    labels = torch.randint(v, (n,), device=device)
    labels[0], labels[-1] = 0, v - 1
    upstream = torch.randn(n, device=device)
    upstream[1::5] = 0
    return Case(x, w, labels, upstream)


def tied_case(dtype: torch.dtype, device: str) -> Case:
    case = random_case((33, 65, 257), dtype, device)
    case.embedding_ids = case.labels % 7  # repeated rows must accumulate
    case.weight = case.weight.detach().T.contiguous().T.requires_grad_()
    case.hidden = case.hidden.detach().T.contiguous().T.requires_grad_()
    case.upstream = torch.stack((case.upstream, case.upstream), dim=1)[:, 0]
    return case


def confidence_case(shift: int, dtype: torch.dtype, device: str) -> Case:
    """Exactly representable logits, with target and runner-up on opposite sides of a tile."""
    x = torch.ones(1, 1, device=device, dtype=dtype)
    w = torch.full((129, 1), shift - 32, device=device, dtype=dtype)
    w[127] = shift - 12
    w[128] = shift
    return Case(
        x.requires_grad_(), w.requires_grad_(), torch.tensor([128], device=device), torch.ones(1, device=device)
    )


def compare(case: Case, score: Scorer, *, reference: Scorer = materialized) -> dict:
    ref = case.evaluate(reference)
    actual = case.evaluate(score)
    tol, grad_tol = (1e-5, 1e-4) if case.hidden.dtype == torch.float32 else (1e-2, 0.02)
    mask = case.upstream != 0
    denom = mask.sum().clamp_min(1)
    metrics = {}
    passed = True
    for key in ref:
        a, b = actual[key].float(), ref[key].float()
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(f"Non-finite {key}")
        if key == "logp":
            for name, value, expected in (("logp", a, b), ("loss", -a[mask].sum() / denom, -b[mask].sum() / denom)):
                metrics[name + "_max_abs"] = (value - expected).abs().max().item()
                passed &= torch.allclose(value, expected, atol=tol, rtol=tol)
            metrics["reference_loss"] = (-b[mask].sum() / denom).item()
        else:
            # Zero reference gradients must match exactly. Don't hide small gradients behind an epsilon.
            norm = torch.linalg.vector_norm(b, dtype=torch.float64).item()
            err = torch.linalg.vector_norm(a - b, dtype=torch.float64).item()
            metrics[key + "_abs_l2"] = err
            metrics[key + "_ref_l2"] = norm
            metrics[key + "_rel_l2"] = err / norm if norm else None
            passed &= err <= norm * grad_tol
    return {**metrics, "passed": passed}


def measure(case: Case, score: Scorer) -> dict:
    for _ in range(2):
        case.evaluate(score)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(10):
        start = time.perf_counter()
        case.evaluate(score)
        torch.cuda.synchronize()
        durations.append(1000 * (time.perf_counter() - start))
    peak = torch.cuda.max_memory_allocated()
    return {
        "allocated": peak,
        "reserved": torch.cuda.max_memory_reserved(),
        "extra": peak - resident,
        "ms": durations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiled", metavar="MODULE:FUNCTION", help="Check a tiled scorer instead of the native dense path"
    )
    parser.add_argument("--seed", type=int, default=588)
    args = parser.parse_args()
    score = native
    if args.tiled:
        module, attr = args.tiled.split(":")
        score = getattr(importlib.import_module(module), attr)
    torch.set_float32_matmul_precision("highest")
    print(
        json.dumps(
            {
                "scorer": args.tiled or "native",
                "seed": args.seed,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "cuda": torch.version.cuda,
            }
        ),
        flush=True,
    )
    failed = []
    for dtype in (torch.float32, torch.bfloat16):
        # Reset between suites so candidate imports or warmups cannot affect the next inputs.
        torch.manual_seed(args.seed)
        masked = random_case((32, 64, 128), dtype, "cuda")
        masked.upstream.zero_()
        head_only = random_case((1, 33, 16385), dtype, "cuda")
        head_only.hidden.requires_grad_(False)
        for name, case in [
            ("masked", masked),
            ("head_only", head_only),
            ("odd", random_case((65, 67, 257), dtype, "cuda")),
            ("frozen", random_case((1025, 63, 129), dtype, "cuda", frozen=True)),
            ("tied", tied_case(dtype, "cuda")),
            ("centered", confidence_case(0, dtype, "cuda")),
            ("shifted", confidence_case(32, dtype, "cuda")),
        ]:
            result = compare(case, score)
            print(json.dumps({"case": name, "dtype": str(dtype), **result}), flush=True)
            if not result["passed"]:
                failed.append((name, str(dtype)))
        del case, masked, head_only
        for vocab in (32768, 65536):
            torch.manual_seed(args.seed)
            shape = (4096, 1024, vocab)
            case = random_case(shape, dtype, "cuda")
            result = compare(case, score)
            baseline = measure(case, materialized)
            candidate = measure(case, score)
            # With inputs already resident, even one dense logits buffer would exceed this bound.
            dense_bytes = shape[0] * vocab * case.hidden.element_size()
            if args.tiled:
                result["memory_passed"] = candidate["extra"] < min(dense_bytes, baseline["extra"])
            row = {"case": shape, "dtype": str(dtype), "baseline": baseline, "candidate": candidate, **result}
            print(json.dumps(row), flush=True)
            if not result["passed"] or not result.get("memory_passed", True):
                failed.append((shape, str(dtype)))
            del case
    if failed:
        raise SystemExit(f"Failed checks: {failed}")


if __name__ == "__main__":
    main()

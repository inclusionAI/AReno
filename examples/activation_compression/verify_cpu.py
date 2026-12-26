"""CPU verification tables for adaptive saved-activation compression.

Run from the repository root without a GPU::

    python examples/activation_compression/verify_cpu.py

It prints two markdown tables that can be pasted into a report:

1. Round-trip fidelity and byte accounting of ``quantize``/``dequantize`` for
   BF16/FP16/FP32 tensors at 8/4/2 bits (outlier channels kept exact).
2. Gradient sensitivity calibration on a small MLP: per-seed selected plan,
   calibration and held-out relative L2 gradient error, and the stored/raw
   ratio of saved activations.

These are CPU sanity numbers, not the GPU acceptance measurements described in
``examples/activation_compression/README.md``.
"""

from __future__ import annotations

import argparse
import statistics

import torch
from torch import nn

from areno.engine.runtime import activation_compression as ac


def roundtrip_rows():
    torch.manual_seed(0)
    x = torch.randn(32, 1024, dtype=torch.bfloat16)
    x[:, 7] *= 200.0
    rows = []
    for name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
        tensor = x.to(dtype)
        for bits in (8, 4, 2):
            packed = ac.quantize(tensor, bits)
            rebuilt = ac.dequantize(packed)
            relative = float((rebuilt.float() - tensor.float()).norm() / tensor.float().norm())
            rows.append(
                {
                    "dtype": name,
                    "bits": bits,
                    "rel_l2": relative,
                    "raw": packed.raw_bytes,
                    "stored": packed.stored_bytes,
                    "ratio": packed.stored_bytes / packed.raw_bytes,
                    "codes": packed.codes_bytes,
                    "scales": packed.scale_bytes,
                    "outliers": packed.outlier_bytes,
                    "workspace": packed.workspace_bytes,
                }
            )
    return rows


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
        )

    def forward(self, hidden):
        return self.net(hidden)


def _trial_runner(compressor, model, batch, probe):
    def run(override):
        for parameter in model.parameters():
            parameter.grad = None
        with compressor.capture(model=model, override=override) as state:
            loss = (model(batch) * probe).sum()
        loss.backward()
        grads = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        return grads, state

    return run


def calibration_rows(seeds, budget):
    rows = []
    for seed in range(seeds):
        torch.manual_seed(100 + seed)
        model = _MLP()
        calibration = (torch.randn(512, 128), torch.randn(512, 128))
        holdout = (torch.randn(512, 128), torch.randn(512, 128))
        compressor = ac.ActivationCompressor(error_budget=budget, candidate_bits=(8, 4, 2), min_numel=4096)
        outcome = ac.calibrate_plan(
            compressor,
            _trial_runner(compressor, model, *calibration),
            run_holdout=_trial_runner(compressor, model, *holdout),
        )
        plan = outcome.plan
        compressed = sum(1 for bits in plan.bits if bits != ac.UNCOMPRESSED)
        stored = sum(
            slot.raw_bytes if bits == ac.UNCOMPRESSED else slot.stored[(bits, divisor)]
            for slot, bits, divisor in zip(outcome.sensitivities, plan.bits, plan.outlier_divisors, strict=True)
        )
        raw = sum(slot.raw_bytes for slot in outcome.sensitivities)
        rows.append(
            {
                "seed": seed,
                "slots": len(plan.bits),
                "bits": {bits: plan.bits.count(bits) for bits in (8, 4, 2, 16) if plan.bits.count(bits)},
                "outlier_divisors": {
                    divisor: sum(
                        1
                        for bits, value in zip(plan.bits, plan.outlier_divisors, strict=True)
                        if bits != ac.UNCOMPRESSED and value == divisor
                    )
                    for divisor in sorted(
                        {
                            value
                            for bits, value in zip(plan.bits, plan.outlier_divisors, strict=True)
                            if bits != ac.UNCOMPRESSED
                        }
                    )
                },
                "compressed": compressed,
                "stored_fraction": stored / raw,
                "calibration_error": outcome.calibration_error,
                "validation_error": outcome.validation_error,
                "rounds": outcome.rounds,
            }
        )
    return rows


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--budget", type=float, default=0.01)
    args = parser.parse_args()

    print("## Round-trip fidelity and stored bytes (32x1024 tensor, 1/64 channels kept exact)\n")
    rows = roundtrip_rows()
    print(
        _table(
            [
                "dtype",
                "bits",
                "rel L2",
                "raw B",
                "stored B",
                "stored/raw",
                "codes B",
                "scales B",
                "outliers B",
                "workspace B",
            ],
            [
                (
                    row["dtype"],
                    row["bits"],
                    f"{row['rel_l2']:.4f}",
                    row["raw"],
                    row["stored"],
                    f"{row['ratio']:.3f}",
                    row["codes"],
                    row["scales"],
                    row["outliers"],
                    row["workspace"],
                )
                for row in rows
            ],
        )
    )

    print(f"\n## Adaptive calibration on a tiny MLP ({args.seeds} seeds, budget {args.budget:.0%})\n")
    rows = calibration_rows(args.seeds, args.budget)
    print(
        _table(
            [
                "seed",
                "slots",
                "bit histogram",
                "divisor histogram",
                "compressed",
                "stored/raw",
                "calibration err",
                "held-out err",
                "rounds",
            ],
            [
                (
                    row["seed"],
                    row["slots"],
                    " ".join(f"{bits}b:{count}" for bits, count in row["bits"].items()),
                    " ".join(f"{divisor}:{count}" for divisor, count in row["outlier_divisors"].items()),
                    row["compressed"],
                    f"{row['stored_fraction']:.3f}",
                    f"{row['calibration_error']:.4%}",
                    "n/a" if row["validation_error"] is None else f"{row['validation_error']:.4%}",
                    row["rounds"],
                )
                for row in rows
            ],
        )
    )
    errors = [max(row["calibration_error"], row["validation_error"] or 0.0) for row in rows]
    print(
        f"\nmax calibration/held-out gradient error across seeds: {max(errors):.4%} "
        f"(mean {statistics.mean(errors):.4%}, budget {args.budget:.2%})"
    )


if __name__ == "__main__":
    main()

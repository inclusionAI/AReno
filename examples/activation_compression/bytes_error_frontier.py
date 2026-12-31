"""CPU byte-error frontier for saved-activation compression options.

Sweeps every ``(bits, outlier_divisor)`` option on a heavy-tailed BF16
activation tensor and on a small multi-slot MLP, then prints markdown tables
showing how stored bytes trade against reconstruction / gradient error. It also
compares the legacy fixed 1/64 outlier divisor with the adaptive
``{0, 1/64, 1/32}`` candidate set at the same gradient error budget.

These are CPU diagnostic numbers, not a GPU acceptance run. Run from the
repository root::

    python examples/activation_compression/bytes_error_frontier.py --budget 0.01 --seeds 3
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch
from torch import nn

from areno.engine.runtime import activation_compression as ac


def _label(divisor: int) -> str:
    if divisor == 0:
        return "off"
    return f"1/{divisor}"


def _table(headers: list[str], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def tensor_sweep(divisors: list[int], bits: tuple[int, ...] = (8, 4, 2)) -> list[dict]:
    """Round-trip a heavy-tailed tensor across all ``(bits, divisor)`` options."""

    torch.manual_seed(0)
    x = torch.randn(256, 512, dtype=torch.bfloat16)
    x[:, 3] *= 200.0
    x[:, 77] *= 120.0
    x[:, 250] *= 160.0
    reference_norm = float(x.float().norm())
    rows: list[dict] = []
    for bits in bits:
        for divisor in divisors:
            packed = ac.quantize(x, bits, outlier_divisor=divisor, seed=0)
            rebuilt = ac.dequantize(packed)
            rel_l2 = float((rebuilt.float() - x.float()).norm()) / reference_norm
            rows.append(
                {
                    "bits": bits,
                    "outlier_divisor": divisor,
                    "outlier_label": _label(divisor),
                    "outlier_channels": 0 if packed.outlier_index is None else packed.outlier_index.numel(),
                    "raw_bytes": packed.raw_bytes,
                    "stored_bytes": packed.stored_bytes,
                    "stored_fraction": packed.stored_bytes / packed.raw_bytes,
                    "codes_bytes": packed.codes_bytes,
                    "scale_bytes": packed.scale_bytes,
                    "outlier_bytes": packed.outlier_bytes,
                    "rel_l2": rel_l2,
                }
            )
    return rows


def mark_frontier(rows: list[dict]) -> None:
    """Mark Pareto-optimal rows (lowest stored bytes for a given error)."""

    order = sorted(rows, key=lambda row: (row["stored_bytes"], row["rel_l2"]))
    best_error = float("inf")
    for row in order:
        row["pareto"] = row["rel_l2"] < best_error - 1e-15
        if row["pareto"]:
            best_error = row["rel_l2"]
    for row in rows:
        row.setdefault("pareto", False)


class _HeavyTailMLP(nn.Module):
    """Small MLP whose input has a few deliberately dominant channels."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        scaled = hidden.clone()
        scaled[:, 0] *= 60.0
        scaled[:, 33] *= -45.0
        scaled[:, 97] *= 35.0
        return self.net(scaled)


def _trial_runner(compressor, model, batch, probe):
    def run(override):
        for parameter in model.parameters():
            parameter.grad = None
        with compressor.capture(model=model, override=override) as state:
            loss = (model(batch) * probe).sum()
        loss.backward()
        grads = {
            name: parameter.grad.detach().clone().cpu()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        model.zero_grad(set_to_none=True)
        return grads, state

    return run


def calibration_rows(seeds: int, budget: float, candidate_divisors: tuple[int, ...]) -> list[dict]:
    """Calibrate the MLP with one outlier-divisor candidate set across seeds."""

    rows: list[dict] = []
    for seed in range(seeds):
        torch.manual_seed(100 + seed)
        model = _HeavyTailMLP()
        calibration = (torch.randn(256, 128), torch.randn(256, 128))
        holdout = (torch.randn(256, 128), torch.randn(256, 128))
        compressor = ac.ActivationCompressor(
            error_budget=budget,
            candidate_bits=(8, 4, 2),
            candidate_outlier_divisors=candidate_divisors,
            min_numel=4096,
        )
        outcome = ac.calibrate_plan(
            compressor,
            _trial_runner(compressor, model, *calibration),
            run_holdout=_trial_runner(compressor, model, *holdout),
        )
        plan = outcome.plan
        stored = sum(
            slot.raw_bytes if bits == ac.UNCOMPRESSED else slot.stored[(bits, divisor)]
            for slot, bits, divisor in zip(outcome.sensitivities, plan.bits, plan.outlier_divisors, strict=True)
        )
        raw = sum(slot.raw_bytes for slot in outcome.sensitivities)
        options = sorted(set(zip(plan.bits, plan.outlier_divisors, strict=True)))
        rows.append(
            {
                "seed": seed,
                "slots": len(plan.bits),
                "compressed": sum(1 for bits in plan.bits if bits != ac.UNCOMPRESSED),
                "options": " ".join(f"{bits}b/{_label(divisor)}" for bits, divisor in options),
                "stored_fraction": stored / raw,
                "calibration_error": outcome.calibration_error,
                "validation_error": outcome.validation_error,
                "rounds": outcome.rounds,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--budget", type=float, default=0.01)
    parser.add_argument("--divisors", default="0,64,32", help="comma-separated reciprocal outlier divisors")
    parser.add_argument("--csv", type=Path, default=None, help="optional path for the tensor sweep CSV")
    args = parser.parse_args()
    divisors = sorted({int(part) for part in args.divisors.split(",") if part.strip()}, reverse=True)
    if not divisors or any(divisor < 0 for divisor in divisors):
        parser.error("--divisors must be a non-empty list of non-negative integers")

    print("## Single-tensor byte-error sweep (256x512 BF16, three heavy channels)\n")
    sweep = tensor_sweep(divisors)
    mark_frontier(sweep)
    print(
        _table(
            ["bits", "divisor", "outlier ch", "stored B", "stored/raw", "rel L2", "Pareto"],
            [
                (
                    row["bits"],
                    row["outlier_label"],
                    row["outlier_channels"],
                    row["stored_bytes"],
                    f"{row['stored_fraction']:.3f}",
                    f"{row['rel_l2']:.5f}",
                    "yes" if row["pareto"] else "",
                )
                for row in sweep
            ],
        )
    )
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "bits",
            "outlier_divisor",
            "outlier_label",
            "outlier_channels",
            "stored_bytes",
            "stored_fraction",
            "rel_l2",
            "pareto",
        ]
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sweep)
        print(f"\nwrote {args.csv}")

    adaptive_label = "adaptive {" + ",".join(_label(divisor) for divisor in divisors) + "}"
    configs = (
        ("fixed 1/64", (64,)),
        (adaptive_label, tuple(divisors)),
    )
    print(f"\n## Multi-slot MLP calibration ({args.seeds} seeds, budget {args.budget:.0%})\n")
    summary_rows = []
    raw_rows: list[dict] = []
    for label, candidate_divisors in configs:
        rows = calibration_rows(args.seeds, args.budget, candidate_divisors)
        for row in rows:
            raw_rows.append({"mode": label, **row})
        summary_rows.append(
            (
                label,
                f"{sum(row['slots'] for row in rows) / len(rows):.1f}",
                f"{sum(row['compressed'] for row in rows) / len(rows):.2f}",
                f"{statistics.mean(row['stored_fraction'] for row in rows):.3f}",
                f"{statistics.mean(max(row['calibration_error'], row['validation_error'] or 0.0) for row in rows):.4%}",
                "; ".join(row["options"] for row in rows),
            )
        )
    print(
        _table(
            ["mode", "slots", "compressed avg", "stored/raw avg", "worst grad err avg", "per-seed selected options"],
            summary_rows,
        )
    )
    if args.csv is not None:
        calibration_path = args.csv.with_name(args.csv.stem + "_calibration.csv")
        with calibration_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = [
                "mode",
                "seed",
                "slots",
                "compressed",
                "options",
                "stored_fraction",
                "calibration_error",
                "validation_error",
                "rounds",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(raw_rows)
        print(f"wrote {calibration_path}")


if __name__ == "__main__":
    main()

"""Summarize the fixed 1/64 vs adaptive outlier-divisor GPU ablation.

The script reads only raw run artifacts (``train.log``, ``validation_metrics.jsonl``,
``memory.json``, optional ``plan.json``) from directories named
``s<seed>_<mode>`` and writes ``summary.json``, ``ablation_table.md`` and
``ablation_runs.csv``. It does not recompute trainer metrics.

Example::

    python examples/activation_compression/acceptance/summarize_ablation.py \
        /home/xiekai/areno_runs/ablation \
        --out-dir examples/activation_compression/results/ablation_outlier_2026-12-25
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
from pathlib import Path

CALIB_RE = re.compile(
    r"actc calibrated step=(\d+) slots=(\d+) compressed=(\d+) rounds=(\d+) "
    r"calibration_error=([0-9.]+)% validation_error=(n/a|[0-9.]+)% "
    r"bits=\[([^\]]*)\] outlier_divisors=\[([^\]]*)\]"
)
TRAIN_STATS_RE = re.compile(r"step=(\d+)\s+train_stats=(\{.*\})")
MEASURED_STEPS = set(range(2, 14))


def parse_train_log(path: Path) -> dict:
    calibration = None
    stats: dict[int, dict] = {}
    for line in path.read_text(errors="replace").splitlines():
        match = CALIB_RE.search(line)
        if match:
            bits = [int(part.strip()) for part in match.group(7).split(",") if part.strip()]
            divisors = [int(part.strip()) for part in match.group(8).split(",") if part.strip()]
            calibration = {
                "step": int(match.group(1)),
                "slots": int(match.group(2)),
                "compressed": int(match.group(3)),
                "rounds": int(match.group(4)),
                "calibration_error_pct": float(match.group(5)),
                "validation_error_pct": None if match.group(6) == "n/a" else float(match.group(6)),
                "bits": bits,
                "outlier_divisors": divisors,
            }
            continue
        match = TRAIN_STATS_RE.search(line)
        if match:
            try:
                stats[int(match.group(1))] = ast.literal_eval(match.group(2))
            except (SyntaxError, ValueError):
                continue
    return {"calibration": calibration, "stats": stats}


def read_validation_loss(path: Path) -> float | None:
    if not path.is_file():
        return None
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        return None
    return float(records[-1]["loss"])


def mean_of(entries: list[dict], key: str) -> float | None:
    values = [float(entry[key]) for entry in entries if key in entry]
    return statistics.mean(values) if values else None


def summarize_run(run_dir: Path) -> dict:
    parsed = parse_train_log(run_dir / "train.log")
    measured = parsed["stats"]
    measured_entries = [entry for step, entry in measured.items() if step in MEASURED_STEPS]
    ratios = [float(entry["actc_ratio"]) for entry in measured_entries if "actc_ratio" in entry]
    e2e = [float(entry["step_e2e_time_s"]) for entry in measured_entries if "step_e2e_time_s" in entry]
    stored = mean_of(measured_entries, "actc_stored_bytes")
    raw = mean_of(measured_entries, "actc_raw_bytes")
    memory = json.loads((run_dir / "memory.json").read_text()) if (run_dir / "memory.json").is_file() else {}
    plan_path = run_dir / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else None
    calibration = parsed["calibration"]
    option_counts: dict[str, int] = {}
    if calibration is not None:
        for bits, divisor in zip(calibration["bits"], calibration["outlier_divisors"], strict=True):
            if bits == 16:
                continue
            label = f"{bits}bit/{'off' if divisor == 0 else f'1/{divisor}'}"
            option_counts[label] = option_counts.get(label, 0) + 1
    return {
        "name": run_dir.name,
        "command": memory.get("command"),
        "exit_code": memory.get("exit_code"),
        "wall_time_s": memory.get("wall_time_s"),
        "peak_allocated_bytes": memory.get("max_memory_allocated_bytes"),
        "peak_reserved_bytes": memory.get("max_memory_reserved_bytes"),
        "plan_outlier_divisors": sorted({slot["outlier_divisor"] for slot in plan["slots"] if slot["bits"] != 16})
        if plan
        else None,
        "calibration": calibration,
        "selected_compressed_options": option_counts,
        "measured_steps": len(measured_entries),
        "stored_bytes_mean": stored,
        "raw_bytes_mean": raw,
        "stored_raw_ratio_mean": statistics.mean(ratios) if ratios else None,
        "compressed_slots_mean": mean_of(measured_entries, "actc_slots_compressed"),
        "outlier_bytes_mean": mean_of(measured_entries, "actc_outlier_bytes"),
        "measured_step_e2e_s": statistics.mean(e2e) if e2e else None,
        "step0_train_time_s": measured.get(0, {}).get("step_train_time_s"),
        "final_val_loss": read_validation_loss(run_dir / "metrics" / "validation_metrics.jsonl"),
    }


def aggregate(runs: dict[str, dict]) -> dict:
    result: dict[str, dict] = {}
    for mode in sorted({name.split("_", 1)[1] for name in runs}):
        selected = [run for name, run in runs.items() if name.split("_", 1)[1] == mode]
        val = [run["final_val_loss"] for run in selected if run["final_val_loss"] is not None]
        ratio = [run["stored_raw_ratio_mean"] for run in selected if run["stored_raw_ratio_mean"] is not None]
        e2e = [run["measured_step_e2e_s"] for run in selected if run["measured_step_e2e_s"] is not None]
        wall = [run["wall_time_s"] for run in selected if run["wall_time_s"] is not None]
        result[mode] = {
            "runs": len(selected),
            "final_val_loss_mean": statistics.mean(val) if val else None,
            "stored_raw_ratio_mean": statistics.mean(ratio) if ratio else None,
            "measured_step_e2e_s_mean": statistics.mean(e2e) if e2e else None,
            "wall_time_s_mean": statistics.mean(wall) if wall else None,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="directory containing s<seed>_<mode> run directories")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dirs = sorted(path for path in args.root.iterdir() if path.is_dir() and (path / "train.log").is_file())
    if not run_dirs:
        raise SystemExit(f"no run directories with train.log under {args.root}")
    runs = {path.name: summarize_run(path) for path in run_dirs}
    summary = {
        "root": str(args.root),
        "runs": runs,
        "aggregate": aggregate(runs),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    header = (
        "run,exit,peak_alloc_B,peak_res_B,wall_s,step0_train_s,e2e_s,stored_raw,"
        "compressed_slots,outlier_bytes,final_val_loss,cal_err_pct,val_err_pct,selected_options"
    )
    csv_lines = [header]
    for name, run in runs.items():
        cal = run["calibration"] or {}
        options = " ".join(f"{key}:{count}" for key, count in sorted(run["selected_compressed_options"].items()))
        csv_lines.append(
            ",".join(
                str(value) if value is not None else ""
                for value in (
                    name,
                    run["exit_code"],
                    run["peak_allocated_bytes"],
                    run["peak_reserved_bytes"],
                    run["wall_time_s"],
                    run["step0_train_time_s"],
                    run["measured_step_e2e_s"],
                    run["stored_raw_ratio_mean"],
                    run["compressed_slots_mean"],
                    run["outlier_bytes_mean"],
                    run["final_val_loss"],
                    cal.get("calibration_error_pct"),
                    cal.get("validation_error_pct"),
                    options,
                )
            )
        )
    (args.out_dir / "ablation_runs.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    def fmt(value, digits=4):
        if value is None:
            return "n/a"
        return f"{value:.{digits}f}"

    lines = [
        "| Run | Exit | Wall s | Step-0 train s | Mean step s | Stored/raw | Compressed slots | Outlier B | Final val loss | Cal / held-out grad err | Selected compressed options |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, run in runs.items():
        cal = run["calibration"] or {}
        cal_err = cal.get("calibration_error_pct")
        val_err = cal.get("validation_error_pct")
        grad = "n/a" if cal_err is None else f"{cal_err:.4f}% / {'n/a' if val_err is None else f'{val_err:.4f}%'}"
        options = " ".join(f"{key}:{count}" for key, count in sorted(run["selected_compressed_options"].items()))
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(run["exit_code"]),
                    fmt(run["wall_time_s"], 1),
                    fmt(run["step0_train_time_s"], 1),
                    fmt(run["measured_step_e2e_s"], 3),
                    fmt(run["stored_raw_ratio_mean"], 4),
                    fmt(run["compressed_slots_mean"], 2),
                    fmt(run["outlier_bytes_mean"], 0),
                    fmt(run["final_val_loss"], 6),
                    grad,
                    options,
                ]
            )
            + " |"
        )
    lines += [
        "",
        "| Mode | Seeds | Final val loss mean | Stored/raw mean | Mean step s | Mean wall s |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for mode, agg in summary["aggregate"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    mode,
                    str(agg["runs"]),
                    fmt(agg["final_val_loss_mean"], 6),
                    fmt(agg["stored_raw_ratio_mean"], 4),
                    fmt(agg["measured_step_e2e_s_mean"], 3),
                    fmt(agg["wall_time_s_mean"], 1),
                ]
            )
            + " |"
        )
    (args.out_dir / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

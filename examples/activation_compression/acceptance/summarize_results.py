#!/usr/bin/env python3
"""Summarize the raw baseline GPU acceptance logs under results/baseline_acceptance_2026-12-25.

The script only parses the raw ``train.log`` / ``validation_metrics.jsonl`` /
``memory.json`` files written by the training runs.  It does not recompute any
training metric such as ``train/logp_abs_diff_mean``; those values are read
from the native ``train_stats`` emitted by AReno's trainers.
"""

from __future__ import annotations

import ast
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "baseline_acceptance_2026-12-25"

REWARD_RE = re.compile(r"step=(\d+)\s+metric=reward_mean value=([-+0-9.eE]+)")
CALIB_RE = re.compile(
    r"actc calibrated step=(\d+) slots=(\d+) compressed=(\d+) rounds=(\d+) "
    r"calibration_error=([0-9.]+)% validation_error=([0-9.]+)% bits=\[([^\]]*)\]"
)
TRAIN_STATS_RE = re.compile(r"step=(\d+)\s+train_stats=(\{.*\})")
VALIDATION_RE = re.compile(r"step=(\d+)\s+validation_stats=(\{.*\})")


def parse_train_log(path: Path) -> dict:
    rewards: dict[int, float] = {}
    stats: dict[int, dict] = {}
    calibration: dict | None = None
    validations: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = REWARD_RE.search(line)
        if match:
            rewards[int(match.group(1))] = float(match.group(2))
        match = TRAIN_STATS_RE.search(line)
        if match:
            stats[int(match.group(1))] = ast.literal_eval(match.group(2))
        match = CALIB_RE.search(line)
        if match:
            calibration = {
                "step": int(match.group(1)),
                "slots": int(match.group(2)),
                "compressed": int(match.group(3)),
                "rounds": int(match.group(4)),
                "calibration_error_pct": float(match.group(5)),
                "validation_error_pct": float(match.group(6)),
                "bits": [int(part.strip()) for part in match.group(7).split(",")],
            }
        match = VALIDATION_RE.search(line)
        if match:
            validations.append({"step": int(match.group(1)), **ast.literal_eval(match.group(2))})
    return {
        "rewards": rewards,
        "stats": stats,
        "calibration": calibration,
        "validations": validations,
    }


def read_memory(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "command": data.get("command"),
        "exit_code": data.get("exit_code"),
        "wall_time_s": data.get("wall_time_s"),
        "torch_version": data.get("torch_version"),
        "cuda_version": data.get("cuda_version"),
        "device_name": data.get("device_name"),
        "measurement": data.get("measurement"),
        "peak_allocated_bytes": data.get("max_memory_allocated_bytes"),
        "peak_reserved_bytes": data.get("max_memory_reserved_bytes"),
    }


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def compact_stats(stats: dict[int, dict], steps: list[int]) -> dict:
    selected = [stats[step] for step in steps if step in stats]
    if not selected:
        return {}
    keys = [
        "loss",
        "policy_loss",
        "advantage_mean",
        "rollout_logprobs_mean",
        "train_logprobs_mean",
        "logp_diff_mean",
        "logp_abs_diff_mean",
        "grad_norm",
        "clipped_grad_norm",
        "response_len",
        "ratio_mean",
        "ratio_std",
        "actc_slots",
        "actc_slots_compressed",
        "actc_raw_bytes",
        "actc_stored_bytes",
        "actc_codes_bytes",
        "actc_scale_bytes",
        "actc_outlier_bytes",
        "actc_workspace_bytes",
        "actc_offloaded_bytes",
        "actc_ratio",
        "step_rollout_time_s",
        "step_train_time_s",
        "step_e2e_time_s",
        "policy_train_wall_time_s",
        "sft_loss",
        "sft_logprob_mean",
    ]
    result: dict[str, object] = {}
    for key in keys:
        values = [float(entry[key]) for entry in selected if key in entry]
        if values:
            result[key] = {
                "mean": mean(values),
                "min": min(values),
                "max": max(values),
                "values": values,
            }
    return result


def summarize_gspo_run(run_dir: Path, *, warmup_steps: int = 2) -> dict:
    parsed = parse_train_log(run_dir / "train.log")
    stats = parsed["stats"]
    all_steps = sorted(stats)
    measured_steps = [step for step in all_steps if step >= warmup_steps]
    measured_rewards = [parsed["rewards"][step] for step in measured_steps if step in parsed["rewards"]]
    tail_steps = measured_steps[-4:]
    tail_rewards = [parsed["rewards"][step] for step in tail_steps if step in parsed["rewards"]]
    logp_abs = [stats[step]["logp_abs_diff_mean"] for step in all_steps if "logp_abs_diff_mean" in stats[step]]
    e2e = [stats[step]["step_e2e_time_s"] for step in measured_steps if "step_e2e_time_s" in stats[step]]
    return {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "memory": read_memory(run_dir / "memory.json"),
        "calibration": parsed["calibration"],
        "n_steps": len(all_steps),
        "measured_steps": measured_steps,
        "reward_mean_by_step": parsed["rewards"],
        "reward_mean_measured": mean(measured_rewards),
        "reward_tail4_steps": tail_steps,
        "reward_mean_tail4": mean(tail_rewards),
        "native_train_logp_abs_diff_mean": {
            "values": logp_abs,
            "mean": mean(logp_abs),
            "max": max(logp_abs) if logp_abs else None,
            "all_zero": all(value == 0.0 for value in logp_abs),
        },
        "measured_step_e2e_s": {
            "mean": mean(e2e),
            "median": statistics.median(e2e) if e2e else None,
            "min": min(e2e) if e2e else None,
            "max": max(e2e) if e2e else None,
        },
        "step0_train_time_s": stats.get(0, {}).get("step_train_time_s"),
        "stats_all_steps": compact_stats(stats, all_steps),
        "stats_measured_steps": compact_stats(stats, measured_steps),
    }


def summarize_sft_run(run_dir: Path, *, warmup_steps: int = 2) -> dict:
    parsed = parse_train_log(run_dir / "train.log")
    stats = parsed["stats"]
    all_steps = sorted(stats)
    measured_steps = [step for step in all_steps if step >= warmup_steps] or all_steps
    metrics_path = run_dir / "metrics" / "validation_metrics.jsonl"
    validations = (
        [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if metrics_path.exists()
        else parsed["validations"]
    )
    final_val = validations[-1]["loss"] if validations else None
    e2e = [stats[step]["step_e2e_time_s"] for step in measured_steps if "step_e2e_time_s" in stats[step]]
    return {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "memory": read_memory(run_dir / "memory.json"),
        "calibration": parsed["calibration"],
        "n_steps": len(all_steps),
        "measured_steps": measured_steps,
        "validations": validations,
        "final_val_loss": final_val,
        "measured_step_e2e_s": {
            "mean": mean(e2e),
            "median": statistics.median(e2e) if e2e else None,
            "min": min(e2e) if e2e else None,
            "max": max(e2e) if e2e else None,
        },
        "step0_train_time_s": stats.get(0, {}).get("step_train_time_s"),
        "stats_all_steps": compact_stats(stats, all_steps),
        "stats_measured_steps": compact_stats(stats, measured_steps),
    }


def main() -> None:
    summary: dict[str, object] = {"root": str(ROOT)}

    summary["gspo"] = {
        f"s{seed}_{mode}": summarize_gspo_run(ROOT / "gspo" / f"s{seed}_{mode}")
        for seed in range(3)
        for mode in ("none", "adaptive")
    }
    summary["gspo_resume"] = {
        f"s0_{mode}": summarize_gspo_run(ROOT / "save_resume" / "gspo_resume" / f"s0_{mode}", warmup_steps=0)
        for mode in ("none", "adaptive")
    }
    summary["sft_quality"] = {
        f"s{seed}_{mode}": summarize_sft_run(ROOT / "sft" / "quality" / f"s{seed}_{mode}")
        for seed in range(3)
        for mode in ("none", "adaptive")
    }
    summary["sft_resume"] = {
        name: summarize_sft_run(ROOT / "save_resume" / "sft_resume" / name)
        for name in ("none_src", "none_resume", "adaptive_src", "adaptive_resume")
    }

    out_path = ROOT / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")

    curve_lines = [
        "run,step,reward_mean,logp_abs_diff_mean,step_train_time_s,step_e2e_time_s,actc_slots_compressed,actc_ratio"
    ]
    for name in summary["gspo"]:
        run_dir = ROOT / "gspo" / name
        parsed = parse_train_log(run_dir / "train.log")
        for step in sorted(parsed["stats"]):
            entry = parsed["stats"][step]
            curve_lines.append(
                ",".join(
                    str(value)
                    for value in (
                        name,
                        step,
                        parsed["rewards"].get(step, ""),
                        entry.get("logp_abs_diff_mean", ""),
                        entry.get("step_train_time_s", ""),
                        entry.get("step_e2e_time_s", ""),
                        int(entry.get("actc_slots_compressed", 0)),
                        entry.get("actc_ratio", ""),
                    )
                )
            )
    curve_path = ROOT / "gspo_reward_curves.csv"
    curve_path.write_text("\n".join(curve_lines) + "\n", encoding="utf-8")
    print(f"wrote {curve_path}")

    print("\nGSPO (steps 2-13 measured; reward_mean, step ms, peak alloc/reserved, stored/raw):")
    for name, run in summary["gspo"].items():
        ratio = run["stats_measured_steps"].get("actc_ratio", {}).get("mean")
        e2e = run["measured_step_e2e_s"]["mean"]
        mem = run["memory"]
        print(
            f"{name:14s} reward={run['reward_mean_measured']:.6f} "
            f"tail4={run['reward_mean_tail4']:.6f} "
            f"logp_abs_mean={run['native_train_logp_abs_diff_mean']['mean']:.6g} "
            f"max={run['native_train_logp_abs_diff_mean']['max']:.6g} "
            f"e2e={e2e:.3f}s ratio={ratio if ratio is not None else 'n/a'} "
            f"peak_alloc={mem['peak_allocated_bytes']} peak_res={mem['peak_reserved_bytes']}"
        )

    print("\nSFT quality (steps 2-13 measured; final val loss, step ms, peak alloc/reserved, stored/raw):")
    for name, run in summary["sft_quality"].items():
        ratio = run["stats_measured_steps"].get("actc_ratio", {}).get("mean")
        mem = run["memory"]
        print(
            f"{name:14s} val={run['final_val_loss']:.6f} e2e={run['measured_step_e2e_s']['mean']:.3f}s "
            f"ratio={ratio if ratio is not None else 'n/a'} "
            f"peak_alloc={mem['peak_allocated_bytes']} peak_res={mem['peak_reserved_bytes']}"
        )

    print("\nSave/resume:")
    for name, run in summary["gspo_resume"].items():
        print(
            f"gspo_resume/{name:12s} reward={run['reward_mean_measured']:.6f} "
            f"logp_abs_max={run['native_train_logp_abs_diff_mean']['max']:.6g} "
            f"ratio={run['stats_measured_steps'].get('actc_ratio', {}).get('mean')} "
            f"calibrated={run['calibration'] is not None}"
        )
    for name, run in summary["sft_resume"].items():
        print(
            f"sft_resume/{name:16s} val={run['final_val_loss']:.6f} "
            f"ratio={run['stats_measured_steps'].get('actc_ratio', {}).get('mean')} "
            f"calibrated={run['calibration'] is not None}"
        )


if __name__ == "__main__":
    main()

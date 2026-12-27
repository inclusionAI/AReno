"""Check paired BF16 and adaptive SFT logs for AReno #591 using the standard library."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path
from statistics import fmean, median

WARMUP = 2
MAX_ERROR = 0.01
COMPONENTS = ("packed", "scale", "outlier", "kept")
POLICY = ("bits", "error_budget", "calibration_interval", "check_interval")


def number(row: dict, key: str, *, positive: bool = False) -> float:
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"step {row.get('step', '?')}, missing or invalid {key}={value!r}")
    return value


def index_runs(paths: list[Path], mode: str) -> dict[int, tuple[Path, dict]]:
    runs = {}
    for path in paths:
        manifest = path / "run.json"
        if manifest.is_file():
            meta = json.loads(manifest.read_text())
        else:
            meta = json.loads((path.parent / "runs.json").read_text())[path.name]
        args = meta["args"]
        seed = args["seed"]
        if type(seed) is not int or seed in runs:
            raise ValueError(f"{path} has invalid or duplicate seed {seed}")
        if args["compression"] != mode or args.get("resume_from") or args.get("resume_step"):
            raise ValueError(f"{path} must be a fresh {mode} run")
        if meta["areno_dirty"] is not False or "bfloat16" not in str(meta["dtype"]).lower():
            raise ValueError(f"{path} requires a clean BF16 run")
        for key in ("areno_commit", "areno_tree"):
            if not re.fullmatch("[0-9a-f]{40}", str(meta.get(key))):
                raise ValueError(f"{path} lacks a valid {key}")
        weights = meta["model_files_sha256"]
        if (
            not isinstance(weights, dict)
            or not weights
            or not all(re.fullmatch("[0-9a-f]{64}", str(d)) for d in weights.values())
        ):
            raise ValueError(f"{path} lacks model_files_sha256")
        if not re.fullmatch("[0-9a-f]{64}", str(meta.get("dataset_sha256"))):
            raise ValueError(f"{path} lacks dataset_sha256")
        for key in ("gpu", "cuda", "torch", "python", "transformers"):
            if not meta.get(key) or meta[key] == "unknown":
                raise ValueError(f"{path} lacks {key}")
        runs[seed] = path, meta
    return runs


def workload(meta: dict) -> dict:
    # Paths and checkpoint writes are outside the timed Trainer.train call.
    varying = {"output", "save_at", "seed", "compression", *POLICY}
    args = meta["args"]
    for key in ("steps", "split_seed", "val_rows", "batch_size", "mini_bs", "max_prompt_tokens", "max_new_tokens"):
        if type(args.get(key)) is not int or args[key] < 0:
            raise ValueError(f"missing or invalid workload field {key}")
    if type(args.get("no_activation_checkpointing")) is not bool:
        raise ValueError("missing or invalid no_activation_checkpointing")
    return {**{k: v for k, v in meta.items() if k != "args"}, **{k: v for k, v in args.items() if k not in varying}}


def read_run(path: Path, steps: int, quality: bool) -> tuple[list[dict], dict, str | None]:
    log = path / "metrics.jsonl"
    with log.open() if log.is_file() else gzip.open(path / "metrics.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    train = [r for r in rows if r["kind"] == "train"]
    if len(train) != steps or any(type(r["step"]) is not int or r["step"] != i for i, r in enumerate(train, 1)):
        raise ValueError(f"{path} expected consecutive training steps 1..{steps}")
    for row in train:
        number(row, "sft_target_tokens", positive=True)
    measured = train[WARMUP:]
    times = [number(r, "step_train_time_s", positive=True) for r in measured]
    result = {
        "median_step_s": median(times),
        "target_tokens_s": sum(r["sft_target_tokens"] for r in measured) / sum(times),
    }
    for pool in ("allocated", "reserved"):
        result[f"peak_{pool}_bytes"] = max(
            number(r, f"{phase}_peak_{pool}_bytes", positive=True) for r in measured for phase in ("train", "optimizer")
        )
    final = [r for r in rows if r["step"] == steps]
    if quality:
        evaluations = [r for r in final if r["kind"] == "eval"]
        if len(evaluations) != 1:
            raise ValueError(f"{path} expected one final evaluation at step {steps}")
        for key in ("val_tokens", "val_loss"):
            result[key] = number(evaluations[0], key, positive=True)
    saves = [r["path"] for r in final if r["kind"] == "save"]
    return train, result, saves[0] if len(saves) == 1 else None


def compression(rows: list[dict], args: dict, failures: list[str]) -> dict:
    budget = min(MAX_ERROR, number(args, "error_budget", positive=True))
    interval = args.get("check_interval", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid check_interval")
    events = []
    fallback = False
    for row in rows:
        step = row["step"]
        check = None
        if (interval and step > 1 and (step - 1) % interval == 0) or "actc_check_error" in row:
            check = number(row, "actc_check_error")
        # An over-budget check measures the OLD plan. Require a replacement on this step.
        selection = (
            "actc_calibration_error" in row or "actc_held_out_error" in row or "actc_uncompressed_fallback" in row
        )
        if step == 1 or (check is not None and check > budget) or selection:
            flag = number(row, "actc_uncompressed_fallback")
            if flag not in (0, 1):
                raise ValueError(f"step {step}, invalid fallback flag")
            fallback = bool(flag)
            calibration = number(row, "actc_calibration_error")
            held_out = None
            if not fallback:
                held_out = number(row, "actc_held_out_error")
                if max(calibration, held_out) > budget:
                    failures.append(f"step {step}, selected plan exceeds {budget:g}")
            events.append(
                {
                    "step": step,
                    "old_plan_error": check,
                    "calibration": calibration,
                    "held_out": held_out,
                    "fallback": fallback,
                }
            )
        if number(row, "actc_plan_misses"):
            failures.append(f"step {step}, plan miss")
        saved = number(row, "actc_saved_bytes", positive=True)
        stored = number(row, "actc_stored_bytes", positive=True)
        parts = {k: number(row, f"actc_{k}_bytes") for k in COMPONENTS}
        workspace = number(row, "actc_workspace_bytes")
        # These counters are means over microbatches and can have fractional bytes.
        if not math.isclose(sum(parts.values()), stored, rel_tol=1e-12):
            raise ValueError(f"step {step}, stored bytes disagree with components")
        if fallback and (parts["kept"] != saved or stored != saved or workspace):
            raise ValueError(f"step {step}, fallback still compresses activations")
        if not fallback and (not parts["packed"] or not parts["scale"] or not workspace or parts["kept"] >= saved):
            raise ValueError(f"step {step}, missing compression storage or workspace")
    measured = rows[WARMUP:]
    storage = {key: fmean(row[f"actc_{key}_bytes"] for row in measured) for key in (*COMPONENTS, "saved", "stored")}
    if storage["stored"] >= storage["saved"]:
        failures.append("no saved-activation byte reduction")
    return {
        "plans": events,
        "mean_bytes": storage,
        "max_workspace_bytes": max(r["actc_workspace_bytes"] for r in measured),
    }


def check_probe(path: Path, budget: float, checkpoints: dict[str, int], results: dict) -> None:
    """Join a held-out report to the actual save event and recompute its verdict."""
    probe = json.loads(path.read_text())
    seed = checkpoints.get(probe["ckpt"])
    if seed is None or probe["plan"] != "saved" or probe["error_budget"] != budget:
        raise ValueError(f"{path} must match a final saved plan and its budget")
    rows = probe["batches"]
    if results[seed]["final_probe"] is not None or not rows or any(r["batch"] != i for i, r in enumerate(rows)):
        raise ValueError(f"{path} has missing or duplicate probe data")
    errors = [number(r, "relative_error") for r in rows]
    misses = [number(r, "plan_misses") for r in rows]
    failed = [i for i, error in enumerate(errors) if error > min(MAX_ERROR, budget) or misses[i]]
    results[seed]["final_probe"] = {"relative_errors": errors, "failed_batches": failed}
    if failed:
        results[seed]["failures"].append(f"final saved plan failed batches {failed}")


def audit(baseline: list[Path], adaptive: list[Path], probes: list[Path]) -> dict:
    base = index_runs(baseline, "none")
    candidates = index_runs(adaptive, "adaptive")
    if not base or base.keys() != candidates.keys():
        raise ValueError("baseline and adaptive seed sets must match")
    first = min(base)
    reference = workload(base[first][1])
    quality = reference["val_rows"] > 0
    steps = reference["steps"]
    if steps < WARMUP + 10 or (quality and len(base) < 3):
        raise ValueError("need 2 warm-up + 10 measured steps and at least 3 seeds for validation loss")
    results = {}
    checkpoints = {}
    policy = {k: candidates[first][1]["args"].get(k) for k in POLICY}
    val_tokens = None
    for seed in sorted(base):
        for path, meta in (base[seed], candidates[seed]):
            actual = workload(meta)
            diff = sorted(
                k
                for k in actual.keys() | reference.keys()
                if k not in actual or k not in reference or actual[k] != reference[k]
            )
            if diff:
                raise ValueError(f"{path} differs on {', '.join(diff)}")
        args = candidates[seed][1]["args"]
        if any(args.get(k) != policy[k] for k in POLICY):
            raise ValueError(f"seed {seed} differs in compression settings")
        failures = []
        try:
            exact, before, _ = read_run(base[seed][0], steps, quality)
            compressed, after, saved = read_run(candidates[seed][0], steps, quality)
            for left, right in zip(exact, compressed, strict=True):
                if left["sft_target_tokens"] != right["sft_target_tokens"]:
                    raise ValueError(f"step {left['step']}, target token counts differ")
                if "actc_stored_bytes" in left:
                    raise ValueError("baseline includes compression metrics")
            if quality:
                val_tokens = val_tokens or before["val_tokens"]
                if before["val_tokens"] != val_tokens or after["val_tokens"] != val_tokens:
                    raise ValueError("validation token counts differ")
            after.update(compression(compressed, args, failures))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"seed {seed}, {exc}") from exc
        if saved:
            if saved in checkpoints:
                raise ValueError(f"ambiguous checkpoint {saved}")
            checkpoints[saved] = seed
        results[seed] = {"bf16": before, "adaptive": after, "final_probe": None, "failures": failures}

    for path in probes:
        check_probe(path, policy["error_budget"], checkpoints, results)
    report = {
        "warmup": WARMUP,
        "measured_steps": steps - WARMUP,
        "workload": reference,
        "policy": policy,
        "seeds": results,
        "passed": not any(item["failures"] for item in results.values()),
    }
    if quality:
        losses = {arm: fmean(item[arm]["val_loss"] for item in results.values()) for arm in ("bf16", "adaptive")}
        report["mean_val_loss"] = losses
        report["relative_loss_change"] = losses["adaptive"] / losses["bf16"] - 1
        report["loss_within_budget"] = losses["adaptive"] <= 1.02 * losses["bf16"]
        report["passed"] &= report["loss_within_budget"]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True, help="BF16 run directories")
    parser.add_argument("--adaptive", type=Path, nargs="+", required=True, help="adaptive run directories")
    parser.add_argument(
        "--probe", type=Path, action="append", default=[], help="final gradient_error.py JSON, repeat per seed"
    )
    args = parser.parse_args()
    try:
        report = audit(args.baseline, args.adaptive, args.probe)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

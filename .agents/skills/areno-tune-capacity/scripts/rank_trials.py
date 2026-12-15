"""Compare steady-state step times of successful equal-work AReno rollout trials."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def measure(path: Path, warmup: int) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    times = events.Scalars("train/step_e2e_time_s")
    samples = events.Scalars("rollout/num_sequences")
    steps = [row.step for row in times]
    if steps != [row.step for row in samples] or any(b != a + 1 for a, b in zip(steps, steps[1:])):
        raise ValueError(f"{path}: incomplete, overlapping or misaligned steps")
    if len(times) < warmup + 2:
        raise ValueError(f"{path}: need at least two post-warmup steps")
    if any(not math.isfinite(row.value) or row.value <= 0 for row in times + samples):
        raise ValueError(f"{path}: invalid timing or sequence count")
    if any(row.value != samples[0].value for row in samples):
        raise ValueError(f"{path}: variable batch size or dropped samples")
    seconds = [row.value for row in times[warmup:]]
    median = statistics.median(seconds)
    return {
        "metrics_dir": str(path),
        "steps": steps[warmup:],
        "sequences_per_step": samples[0].value,
        "seconds": seconds,
        "median_seconds": median,
        "sequences_per_second": samples[0].value / statistics.fmean(seconds),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.metrics]
    if args.warmup < 1 or len(set(paths)) < 2 or len(set(paths)) != len(paths):
        parser.error("provide distinct directories for at least two trials and exclude warmup")
    try:
        trials = [measure(path, args.warmup) for path in paths]
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    if len({(tuple(t["steps"]), t["sequences_per_step"]) for t in trials}) != 1:
        parser.error("trial step windows or sample counts differ")
    trials.sort(key=lambda t: t["median_seconds"])
    print(json.dumps({"warmup": args.warmup, "ranked_by_median_seconds": trials}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

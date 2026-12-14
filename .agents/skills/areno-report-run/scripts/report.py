"""Plot one AReno TensorBoard run and optionally resolve its live Dashboard job."""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

DEFAULTS = (
    "rollout/rewards_mean",
    "rollout/accuracy",
    "train/loss",
    "train/policy_loss",
    "train/grad_norm",
    "train/logp_abs_diff_mean",
    "train/step_e2e_time_s",
    "time/rollout",
    "time/train",
    "validation/loss",
)


def dashboard_link(base: str, directory: Path) -> str:
    base = base.rstrip("/")

    def get(path: str) -> dict:
        with urlopen(base + path, timeout=5) as response:
            return json.load(response)

    def matches(job: dict) -> bool:
        path = job.get("metrics_dir")
        if not path or job.get("kind") != "train":
            return False
        if not Path(path).is_absolute() and not job.get("cwd"):
            return False
        return (Path(job.get("cwd") or ".") / path).resolve() == directory.resolve()

    jobs = [job for job in get("/api/jobs")["jobs"] if matches(job)]
    if len(jobs) != 1:
        raise ValueError(f"expected one training job for this metrics directory, found {len(jobs)}")
    job_id = jobs[0]["id"]
    detail = get("/api/jobs/" + quote(job_id, safe=""))["job"]
    if detail["id"] != job_id or not matches(detail):
        raise ValueError("job detail does not match the run")
    link = base + "/?" + urlencode({"job": job_id})
    with urlopen(link, timeout=5) as response:
        if response.headers.get_content_type() != "text/html":
            raise ValueError("dashboard UI unavailable")
    return link


def chart(series: dict[str, list[tuple[int, float]]]) -> str:
    height = 66 + 224 * ((len(series) + 1) // 2)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">',
        '<rect width="100%" height="100%" fill="#f1f5f9"/>',
        '<g font-family="system-ui,sans-serif" fill="#183450" font-size="13">',
        '<text x="24" y="37" font-weight="bold" font-size="21">AReno  /  Training metrics</text>',
        '<text x="974" y="36" text-anchor="end">Raw scalars by trainer step</text>',
    ]
    for i, (tag, rows) in enumerate(series.items()):
        steps, values = zip(*rows, strict=True)
        lo, hi = min(values), max(values)
        coords = []
        for step, val in rows:
            x = 85 + 365 * (step - steps[0]) / max(1, steps[-1] - steps[0])
            y = 116 if hi == lo else 56 + 120 * (hi - val) / (hi - lo)
            coords.append(f"{x:.2f},{y:.2f}")
        svg.extend(
            [
                f'<g transform="translate({20 + 485 * (i % 2)} {56 + 224 * (i // 2)})">',
                '<rect width="474" height="212" rx="12" fill="white"/>',
                f'<text x="16" y="27" font-weight="bold" font-size="15">{escape(tag)}</text>',
                f'<text x="454" y="27" text-anchor="end">last {values[-1]:.5g}</text>',
                '<path d="M85 56H450 M85 116H450 M85 176H450" stroke="#dce6ec"/>',
                f'<text x="75" y="60" text-anchor="end">{hi:.4g}</text>' if hi != lo else "",
                f'<text x="75" y="{180 if hi != lo else 120}" text-anchor="end">{lo:.4g}</text>',
                f'<text x="85" y="199">{steps[0]}</text>',
                f'<text x="450" y="199" text-anchor="end">{steps[-1]}</text>' if len(rows) > 1 else "",
                f'<polyline fill="none" stroke="#007e83" stroke-width="2" points="{" ".join(coords)}"/>',
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="#007e83"/></g>',
            ]
        )
    return "".join(svg) + "</g></svg>\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", action="append", help="Exact scalar name, repeat to plot several")
    parser.add_argument("--dashboard", help="Dashboard base URL visible from this machine")
    args = parser.parse_args()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(args.metrics), size_guidance={"scalars": 0}).Reload()
    keys = sorted(events.Tags()["scalars"])
    tags = args.tag or [tag for tag in DEFAULTS if tag in keys] or keys[:8]
    if not tags or set(tags) - set(keys):
        parser.error(f"no data or unknown tag, available scalars: {keys}")
    series = {}
    for tag in tags:
        rows = [(event.step, event.value) for event in events.Scalars(tag)]
        if not rows or any(not math.isfinite(v) for _, v in rows):
            parser.error(f"{tag} contains missing or non-finite values")
        if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
            parser.error(f"{tag} has overlapping steps, isolate one attempt")
        series[tag] = rows
    result = {
        "metrics_dir": str(args.metrics.resolve()),
        "available": keys,
        "series": {tag: {"count": len(rows), "first": rows[0], "last": rows[-1]} for tag, rows in series.items()},
        "dashboard_url": None,
    }
    if args.dashboard:
        try:
            result["dashboard_url"] = dashboard_link(args.dashboard, args.metrics)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result["dashboard_error"] = str(exc)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.svg").write_text(chart(series), encoding="utf-8")
    summary = json.dumps(result, indent=2)
    (args.output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 1 if "dashboard_error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())

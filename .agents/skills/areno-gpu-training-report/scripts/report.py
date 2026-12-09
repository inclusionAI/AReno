#!/usr/bin/env python3
"""Capture AReno Dashboard charts and build a portable Jupyter notebook."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import shlex
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit

METRICS = (
    ("grad-norm", "Gradient norm", ("train/grad_norm", "grad_norm")),
    ("reward-mean", "Mean reward", ("rollout/rewards_mean", "reward_mean")),
    ("rollout-logprobs", "Rollout logprobs", ("train/rollout_logprobs_mean", "rollout/logprobs_mean")),
    ("train-logprobs", "Training logprobs", ("train/train_logprobs_mean",)),
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
NOTEBOOK_TEMPLATE = Path(__file__).resolve().parents[1] / "assets" / "report-template.ipynb"


def read_json(path: Path, *, optional: bool = False) -> dict:
    if optional and not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def capture_dashboard(output: Path, url: str, job_id: str, channel: str | None) -> dict:
    from playwright.sync_api import Error, expect, sync_playwright

    base = url.rstrip("/")
    endpoint = f"{base}/api/jobs/{quote(job_id, safe='')}"
    index: dict = {"job_id": job_id, "charts": {}}
    with sync_playwright() as driver:
        with driver.chromium.launch(channel=channel) as browser:
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
            page.set_default_timeout(12_000)
            job = page.request.get(endpoint, timeout=12_000)
            if not job.ok or job.json().get("job", {}).get("id") != job_id:
                raise RuntimeError(f"Dashboard could not verify job {job_id} (HTTP {job.status})")
            metrics = page.request.get(f"{endpoint}/metrics", timeout=12_000)
            if not metrics.ok:
                raise RuntimeError(f"Dashboard metric list returned HTTP {metrics.status}")
            available = {item["name"] for item in metrics.json()["metrics"]}
            page.goto(f"{base}/?{urlencode({'job': job_id})}", wait_until="domcontentloaded", timeout=15_000)
            chart = page.locator(".jobFullDetailPage .chart").filter(
                has=page.get_by_text("TensorBoard scalars", exact=True)
            )
            for key, _, tags in METRICS:
                tag = next((candidate for candidate in tags if candidate in available), None)
                if tag is None:
                    index["charts"][key] = {"reason": "The Dashboard has no matching scalar for this job."}
                    continue
                try:
                    filename = f"{key}.png"
                    picker = chart.locator("select")
                    option = picker.locator("option").filter(has_text=re.compile(rf"^{re.escape(tag)}$"))
                    expect(option).to_be_attached(timeout=12_000)
                    if picker.input_value() != tag:
                        with page.expect_response(
                            lambda response: response.ok
                            and urlsplit(response.url).path == f"{urlsplit(endpoint).path}/metric"
                            and parse_qs(urlsplit(response.url).query).get("name") == [tag]
                        ):
                            picker.select_option(tag)
                    slider = chart.locator('input[type="range"]')
                    slider.press("Home")
                    expect(slider).to_have_value("0")
                    plotted = chart.locator(".plotFooter").get_by_text(
                        re.compile(rf"^{re.escape(tag)} · [1-9]\d* points")
                    )
                    plotted.wait_for(state="visible")
                    chart.locator("svg.metricPlot:has(polyline.rawLine)").wait_for(state="visible")
                    chart.screenshot(path=output / filename, animations="disabled")
                    index["charts"][key] = {"tag": tag, "file": filename}
                except (Error, AssertionError) as exc:
                    index["charts"][key] = {
                        "tag": tag,
                        "reason": (str(exc).strip().splitlines() or [type(exc).__name__])[0],
                    }
    return index


def markdown(cell_id: str, source: str, **extra) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source, **extra}


def table_value(value: object) -> str:
    return " ".join(str(value).splitlines()).replace("|", "\\|")


def build_notebook(run_dir: Path) -> dict:
    template = read_json(NOTEBOOK_TEMPLATE)
    sections = {cell["id"]: "".join(cell["source"]).splitlines() for cell in template["cells"]}
    run = read_json(run_dir / "run.json")
    guide = run.get("guide", {})
    metrics_path = run_dir / "metrics" / "scalars.json"
    metrics = read_json(metrics_path, optional=True)
    series = metrics.get("series", {})
    screenshot_dir = run_dir / "screenshots"
    index = read_json(screenshot_dir / "index.json", optional=True)
    title = sections["experiment"][0].replace("[Task to fine-tune a model for]", str(run["case"]))
    overview = [title]
    if run.get("description"):
        overview.append(f"**What you’ll build**  \n{run['description']}")
    if guide.get("summary"):
        overview.append(f"**Result at a glance**  \n{guide['summary']}")
    cells = [markdown("experiment", "\n\n".join(overview))]
    for key in ("setup", "checks", "data", "reward"):
        if guide.get(key):
            cells.append(markdown(key, f"{sections[key][0]}\n\n{guide[key]}"))

    details = sections["training-run"][:4]
    details += [f"| {table_value(key)} | {table_value(value)} |" for key, value in run.get("facts", {}).items()]
    if guide.get("training"):
        details += ["", guide["training"]]
    if run.get("command"):
        details += ["", "### Training command", "", "    " + shlex.join(run["command"]).replace("\n", "\n    ")]
    if guide.get("training_check"):
        details += ["", guide["training_check"]]
    for artifact in ("dataset-manifest.json", "environment.json", "train.log", "metrics/scalars.json"):
        if (run_dir / artifact).is_file():
            details += ["", f"`{artifact}`"]
    cells.append(markdown("training-run", "\n".join(details)))

    if guide.get("inference") or run.get("demo_url"):
        inference = [sections["try-model"][0]]
        if guide.get("inference"):
            inference.append(guide["inference"])
        if run.get("demo_url"):
            inference.append(f"Open `{run['demo_url']}` to try the model.")
        cells.append(markdown("try-model", "\n\n".join(inference)))

    scalars = sections["recorded-scalars"][:4]
    if guide.get("results"):
        scalars[2:2] = [guide["results"], "", "### Training trace", ""]
    for _, label, tags in METRICS:
        tag = next((candidate for candidate in tags if series.get(candidate)), None)
        if tag is None:
            scalars.append(f"| {label} | Unavailable | 0 | — | — | — |")
            continue
        rows = sorted(series[tag], key=lambda point: point["step"])
        finite = [(row["step"], float(row["value"])) for row in rows if math.isfinite(float(row["value"]))]
        if not finite:
            scalars.append(f"| {label} | {tag} | 0 of {len(rows)} | — | — | — |")
            continue
        first_step, first_value = finite[0]
        last_step, last_value = finite[-1]
        values = [value for _, value in finite]
        scalars.append(
            f"| {label} | {tag} | {len(finite)} of {len(rows)} | {first_step} · {first_value:.6g} | "
            f"{last_step} · {last_value:.6g} | {min(values):.6g} to {max(values):.6g} |"
        )
    if metrics.get("error"):
        scalars += ["", f"Scalar reader reported {metrics['error']}"]
    cells.append(markdown("recorded-scalars", "\n".join(scalars)))

    dashboard_notes = [sections["dashboard"][0]]
    if index.get("job_id"):
        dashboard_notes += ["", f"Dashboard job `{index['job_id']}`."]
    cells.append(markdown("dashboard", "\n".join(dashboard_notes)))
    missing_charts: dict[str, list[str]] = {}
    for key, label, tags in METRICS:
        capture = index.get("charts", {}).get(key, {})
        filename = f"{key}.png"
        path = screenshot_dir / filename
        image = (
            path.read_bytes()
            if capture.get("file") == filename and capture.get("tag") in tags and path.is_file()
            else b""
        )
        if image.startswith(PNG_SIGNATURE):
            encoded = base64.b64encode(image).decode("ascii")
            tag = capture["tag"]
            cells.append(
                markdown(
                    key,
                    f"#### {label}\n\n![{tag}](attachment:{filename})\n\nOriginal PNG `screenshots/{filename}`",
                    attachments={filename: {"image/png": encoded}},
                )
            )
        else:
            reason = capture.get("reason") or index.get("error") or "A verified Dashboard chart is unavailable."
            missing_charts.setdefault(reason, []).append(label)
    if missing_charts:
        missing = ["#### Unavailable charts", ""]
        missing.extend(f"- **{', '.join(labels)}** · {reason}" for reason, labels in missing_charts.items())
        cells.append(markdown("missing-charts", "\n".join(missing)))
    reuse = guide.get("reuse")
    if reuse or run.get("notes"):
        handoff = [sections["notes"][0] if reuse else "## Observations"]
        if reuse:
            handoff.append(reuse)
        if run.get("notes"):
            handoff.append("\n".join(f"- {note}" for note in run["notes"]))
        cells.append(markdown("notes", "\n\n".join(handoff)))
    return {**template, "cells": cells}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dashboard-url", help="Reachable Dashboard base URL")
    parser.add_argument("--job-id", help="ID of the exact Dashboard job to capture")
    parser.add_argument("--browser-channel", help="Installed Playwright-compatible channel, e.g. chrome")
    args = parser.parse_args()
    if bool(args.dashboard_url) != bool(args.job_id):
        parser.error("--dashboard-url and --job-id must be supplied together")
    if not (args.run_dir / "run.json").is_file():
        parser.error(f"missing {args.run_dir / 'run.json'}")
    if args.dashboard_url:
        screenshots = args.run_dir / "screenshots"
        screenshots.mkdir(exist_ok=True)
        try:
            index = capture_dashboard(screenshots, args.dashboard_url, args.job_id, args.browser_channel)
        except Exception as exc:
            # Browser and network failures should still leave a notebook with the available evidence.
            index = {"job_id": args.job_id, "error": (str(exc).strip().splitlines() or [type(exc).__name__])[0]}
        (screenshots / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    notebook = args.run_dir / "report.ipynb"
    temporary = notebook.with_suffix(".ipynb.tmp")
    temporary.write_text(
        json.dumps(build_notebook(args.run_dir), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(notebook)
    print(notebook.resolve())


if __name__ == "__main__":
    main()

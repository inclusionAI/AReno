"""Optional dashboard integration helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen


def record_dashboard_state(instance: Any, **kwargs: Any) -> None:
    """Record dashboard state when the backend supports it.

    Unit-test fakes and third-party backend-like objects do not need to
    implement dashboard reporting. Keeping this optional avoids coupling the
    core trainer loops to the dashboard feature.
    """

    recorder = getattr(instance, "record_dashboard_state", None)
    if recorder is not None:
        recorder(**kwargs)


def _get(port: int, path: str) -> dict:
    with urlopen(f"http://127.0.0.1:{port}/api/jobs{path}", timeout=10) as response:
        return json.load(response)


@dataclass(frozen=True)
class DashboardJob:
    """Read the same training metrics that the local AReno Dashboard displays."""

    id: str
    port: int

    def show(self) -> None:
        """Identify this job and embed the dashboard in Colab when available."""
        print(f"AReno Dashboard · Jobs → {self.id}")
        try:
            from google.colab import output
        except ImportError:
            print(f"http://127.0.0.1:{self.port}")
        else:
            output.serve_kernel_port_as_iframe(self.port, height=650)

    def metric(self, name: str, *, expected_steps: int | None = None) -> dict[int, float]:
        """Return a scalar history indexed by the logged training steps."""
        query = urlencode({"name": name})
        points = _get(self.port, f"/{self.id}/metric?{query}")["points"]
        values = {point["step"]: point["value"] for point in points}
        if not values or not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"Missing or non-finite {name} values for job {self.id}")
        if expected_steps is not None and len(values) != expected_steps:
            raise ValueError(f"Expected {expected_steps} steps for {name}, found {len(values)} for job {self.id}")
        return values

    def latest(self) -> dict[str, float]:
        """Read the last logged value of each scalar in one request."""
        metrics = _get(self.port, f"/{self.id}/metrics")["metrics"]
        return {item["name"]: item["latest_value"] for item in metrics}


def get_job(metrics_dir: str | Path, *, port: int = 8765) -> DashboardJob:
    """Find the most recent registered training run for this metrics directory."""
    target = Path(metrics_dir).expanduser().resolve()
    deadline = monotonic() + 20
    while True:
        try:
            jobs = _get(port, "")["jobs"]
            break
        except OSError as exc:
            if monotonic() >= deadline:
                raise RuntimeError(
                    f"Cannot reach AReno Dashboard on port {port}. Run 'areno dashboard --start'."
                ) from exc
            sleep(0.5)
    for job in jobs:
        if job.get("kind") != "train" or not job.get("metrics_dir"):
            continue
        path = Path(job["metrics_dir"]).expanduser()
        if not path.is_absolute():
            path = Path(job.get("cwd") or Path.cwd()) / path
        if path.resolve() == target:
            return DashboardJob(job["id"], port)
    raise LookupError(f"No AReno training job found for {target}")

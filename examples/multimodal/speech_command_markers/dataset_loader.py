"""Load the prepared audio and digit records for AReno SFT."""

from __future__ import annotations

import json
from pathlib import Path


def load_training_dataset(dataset_path: str, **_: object) -> list[dict]:
    with Path(dataset_path).open(encoding="utf-8") as records:
        return [json.loads(line) for line in records if line.strip()]

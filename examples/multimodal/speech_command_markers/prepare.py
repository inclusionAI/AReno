#!/usr/bin/env python3
"""Prepare speaker-disjoint case splits from the specified Dynamic-SUPERB parquet."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from commands import LABELS, PROMPT, normalize_audio


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()

    from pyarrow.parquet import read_table

    table = read_table(args.parquet, columns=["audio", "file", "label"])
    audio_dir = args.output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict]] = {"train": [], "evaluation": []}
    for row in table.to_pylist():
        label = row["label"]
        if label not in LABELS:
            continue
        sample_id = row["file"]
        if re.fullmatch(r"audio_\d+", sample_id) is None:
            raise ValueError(f"Unexpected source sample identifier {sample_id!r}")
        speaker_match = re.search(r"([0-9a-f]+)_nohash_", row["audio"]["path"])
        group = speaker_match[1] if speaker_match else sample_id
        group_hash = hashlib.sha256(f"areno-voice-v1:{group}".encode()).digest()
        split = "evaluation" if group_hash[0] < 85 else "train"
        relative_audio = f"audio/{sample_id}.wav"
        (args.output / relative_audio).write_bytes(normalize_audio(row["audio"]["bytes"]))
        splits[split].append({
            "id": sample_id, "audio": relative_audio, "label": label, "action": LABELS[label], "group": group,
        })

    if not all(set(LABELS) == set(row["label"] for row in rows) for rows in splits.values()):
        raise ValueError("Each split must include all six source labels")
    if {row["group"] for row in splits["train"]} & {row["group"] for row in splits["evaluation"]}:
        raise ValueError("Training and evaluation groups overlap")
    audio_digests = {
        name: {hashlib.sha256((args.output / row["audio"]).read_bytes()).digest() for row in rows}
        for name, rows in splits.items()
    }
    if audio_digests["train"] & audio_digests["evaluation"]:
        raise ValueError("Identical normalized audio crosses the split")
    for name, rows in splits.items():
        write_jsonl(args.output / f"{name}.jsonl", rows)
    training = splits["train"].copy()
    random.Random(42).shuffle(training)
    write_jsonl(args.output / "areno-train.jsonl", [
        {
            "prompt": PROMPT,
            "audio_base64": base64.b64encode((args.output / row["audio"]).read_bytes()).decode(),
            "response": str(row["action"]),
        }
        for row in training
    ])
    manifest = {
        "source": "DynamicSuperb/HEARSpokenCommandsClassification_SpeechCommands-5hr",
        "revision": args.revision,
        "source_split": "test",
        "source_rows": table.num_rows,
        "source_sha256": hashlib.file_digest(args.parquet.open("rb"), "sha256").hexdigest(),
        "grouping": "speaker ID where present, sample ID for silence",
        "audio": "mono 16 kHz PCM WAV",
        "splits": {name: dict(Counter(row["label"] for row in rows)) for name, rows in splits.items()},
    }
    (args.output / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

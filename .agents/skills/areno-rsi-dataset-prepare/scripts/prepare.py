#!/usr/bin/env python3
"""Generate or import disjoint RSI datasets, then extend only the training split."""

import argparse
import json
import os
import runpy
from collections.abc import Iterator
from pathlib import Path

TRAIN = Path("train.jsonl")
EVAL = Path("eval.jsonl")


def read_rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".py":
        os.environ.pop("ARENO_TRAIN_TOKEN", None)
        yield from runpy.run_path(str(path))["generate"]()
    else:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "extend"))
    parser.add_argument("source", type=Path, help="JSONL cases or trusted local Python file defining generate()")
    args = parser.parse_args()
    extending = args.action == "extend"
    if extending:
        if not TRAIN.is_file() or not EVAL.is_file():
            parser.error("prepare both splits with init first")
    elif TRAIN.exists() or EVAL.exists():
        parser.error("dataset already exists, use extend to add training cases")

    prompts = set()
    groups = {}

    def validate(row: dict, split: str) -> None:
        for key in ("prompt", "category", "group", "expected"):
            if key != "prompt" and key not in row:
                continue
            if not isinstance(row.get(key), str) or not row[key].strip():
                parser.error(f"{key} must be a nonempty string")
        prompt = " ".join(row["prompt"].split())
        if prompt in prompts:
            parser.error("duplicate prompt in training or held-out data")
        prompts.add(prompt)
        if "group" in row and groups.setdefault(row["group"].strip(), split) != split:
            parser.error("a group cannot appear in both splits")

    if extending:
        for split, path in (("train", TRAIN), ("eval", EVAL)):
            for row in read_rows(path):
                validate(row, split)

    batches = {"train": [], "eval": []}
    for item in read_rows(args.source):
        if not isinstance(item, dict):
            parser.error("each case must be a JSON object")
        row = item.copy()
        split = row.pop("split", "train" if extending else None)
        if split not in ("train", "eval"):
            parser.error("set split to train or eval")
        if extending and split != "train":
            parser.error("the held-out set is fixed, extend only accepts training cases")
        validate(row, split)
        batches[split].append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    if not batches["train"] or (not extending and not batches["eval"]):
        parser.error("provide training cases and, for init, a nonempty held-out set")

    # Validate the entire batch before writing. Never rewrite held-out data on extension.
    if not extending:
        with EVAL.open("x", encoding="utf-8") as out:
            out.writelines(batches["eval"])
    with TRAIN.open("a" if extending else "x", encoding="utf-8") as out:
        out.writelines(batches["train"])
    print(json.dumps({"train_added": len(batches["train"]), "eval_added": len(batches["eval"])}))


if __name__ == "__main__":
    main()

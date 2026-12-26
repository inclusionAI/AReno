#!/usr/bin/env python3
"""Write or append JSONL rows to the selected RSI splits."""

import argparse
import json
import os
import runpy
from collections.abc import Iterator
from pathlib import Path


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
    parser.add_argument("--train-output", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--eval-output", type=Path, default=Path("eval.jsonl"))
    args = parser.parse_args()

    batches = {"train": [], "eval": []}
    for item in read_rows(args.source):
        if not isinstance(item, dict):
            parser.error("each case must be a JSON object")
        row = item.copy()
        split = row.pop("split", "train")
        if split not in ("train", "eval"):
            parser.error("set split to train or eval")
        batches[split].append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    # Parse the complete input before opening any output, even for in-place imports.
    mode = "a" if args.action == "extend" else "w"
    for split, path in (("train", args.train_output), ("eval", args.eval_output)):
        if batches[split]:
            with path.open(mode, encoding="utf-8") as out:
                out.writelines(batches[split])
            if args.train_output == args.eval_output:
                mode = "a"
    print(json.dumps({"train_added": len(batches["train"]), "eval_added": len(batches["eval"])}))


if __name__ == "__main__":
    main()

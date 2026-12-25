#!/usr/bin/env python3
"""Send a single JSON payload to a loopback AReno server without automatic retries."""

import argparse
import http.client
import json
import os
import sys
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit


def sft_block(path: Path, offset: int, limit: int | None) -> dict:
    """Build one SupervisedBlock from the selected JSONL rows."""
    examples = []
    with path.open(encoding="utf-8") as source:
        rows = (json.loads(line) for line in source if line.strip())
        for row in islice(rows, offset, None if limit is None else offset + limit):
            target = row.get("response", row.get("expected"))
            if not isinstance(target, str) or not target.strip():
                raise SystemExit("SFT requires a response or expected string for every selected row.")
            context = {key: row[key] for key in ("prompt", "messages", "tools") if key in row}
            examples.append({**context, "response": target})
    if not examples:
        raise SystemExit("No training rows at this offset.")
    return {"algo": "sft", "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rollout", "train"))
    parser.add_argument("--file", type=Path, help="JSON block (default: stdin), or JSONL rows with --sft")
    parser.add_argument(
        "--sft",
        type=int,
        nargs="?",
        const=0,
        metavar="OFFSET",
        help="Build an SFT block from JSONL (default: train.jsonl), starting at zero-based OFFSET",
    )
    parser.add_argument("--limit", type=int, help="Number of rows to select with --sft")
    parser.add_argument("--judge", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, help="socket timeout in seconds")
    args = parser.parse_args()
    url = urlsplit(os.environ.get("ARENO_TRAIN_URL", "http://127.0.0.1:8000"))
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        parser.error("ARENO_TRAIN_URL must be a loopback HTTP root without credentials")
    token = os.environ.get("ARENO_TRAIN_TOKEN")
    if not token or not token.isascii() or not token.isprintable():
        parser.error("set ARENO_TRAIN_TOKEN to a printable ASCII credential")
    if args.judge:
        print("--judge is deprecated here. Run eval.py --judge separately.", file=sys.stderr)
    if args.limit is not None and (args.sft is None or args.limit < 1):
        parser.error("--limit requires --sft and a positive row count")
    if args.sft is not None:
        if args.action != "train" or args.sft < 0:
            parser.error("--sft requires train and a nonnegative offset")
        payload = sft_block(args.file or Path("train.jsonl"), args.sft, args.limit)
    else:
        if not args.file and sys.stdin.isatty():
            parser.error("pipe a JSON block or use --file. For verified RSI pairs use train --sft")
        raw = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
        if not raw.strip():
            parser.error("provide a JSON block via stdin or --file, or use train --sft for verified RSI pairs")
        payload = json.loads(raw)
    if not isinstance(payload, dict):
        parser.error("payload must be a JSON object")

    conn = http.client.HTTPConnection(url.hostname, url.port or 8000, timeout=args.timeout)
    path = "/train" if args.action == "train" else "/train/rollout"
    try:
        conn.request(
            "POST",
            path,
            json.dumps(payload, allow_nan=False),
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        body = response.read().decode()
        if response.status != 200:
            raise SystemExit(f"HTTP {response.status}: {body}")
        print(body, flush=True)
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(f"Request interrupted ({exc}). Check the server before retrying.") from exc
    finally:
        conn.close()


if __name__ == "__main__":
    main()

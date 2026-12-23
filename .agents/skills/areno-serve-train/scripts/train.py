#!/usr/bin/env python3
"""Send a single JSON payload to a loopback AReno server without automatic retries."""

import argparse
import http.client
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit


def check_training_split(action: str, payload: dict) -> None:
    if not Path("train.jsonl").is_file() or not Path("eval.jsonl").is_file():
        raise SystemExit("Run areno-rsi-dataset-prepare first in the session work directory.")
    # Scored updates refer to groups whose prompts were checked at rollout time.
    if action == "train" and payload.get("algo") != "sft":
        return
    rows = [payload] if action == "rollout" else payload.get("examples", [])
    with Path("train.jsonl").open(encoding="utf-8") as source:
        prompts = {json.loads(line)["prompt"] for line in source if line.strip()}
    if any(row.get("prompt") not in prompts for row in rows):
        raise SystemExit("Use only prompts from train.jsonl. Prepare new training cases with extend first.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rollout", "train"))
    parser.add_argument("--file", type=Path, help="JSON block (default: stdin)")
    parser.add_argument("--judge", type=Path, help="Use the same RSI evaluation judge as the baseline")
    parser.add_argument("--timeout", type=float, default=3600, help="socket timeout in seconds")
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
    payload = json.loads(args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read())
    if not isinstance(payload, dict):
        parser.error("payload must be a JSON object")

    # The RSI launcher supplies the dataset and evaluation helpers. Keep standalone
    # requests unchanged and leave stdout reserved for the original HTTP response.
    evaluate = None
    if "ARENO_DATASET_SCRIPT" in os.environ:
        check_training_split(args.action, payload)
        if args.action == "train":
            evaluate = [sys.executable, os.environ["ARENO_EVAL_SCRIPT"], "eval.jsonl"]
            if args.judge:
                evaluate.extend(["--judge", str(args.judge)])
            if subprocess.run([*evaluate, "--if-needed"], stdout=sys.stderr).returncode:
                raise SystemExit("Evaluation failed before training. No update was submitted.")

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

    if evaluate:
        version = json.loads(body)["version"]
        if subprocess.run([*evaluate, "--expected-version", str(version)], stdout=sys.stderr).returncode:
            raise SystemExit(f"Version {version} was applied. Pause training and retry evaluation only.")


if __name__ == "__main__":
    main()

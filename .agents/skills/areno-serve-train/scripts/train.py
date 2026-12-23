#!/usr/bin/env python3
"""Send a single JSON payload to a loopback AReno server without automatic retries."""

import argparse
import http.client
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rollout", "train"))
    parser.add_argument("--file", type=Path, help="JSON block (default: stdin)")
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
        print(body)
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(f"Request interrupted ({exc}). Check the server before retrying.") from exc
    finally:
        conn.close()


if __name__ == "__main__":
    main()

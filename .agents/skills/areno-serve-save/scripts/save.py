#!/usr/bin/env python3
"""Save the live AReno model or inspect its checkpoint on a loopback server."""

import argparse
import http.client
import json
import os
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expected-version", type=int, help="save only if this version is still live")
    mode.add_argument("--status", action="store_true", help="read the current version and checkpoint without saving")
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
    headers = {"Authorization": f"Bearer {token}"}
    conn = http.client.HTTPConnection(url.hostname, url.port or 8000, timeout=args.timeout)
    try:
        if args.status:
            conn.request("GET", "/train/status", headers=headers)
        else:
            payload = {} if args.expected_version is None else {"expected_version": args.expected_version}
            conn.request("POST", "/save", json.dumps(payload), {**headers, "Content-Type": "application/json"})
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

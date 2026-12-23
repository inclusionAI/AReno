#!/usr/bin/env python3
"""Score held-out JSONL cases against the live AReno model and record a versioned result."""

import argparse
import hashlib
import http.client
import json
import math
import os
import runpy
from numbers import Real
from pathlib import Path
from urllib.parse import urlsplit


def request(url, path, *, token=None, payload=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=None)
    try:
        body = json.dumps(payload) if payload is not None else None
        conn.request("POST" if body else "GET", path, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"{path} returned HTTP {response.status}. Check the live server.")
        return json.load(response)
    finally:
        conn.close()


def load_cases(path, custom):
    cases = []
    seen = set()
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        case = json.loads(text)
        prompt = case.get("prompt") if isinstance(case, dict) else None
        if not isinstance(prompt, str) or not prompt.strip() or prompt in seen:
            raise SystemExit(f"Line {line} requires a unique nonempty prompt.")
        if "category" in case and (not isinstance(case["category"], str) or not case["category"].strip()):
            raise SystemExit(f"Line {line} requires a nonempty category string.")
        if not custom and (not isinstance(case.get("expected"), str) or not case["expected"].strip()):
            raise SystemExit(f"Line {line} requires a nonempty expected string for exact match.")
        cases.append(case)
        seen.add(prompt)
    if not cases:
        raise SystemExit("The held-out set is empty.")
    return cases


def exact_match(case, answer):
    return float(answer.strip() == case["expected"].strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="?", type=Path, default=Path("eval.jsonl"))
    parser.add_argument("--judge", type=Path, help="Trusted Python file defining score(case, answer) in [0, 1]")
    parser.add_argument("--if-needed", action="store_true", help="Skip a previously measured version of this suite")
    parser.add_argument("--expected-version", type=int, help="Require the version returned by the training block")
    args = parser.parse_args()
    url = urlsplit(os.environ.get("ARENO_TRAIN_URL", ""))
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        parser.error("ARENO_TRAIN_URL must be the live loopback HTTP root")
    token = os.environ.pop("ARENO_TRAIN_TOKEN", "")
    if not token or not token.isascii() or not token.isprintable():
        parser.error("set ARENO_TRAIN_TOKEN to the existing server credential")

    cases = load_cases(args.cases, args.judge is not None)
    judge = args.judge.read_bytes() if args.judge else b"exact-match"
    fingerprint = hashlib.sha256(json.dumps(cases, sort_keys=True).encode() + judge).hexdigest()
    history = Path(os.environ.get("ARENO_EVAL_LOG", "eval-results.jsonl"))
    records = (
        [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()] if history.exists() else []
    )
    start = request(url, "/train/status", token=token)
    version = start["version"]
    identity = {"pid": start["pid"], "model": start["model"], "suite": fingerprint}
    if records and any(records[0][k] != value for k, value in identity.items()):
        raise SystemExit("Server, held-out cases or judge changed. Keep the original evaluation setup.")
    if args.expected_version is not None and version != args.expected_version:
        raise SystemExit("The live version differs from the requested version.")
    if args.if_needed and records and records[-1]["version"] == version:
        return

    score = runpy.run_path(str(args.judge))["score"] if args.judge else exact_match
    scores = []
    categories = {}
    for index, case in enumerate(cases, 1):
        payload = {"messages": [{"role": "user", "content": case["prompt"]}], "temperature": 0, "stream": False}
        response = request(url, "/v1/chat/completions", payload=payload)
        answer = response["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise SystemExit(f"Missing answer for case {index}.")
        value = score(case, answer)
        if not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
            raise SystemExit(f"Invalid score for case {index}. Expected a number in [0, 1].")
        scores.append(float(value))
        if case.get("category"):
            categories.setdefault(case["category"], []).append(float(value))

    end = request(url, "/train/status", token=token)
    if any(end[key] != start[key] for key in ("pid", "model", "version")):
        raise SystemExit("The model changed during evaluation. Discarding mixed results.")

    prior = {row["version"]: row["score"] for row in records}
    result = {"version": version, "count": len(scores), "score": sum(scores) / len(scores)}
    if categories:
        result["by_category"] = {
            name: {"count": len(values), "score": sum(values) / len(values)} for name, values in categories.items()
        }
    for name, key in (("baseline", 0), ("previous", version - 1)):
        if key in prior:
            result[f"delta_vs_{name}"] = result["score"] - prior[key]
    with history.open("a", encoding="utf-8") as out:
        print(json.dumps({**identity, **result, "scores": scores}, allow_nan=False), file=out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

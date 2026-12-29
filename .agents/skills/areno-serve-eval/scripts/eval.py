#!/usr/bin/env python3
"""Inspect a chat completion or score JSONL cases against the live AReno model."""

import argparse
import hashlib
import http.client
import json
import math
import os
import runpy
import sys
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


def load_cases(path, custom, *, preview=False):
    cases = []
    with path.open(encoding="utf-8") as source:
        for line, text in enumerate(source, 1):
            if not text.strip():
                continue
            case = json.loads(text)
            if not isinstance(case, dict) or ("messages" in case) == ("prompt" in case):
                raise SystemExit(f"Line {line} requires either prompt or messages.")
            if "messages" in case:
                if not isinstance(case["messages"], list) or not case["messages"]:
                    raise SystemExit(f"Line {line} requires nonempty messages.")
            elif not isinstance(case["prompt"], str) or not case["prompt"].strip():
                raise SystemExit(f"Line {line} requires a nonempty prompt.")
            if case.get("tools") is not None and not isinstance(case["tools"], list):
                raise SystemExit(f"Line {line} requires a list of tools.")
            if preview:
                return [case]
            if case.get("tools") and not custom:
                raise SystemExit(f"Line {line} requires --judge for tool calls.")
            if not custom and not isinstance(case.get("expected"), str):
                raise SystemExit(f"Line {line} requires an expected string for exact match.")
            cases.append(case)
    if not cases:
        raise SystemExit("The held-out set is empty.")
    return cases


def infer(url, case):
    # Keep grading metadata out of the model request in both modes.
    messages = case["messages"] if "messages" in case else [{"role": "user", "content": case["prompt"]}]
    payload = {"messages": messages, "temperature": 0, "stream": False}
    for key in ("tools", "tool_choice"):
        if key in case:
            payload[key] = case[key]
    response = request(url, "/v1/chat/completions", payload=payload)
    return response["choices"][0]


def exact_match(case, answer):
    return float(answer.strip() == case["expected"].strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="?", type=Path, default=Path("eval.jsonl"))
    parser.add_argument(
        "--judge", type=Path, help="Trusted Python file defining score(case, answer) returning a finite number"
    )
    parser.add_argument("--infer", action="store_true", help="Show the first case's full chat choice without scoring")
    parser.add_argument("--if-needed", action="store_true", help=argparse.SUPPRESS)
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
    if args.infer:
        if args.expected_version is not None or args.judge:
            parser.error("--expected-version and --judge apply only to scored evaluation")
        case = load_cases(args.cases, custom=False, preview=True)[0]
        print(json.dumps({"tools_sent": len(case.get("tools") or []), "choice": infer(url, case)}, ensure_ascii=False))
        return
    if not token or not token.isascii() or not token.isprintable():
        parser.error("set ARENO_TRAIN_TOKEN to the existing server credential")

    cases = load_cases(args.cases, args.judge is not None)
    if args.if_needed:
        print("--if-needed is deprecated. Each invocation evaluates the live model.", file=sys.stderr)
    log = os.environ.get("ARENO_EVAL_LOG")
    if log:
        judge = args.judge.read_bytes() if args.judge else b"exact-match"
        suite = hashlib.sha256(json.dumps(cases, sort_keys=True).encode() + judge).hexdigest()
    start = request(url, "/train/status", token=token)
    version = start["version"]
    if args.expected_version is not None and version != args.expected_version:
        raise SystemExit("The live version differs from the requested version.")

    score = runpy.run_path(str(args.judge))["score"] if args.judge else exact_match
    scores = []
    categories = {}
    tool_cases = cases_with_tool_calls = 0
    for index, case in enumerate(cases, 1):
        message = infer(url, case)["message"]
        if case.get("tools"):
            tool_cases += 1
            cases_with_tool_calls += bool(message.get("tool_calls"))
        # A parsed tool call usually has null content. Give its judge the complete message.
        answer = message if case.get("tools") else message.get("content")
        if not case.get("tools") and not isinstance(answer, str):
            raise SystemExit(f"Missing answer for case {index}.")
        value = score(case, answer)
        if not isinstance(value, Real) or not math.isfinite(value):
            raise SystemExit(f"Invalid score for case {index}. Expected a finite number.")
        scores.append(float(value))
        category = case.get("category")
        if isinstance(category, str) and category:
            categories.setdefault(category, []).append(float(value))

    end = request(url, "/train/status", token=token)
    if any(end[key] != start[key] for key in ("pid", "model", "version")):
        raise SystemExit("The model changed during evaluation. Discarding mixed results.")

    result = {"version": version, "count": len(scores), "score": sum(scores) / len(scores)}
    if args.judge:
        result.update(tool_cases=tool_cases, cases_with_tool_calls=cases_with_tool_calls)
    if categories:
        result["by_category"] = {
            name: {"count": len(values), "score": sum(values) / len(values)} for name, values in categories.items()
        }
    if version == 0:
        result["baseline_score"] = result["score"]
    if log:
        try:
            record = {"pid": start["pid"], "model": start["model"], "suite": suite, **result, "scores": scores}
            with Path(log).open("a", encoding="utf-8") as out:
                print(json.dumps(record, allow_nan=False), file=out)
        except OSError as exc:
            print(f"Could not append evaluation result: {exc}", file=sys.stderr)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

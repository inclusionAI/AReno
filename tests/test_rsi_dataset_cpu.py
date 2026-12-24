"""Exercise the dataset helper and live training/evaluation loop on loopback."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[1] / ".agents/skills"
PREPARE = SKILLS / "areno-rsi-dataset-prepare/scripts/prepare.py"
TRAIN = SKILLS / "areno-serve-train/scripts/train.py"
EVAL = SKILLS / "areno-serve-eval/scripts/eval.py"


def run(cwd, script, *args, data=None, ok=True):
    result = subprocess.run(
        [sys.executable, script, *args],
        input=json.dumps(data) if data is not None else None,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert (result.returncode == 0) == ok, result.stderr
    return result


def test_prepare_and_extend_preserve_holdout(tmp_path, monkeypatch):
    monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
    (tmp_path / "generate.py").write_text(
        """import os
assert "ARENO_TRAIN_TOKEN" not in os.environ
def generate():
    yield dict(prompt="training", expected="answer", split="train", group="a")
    yield dict(prompt="held out", expected="reference", split="eval", group="b", category="hard")
"""
    )
    run(tmp_path, PREPARE, "init", "generate.py")
    train, held_out = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    original = held_out.read_bytes()
    assert json.loads(original) == {"prompt": "held out", "expected": "reference", "group": "b", "category": "hard"}
    assert "already exists" in run(tmp_path, PREPARE, "init", "generate.py", ok=False).stderr

    extra = tmp_path / "extra.jsonl"
    good = {"prompt": "more", "expected": "correct", "category": "hard"}
    for bad in (
        {"prompt": " held   out "},
        {"prompt": "variant", "group": "b"},
        {"prompt": "other", "split": "eval"},
        {"prompt": "more"},
        {"prompt": " "},
    ):
        extra.write_text(json.dumps(good) + "\n" + json.dumps(bad))
        run(tmp_path, PREPARE, "extend", extra, ok=False)
        assert json.loads(train.read_text())["prompt"] == "training"
    extra.write_text(json.dumps(good))
    run(tmp_path, PREPARE, "extend", extra)
    assert [json.loads(line)["prompt"] for line in train.read_text().splitlines()] == ["training", "more"]
    assert held_out.read_bytes() == original


@pytest.mark.parametrize("judge_args", [(), ("--judge", "judge.py")])
def test_rsi_training_evaluates_each_version_and_accepts_targeted_data(tmp_path, monkeypatch, judge_args):
    events = []
    version = 0

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_GET(self):
            assert self.path == "/train/status" and self.headers["Authorization"] == "Bearer test-token"
            self.reply({"pid": 42, "version": version, "model": "test"})

        def do_POST(self):
            nonlocal version
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/train":
                assert self.headers["Authorization"] == "Bearer test-token"
                events.append(body["examples"][0]["prompt"])
                version += 1
                self.reply({"version": version})
                return
            assert self.path == "/v1/chat/completions" and not self.headers.get("Authorization")
            assert body["messages"] == [{"role": "user", "content": "held out"}]
            events.append(f"eval-{version}")
            if version == 3:
                self.send_error(503)
                return
            self.reply({"choices": [{"message": {"content": "right" if version == 2 else "wrong"}}]})

    def update(prompt, ok=True):
        block = {"algo": "sft", "examples": [{"prompt": prompt, "response": "target"}]}
        return run(tmp_path, TRAIN, "train", *judge_args, data=block, ok=ok)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        log = tmp_path / "eval-results.jsonl"
        monkeypatch.setenv("ARENO_TRAIN_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
        monkeypatch.setenv("ARENO_DATASET_SCRIPT", str(PREPARE))
        monkeypatch.setenv("ARENO_EVAL_SCRIPT", str(EVAL))
        monkeypatch.setenv("ARENO_EVAL_LOG", str(log))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert "prepare" in update("first", ok=False).stderr
            (tmp_path / "cases.jsonl").write_text(
                '{"split":"train","prompt":"first","expected":"target"}\n'
                '{"split":"eval","prompt":"held out","expected":"right","category":"hard"}\n'
            )
            run(tmp_path, PREPARE, "init", "cases.jsonl")
            assert "train.jsonl" in update("held out", ok=False).stderr
            assert "train.jsonl" in run(tmp_path, TRAIN, "rollout", data={"prompt": "held out"}, ok=False).stderr
            if judge_args:
                (tmp_path / "judge.py").write_text("def score(case, answer): return float(answer == 'right')")
                run(tmp_path, EVAL, "eval.jsonl", *judge_args)
            assert json.loads(update("first").stdout)["version"] == 1
            scores = [json.loads(line) for line in log.read_text().splitlines()]
            assert scores[-1]["by_category"]["hard"]["score"] == 0
            (tmp_path / "extra.jsonl").write_text('{"prompt":"targeted","expected":"target","category":"hard"}')
            run(tmp_path, PREPARE, "extend", "extra.jsonl")
            assert json.loads(update("targeted").stdout)["version"] == 2
            assert events == ["eval-0", "first", "eval-1", "targeted", "eval-2"]
            assert json.loads(log.read_text().splitlines()[-1])["delta_vs_baseline"] == 1
            failure = update("first", ok=False)
            assert json.loads(failure.stdout)["version"] == 3 and "retry evaluation only" in failure.stderr
            assert "No update was submitted" in update("first", ok=False).stderr
            assert version == 3 and len(log.read_text().splitlines()) == 3
        finally:
            server.shutdown()
            thread.join()

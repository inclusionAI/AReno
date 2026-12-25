"""Exercise independent dataset, rollout and training calls on loopback."""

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


def test_prepare_can_replace_or_append_either_split_without_history(tmp_path, monkeypatch):
    monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
    (tmp_path / "generate.py").write_text(
        """import os
assert "ARENO_TRAIN_TOKEN" not in os.environ
def generate():
    yield dict(prompt="same", split="eval", group="a")
    yield dict(prompt="same", group="a")
    yield dict(prompt="same", group="a")
"""
    )
    train, held_out = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    for action in ("extend", "init", "init"):
        result = run(tmp_path, PREPARE, action, "generate.py")
        assert json.loads(result.stdout) == {"train_added": 2, "eval_added": 1}
        assert train.read_text() == held_out.read_text() * 2
        assert json.loads(held_out.read_text()) == {"prompt": "same", "group": "a"}

    train.write_text("unrelated data")
    cases = tmp_path / "new.jsonl"
    cases.write_text('{"split":"eval","metadata":[1,2]}')
    run(tmp_path, PREPARE, "extend", cases)
    assert len(held_out.read_text().splitlines()) == 2
    run(tmp_path, PREPARE, "init", cases)
    assert json.loads(held_out.read_text()) == {"metadata": [1, 2]}
    assert train.read_text() == "unrelated data"


@pytest.mark.parametrize("split", ["train", "eval"])
def test_prepare_single_split_custom_path_and_invalid_input(tmp_path, split):
    cases = tmp_path / "cases.jsonl"
    output = tmp_path / "out.jsonl"
    cases.write_text(json.dumps({"split": split, "data": 1}) + "\n")
    args = (f"--{split}-output", output)
    run(tmp_path, PREPARE, "init", cases, *args)
    assert not (tmp_path / "train.jsonl").exists() and not (tmp_path / "eval.jsonl").exists()
    cases.write_text(cases.read_text() + '{"split":"unknown"}')
    run(tmp_path, PREPARE, "init", cases, *args, ok=False)
    assert json.loads(output.read_text()) == {"data": 1}


@pytest.fixture
def requests(tmp_path, monkeypatch):
    events = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer test-token"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            events.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"version":7}')

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("ARENO_TRAIN_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield events
        finally:
            server.shutdown()
            thread.join()


def test_rollout_and_train_forward_only_the_requested_block(tmp_path, monkeypatch, requests):
    for key in ("ARENO_DATASET_SCRIPT", "ARENO_EVAL_SCRIPT", "ARENO_EVAL_LOG"):
        monkeypatch.setenv(key, str(tmp_path / "missing"))
    rollout = {"prompt": "new input", "n": 2}
    run(tmp_path, TRAIN, "rollout", data=rollout)
    expected = [("/train/rollout", rollout)]
    sft = {"algo": "sft", "examples": [{"prompt": "new input", "response": "answer"}]}
    result = run(tmp_path, TRAIN, "train", data=sft)
    assert json.loads(result.stdout) == {"version": 7}
    expected.append(("/train", sft))
    for name in ("train.jsonl", "eval.jsonl"):
        (tmp_path / name).write_text("invalid JSON")
    for algo in ("grpo", "gspo"):
        block = {"algo": algo, "groups": [{"group_id": "g", "rewards": [0, 1]}]}
        (tmp_path / "block.json").write_text(json.dumps(block))
        run(tmp_path, TRAIN, "train", "--file", "block.json", "--judge", "missing.py")
        expected.append(("/train", block))
    assert requests == expected
    assert not (tmp_path / "missing").exists()


def test_sft_jsonl_uses_only_selected_rows_without_rsi(tmp_path, monkeypatch, requests):
    monkeypatch.delenv("ARENO_DATASET_SCRIPT", raising=False)
    source = tmp_path / "pairs.jsonl"
    source.write_text('{"prompt":"a","expected":"1"}\n{"prompt":"b","response":"2"}\n')
    run(tmp_path, TRAIN, "train", "--sft", "1", "--file", source)
    run(tmp_path, TRAIN, "train", "--sft", "--limit", "1", "--file", source)
    assert requests == [
        ("/train", {"algo": "sft", "examples": [{"prompt": key, "response": value}]})
        for key, value in (("b", "2"), ("a", "1"))
    ]


def test_sft_shortcut_rejects_invalid_inputs_before_requests(tmp_path, requests):
    (tmp_path / "train.jsonl").write_text('{"prompt":"sample for scoring"}\n')
    assert "response or expected" in run(tmp_path, TRAIN, "train", "--sft", ok=False).stderr
    assert "No training rows" in run(tmp_path, TRAIN, "train", "--sft", "1", ok=False).stderr
    assert "nonnegative" in run(tmp_path, TRAIN, "train", "--sft", "-1", ok=False).stderr
    assert "requires --sft" in run(tmp_path, TRAIN, "train", "--limit", "1", ok=False).stderr
    assert not requests


def test_sft_shortcut_passes_only_chat_context_and_target(tmp_path, requests):
    context = {"messages": [{"role": "user", "content": "play"}], "tools": [{"function": {"name": "move"}}]}
    (tmp_path / "pairs.jsonl").write_text(json.dumps({**context, "expected": "move", "metadata": 7}))
    run(tmp_path, TRAIN, "train", "--sft", "--file", "pairs.jsonl")
    assert requests == [("/train", {"algo": "sft", "examples": [{**context, "response": "move"}]})]

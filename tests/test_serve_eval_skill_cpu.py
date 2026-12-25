"""Run the standalone evaluation skill against a loopback server."""

import json
import runpy
import subprocess
import sys
import threading
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".agents/skills/areno-serve-eval/scripts/eval.py"


@pytest.fixture
def live(tmp_path, monkeypatch):
    state = SimpleNamespace(version=0, requests=[], change=False)
    state.cases = tmp_path / "eval.jsonl"
    state.cases.write_text('{"prompt":"first","expected":"answer"}\n{"prompt":"second","expected":"other"}\n')
    state.log = tmp_path / "scores.jsonl"

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, obj):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_GET(self):
            assert self.path == "/train/status"
            assert self.headers["Authorization"] == "Bearer test-token"
            self.send_json({"pid": 7, "version": state.version, "model": "local"})

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            assert not self.headers.get("Authorization")
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append(payload)
            if payload.get("tools") and payload.get("tool_choice") != "none":
                call = {"id": "call_1", "type": "function", "function": {"name": "move", "arguments": "{}"}}
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
                self.send_json({"choices": [{"message": message, "finish_reason": "tool_calls", "index": 0}]})
                return
            prompt = payload["messages"][0]["content"]
            answer = "answer" if prompt == "first" or not state.version else "other"
            if state.change:
                state.version += 1
            self.send_json({"choices": [{"message": {"content": answer}}]})

    def run(*args, ok=True):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True, timeout=10
        )
        assert (result.returncode == 0) == ok, result.stderr
        assert "test-token" not in result.stdout + result.stderr
        return json.loads(result.stdout) if ok else result.stderr

    state.run = run
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("ARENO_TRAIN_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
        monkeypatch.setenv("ARENO_EVAL_LOG", str(state.log))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


def test_eval_waits_without_a_socket_timeout(live, monkeypatch):
    timeouts = []
    connect = HTTPConnection.connect

    def record_timeout(conn):
        connect(conn)
        timeouts.append(conn.sock.gettimeout())

    monkeypatch.setattr(HTTPConnection, "connect", record_timeout)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(live.cases)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    # Both status checks and each held-out inference must wait for the server.
    assert timeouts == [None, None, None, None]


def test_eval_uses_fresh_chats_and_returns_only_the_current_measurement(live):
    assert live.run() == {"version": 0, "count": 2, "score": 0.5, "baseline_score": 0.5}
    live.version = 1
    assert live.run() == {"version": 1, "count": 2, "score": 1}
    live.version = 8
    assert live.run() == {"version": 8, "count": 2, "score": 1}
    assert live.requests == [
        {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "stream": False}
        for prompt in ("first", "second") * 3
    ]
    records = [json.loads(line) for line in live.log.read_text().splitlines()]
    assert [row["scores"] for row in records] == [[1, 0], [1, 1], [1, 1]]
    live.cases.write_text('{"prompt":"different","expected":"target"}')
    assert live.run() == {"version": 8, "count": 1, "score": 0}
    assert len(live.requests) == 7


def test_zero_is_a_measured_baseline_without_a_previous_version(live):
    live.cases.write_text('{"prompt":"first","expected":"wrong"}\n')
    expected = {"version": 0, "count": 1, "score": 0, "baseline_score": 0}
    assert live.run() == expected
    assert live.run() == expected
    live.version = 1
    assert "baseline_score" not in live.run()


def test_eval_cannot_recover_a_skipped_baseline_from_later_weights(live):
    live.version = 1
    result = live.run()
    assert "baseline_score" not in result and "delta_vs_baseline" not in result


def test_eval_reports_categories_and_rejects_wrong_version(live):
    live.cases.write_text(
        '{"prompt":"first","expected":"answer","category":"mixed"}\n'
        '{"prompt":"second","expected":"other","category":"mixed"}\n'
        '{"prompt":"third","expected":"answer","category":"easy"}\n'
    )
    assert "differs" in live.run("--expected-version", "1", ok=False)
    assert not live.requests and not live.log.exists()
    assert live.run()["by_category"] == {
        "mixed": {"count": 2, "score": 0.5},
        "easy": {"count": 1, "score": 1},
    }


def test_eval_discards_mixed_versions_and_invalid_scores(live, tmp_path):
    live.change = True
    assert "changed during evaluation" in live.run(ok=False)
    live.change = False
    judge = tmp_path / "judge.py"
    judge.write_text("def score(case, answer): return float('nan')")
    assert "Invalid score" in live.run("--judge", judge, ok=False)
    assert not live.log.exists()
    judge.write_text('import os\nassert "ARENO_TRAIN_TOKEN" not in os.environ\ndef score(case, answer): return 0.75')
    assert live.run("--judge", judge)["score"] == 0.75
    assert live.run()["score"] == 1


def test_eval_ignores_history_and_repeats_with_different_judges(live, tmp_path):
    live.log.write_text('{"pid":999,"model":"old","version":0,"score":0.5}\nbroken\n')
    live.cases.write_text('{"prompt":"repeat"}\n' * 2)
    judge = tmp_path / "judge.py"
    for value in (-7, 25):
        judge.write_text(f"def score(case, answer): return {value}")
        assert live.run("--judge", judge, "--if-needed")["score"] == value
    assert len(live.requests) == 4
    assert live.log.read_text().splitlines()[1] == "broken"


def test_eval_needs_no_result_file(live, tmp_path, monkeypatch):
    monkeypatch.delenv("ARENO_EVAL_LOG")
    expected = live.run()
    assert not (tmp_path / "eval-results.jsonl").exists()
    monkeypatch.setenv("ARENO_EVAL_LOG", str(tmp_path))
    assert live.run() == expected


def test_eval_needs_live_server_and_valid_cases(live, monkeypatch):
    live.cases.write_text("")
    assert "empty" in live.run(ok=False)
    monkeypatch.setenv("ARENO_TRAIN_URL", "http://remote.invalid:8000")
    assert "loopback" in live.run(ok=False)
    assert not live.requests and not live.log.exists()


def test_eval_judges_tool_messages_without_leaking_private_labels(live, tmp_path):
    public = {
        "messages": [{"role": "user", "content": "play"}],
        "tools": [{"type": "function", "function": {"name": "move"}}],
        "tool_choice": "required",
    }
    live.cases.write_text(json.dumps({**public, "expected": "move", "hidden": "private"}))
    assert "--judge" in live.run(ok=False)
    judge = tmp_path / "judge.py"
    judge.write_text(
        "def score(case, answer): return float(answer['tool_calls'][0]['function']['name'] == case['expected'])"
    )
    result = live.run("--judge", judge)
    assert result["score"] == result["tool_cases"] == result["cases_with_tool_calls"] == 1
    assert live.requests == [{**public, "temperature": 0, "stream": False}]


def test_infer_inspects_first_actual_choice_without_scoring_or_training_auth(live, monkeypatch):
    monkeypatch.delenv("ARENO_TRAIN_TOKEN")
    public = {
        "messages": [{"role": "user", "content": "make a move"}],
        "tools": [{"type": "function", "function": {"name": "move"}}],
        "tool_choice": {"type": "function", "function": {"name": "move"}},
    }
    live.cases.write_text("\n" + json.dumps({**public, "hidden": "private"}) + '\n{"prompt":"second"}')
    result = live.run("--infer")
    assert result["tools_sent"] == 1
    choice = result["choice"]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"] == {"name": "move", "arguments": "{}"}
    assert live.requests == [{**public, "temperature": 0, "stream": False}]
    assert not live.log.exists()


def test_infer_distinguishes_missing_schema_from_text_with_tools(live, tmp_path):
    case = {"prompt": "call move"}
    live.cases.write_text(json.dumps(case))
    result = live.run("--infer")
    assert result["tools_sent"] == 0
    assert "tool_calls" not in result["choice"]["message"]
    case.update(tools=[{"type": "function", "function": {"name": "move"}}], tool_choice="none")
    live.cases.write_text(json.dumps(case))
    result = live.run("--infer")
    assert result["tools_sent"] == 1
    assert "tool_calls" not in result["choice"]["message"]
    judge = tmp_path / "judge.py"
    judge.write_text("def score(case, answer): return int(bool(answer.get('tool_calls')))")
    scored = live.run("--judge", judge)
    assert scored["tool_cases"] == 1 and scored["cases_with_tool_calls"] == scored["score"] == 0

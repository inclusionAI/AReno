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


def test_eval_uses_fresh_chats_and_compares_versions(live):
    assert live.run() == {"version": 0, "count": 2, "score": 0.5}
    live.version = 1
    assert live.run()["delta_vs_previous"] == 0.5
    live.version = 2
    result = live.run()
    assert result["score"] == 1 and result["delta_vs_previous"] == 0 and result["delta_vs_baseline"] == 0.5
    assert live.requests == [
        {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "stream": False}
        for prompt in ("first", "second") * 3
    ]
    records = [json.loads(line) for line in live.log.read_text().splitlines()]
    assert [row["scores"] for row in records] == [[1, 0], [1, 1], [1, 1]]
    live.cases.write_text('{"prompt":"different","expected":"target"}')
    assert "changed" in live.run(ok=False)
    assert len(live.requests) == 6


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
    assert "judge changed" in live.run(ok=False)


def test_eval_needs_live_server_and_valid_cases(live, monkeypatch):
    live.cases.write_text("")
    assert "empty" in live.run(ok=False)
    monkeypatch.setenv("ARENO_TRAIN_URL", "http://remote.invalid:8000")
    assert "loopback" in live.run(ok=False)
    assert not live.requests and not live.log.exists()

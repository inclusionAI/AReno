from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

SKILLS = Path(__file__).resolve().parents[1] / ".agents/skills"


def test_repository_agent_skills_are_valid():
    """Project skills should retain valid metadata, links, and script entrypoints."""

    root = Path(__file__).resolve().parents[1]
    process = subprocess.run(
        [sys.executable, str(root / ".agents/scripts/validate_skills.py")],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if process.returncode != 0:
        raise AssertionError(
            f"validate_skills.py failed with exit code {process.returncode}\n"
            f"STDOUT:\n{process.stdout}\n"
            f"STDERR:\n{process.stderr}"
        )

    result = json.loads(process.stdout)
    assert result["skill_count"] == len(list(SKILLS.glob("*/SKILL.md")))
    assert {
        "areno-deliver-rl",
        "areno-setup",
        "areno-report-run",
        "areno-profile-performance",
        "areno-model-adaptation",
    } <= {p.name for p in SKILLS.iterdir()}
    assert result["script_count"] >= 15


def test_transcript_validator_accepts_normalized_argument_objects(tmp_path):
    root = Path(__file__).resolve().parents[1]
    transcript = tmp_path / "transcript.json"
    transcript.write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "guess_code", "arguments": {"code": "0123"}},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call-1", "content": '{"solved":true}'},
                ]
            }
        ),
        encoding="utf-8",
    )

    process = subprocess.run(
        [
            sys.executable,
            str(root / ".agents/skills/areno-build-agentic-workflow/scripts/validate_transcript.py"),
            str(transcript),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert process.returncode == 0, process.stdout + process.stderr
    assert json.loads(process.stdout)["ok"] is True


def test_portable_tictactoe_reward_and_holdout(tmp_path):
    from areno.api.rewards import load_reward_fn, make_reward_record

    bundle = shutil.copytree(SKILLS, tmp_path / "installed skills")
    task = bundle / "areno-deliver-rl/scripts/tictactoe.py"
    data = tmp_path / "data"
    subprocess.run([sys.executable, task, data], cwd=tmp_path, check=True)
    inspect = bundle / "areno-run-training/scripts/inspect_dataset.py"
    summary = subprocess.check_output(
        [sys.executable, inspect, "--dataset-path", data / "train.jsonl", "--algo", "grpo"], cwd=tmp_path
    )
    assert json.loads(summary)["ok"]
    reward = load_reward_fn(str(task))

    def score(text):
        return reward(make_reward_record(prompt="X to move", source_record={"board": "XX.OO...."}, completion=text))

    assert list(map(score, ["3", "6", "1", "3 or 6", ""])) == [1, 0, -1, -1, -1]
    game = runpy.run_path(str(task))

    def boards(name):
        return [json.loads(line)["board"] for line in (data / name).read_text().splitlines()]

    train, held = boards("train.jsonl"), boards("eval.jsonl")
    assert len(held) == 32 and train
    assert len({game["canonical"](b) for b in train + held}) == len(train) + len(held)
    predictions = tmp_path / "predictions.jsonl"
    rows = [json.dumps({"board": b, "completion": min(game["optimal"](b))}) for b in held]
    predictions.write_text("\n".join(rows))
    assert game["evaluate"](data, predictions)["optimal_rate"] == 1
    predictions.write_text("\n".join(rows + [rows[0]]))
    with pytest.raises(ValueError, match="duplicate"):
        game["evaluate"](data, predictions)


def test_ensure_installs_once_and_does_not_reinstall_for_failed_check(tmp_path, monkeypatch):
    ensure = SKILLS / "areno-setup/scripts/ensure.py"
    source = tmp_path / "source"
    monkeypatch.setattr(sys, "argv", [str(ensure), "--checkout", str(source)])
    monkeypatch.setattr(shutil, "which", lambda _: None)
    changes = []

    def run(command, **kwargs):
        if command[:2] == ["git", "clone"]:
            changes.append("clone")
            assert command[2:] == ["https://github.com/inclusionAI/AReno.git", str(source)]
            for file in ("scripts/install.sh", "areno/cli/main.py"):
                (source / file).parent.mkdir(parents=True, exist_ok=True)
                (source / file).touch()
        elif command == ["bash", "scripts/install.sh"]:
            assert kwargs["cwd"] == source
            changes.append("install")
        elif command[-2:] == ["env", "--json"]:
            report = {"python": {"executable": sys.executable}, "areno": {"version": "test"}}
            return subprocess.CompletedProcess(command, int("install" not in changes), stdout=json.dumps(report))
        elif command[-1] == "check":
            return subprocess.CompletedProcess(command, 1)
        else:
            pytest.fail(str(command))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    main = runpy.run_path(str(ensure))["main"]
    assert main() == 1
    assert main() == 1
    assert changes == ["clone", "install"]


def test_steady_state_ranking_and_dashboard_report(tmp_path, monkeypatch):
    from torch.utils.tensorboard import SummaryWriter

    from areno.dashboard import server

    a, b, invalid = (tmp_path / name for name in ("a", "b", "invalid"))
    for directory, times, count in [(a, [20, 1, 2, 1], 4), (b, [1, 3, 2, 3], 4), (invalid, [1, 1, 1, 1], 2)]:
        with SummaryWriter(str(directory)) as writer:
            for step, seconds in enumerate(times, start=1):
                writer.add_scalar("train/step_e2e_time_s", seconds, step)
                writer.add_scalar("rollout/num_sequences", count, step)
                writer.add_scalar("rollout/rewards_mean", step / 4, step)
    rank = SKILLS / "areno-tune-capacity/scripts/rank_trials.py"
    result = json.loads(subprocess.check_output([sys.executable, rank, b, a], cwd=tmp_path))
    fastest = result["ranked_by_median_seconds"][0]
    assert fastest["median_seconds"] == 1 and fastest["metrics_dir"] == str(a.resolve())
    assert subprocess.run([sys.executable, rank, a, invalid], cwd=tmp_path).returncode != 0

    job = server.Job(kind="train", name="test", command=[], config={}, metrics_dir=str(a))
    monkeypatch.setattr(server.STATE, "jobs", {job.id: job})
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "registered_job_items", lambda: [])
    monkeypatch.setattr(server, "modal_flow", lambda: SimpleNamespace(jobs=lambda _: []))

    report = SKILLS / "areno-report-run/scripts/report.py"
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{httpd.server_port}"
        try:
            for directory, code in [(a, 0), (b, 1)]:
                out = directory / "report"
                result = subprocess.run(
                    [sys.executable, report, directory, "--output", out, "--dashboard", url], cwd=tmp_path
                )
                assert result.returncode == code
                summary = json.loads((out / "summary.json").read_text())
                assert summary["dashboard_url"] == (f"{url}/?job={job.id}" if code == 0 else None)
                assert summary["series"]["rollout/rewards_mean"]["last"] == [4, 1.0]
                assert "rollout/rewards_mean" in "".join(ET.parse(out / "metrics.svg").getroot().itertext())
        finally:
            httpd.shutdown()
            thread.join()


def test_serve_clients_send_authenticated_requests(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers["Authorization"], None))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"version":1}')

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((self.path, self.headers["Authorization"], json.loads(body)))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"version":1}')

    train = SKILLS / "areno-serve-train/scripts/train.py"
    save = SKILLS / "areno-serve-save/scripts/save.py"
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("ARENO_TRAIN_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for args in ([train, "rollout"], [train, "train"], [save, "--status"], [save, "--expected-version", "1"]):
                result = subprocess.run(
                    [sys.executable, *args],
                    input='{"prompt":"test"}',
                    cwd=tmp_path,
                    capture_output=True,
                    check=True,
                    text=True,
                    timeout=10,
                )
                assert json.loads(result.stdout)["version"] == 1
                assert "test-token" not in result.stdout + result.stderr
        finally:
            server.shutdown()
            thread.join()
    assert calls == [
        ("/train/rollout", "Bearer test-token", {"prompt": "test"}),
        ("/train", "Bearer test-token", {"prompt": "test"}),
        ("/train/status", "Bearer test-token", None),
        ("/save", "Bearer test-token", {"expected_version": 1}),
    ]

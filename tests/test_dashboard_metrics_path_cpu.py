import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from areno.api import dashboard
from areno.api.metrics import create_tensorboard_writer
from areno.dashboard import server
from areno.dashboard.server import (
    DashboardState,
    Job,
    agent_language_instruction,
    repair_action_for_check,
    sample_media_references,
    start_runtime_repair,
)


def test_tensorboardx_reward_visible_only_to_writing_job(tmp_path, monkeypatch):
    pytest.importorskip("tensorboardX")
    pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    state = DashboardState()
    job = Job(kind="train", name="gspo", command=[], config={}, metrics_dir=str(tmp_path))
    job.pid = os.getpid()
    with create_tensorboard_writer(str(tmp_path)) as writer:
        writer.add_scalar("rollout/rewards_mean", 0.75, 0)
    state._load_metric_files(job)
    assert job.perf["rollout/rewards_mean"] == 0.75
    assert server.tensorboard_event_sources(tmp_path, job.pid + 1) == []


def test_relative_metrics_dir_uses_registered_job_cwd(tmp_path: Path):
    metrics_path = tmp_path / "run" / "metrics"
    metrics_path.mkdir(parents=True)
    job = Job(
        kind="train",
        name="registered train",
        command=["areno", "train"],
        config={},
        metrics_dir="run/metrics",
        cwd=str(tmp_path),
    )
    state = DashboardState()

    with (
        patch.object(state, "_load_dashboard_state") as load_state,
        patch.object(state, "_load_tensorboard_scalars") as load_scalars,
        patch.object(state, "_load_rollout_samples") as load_samples,
        patch.object(state, "_load_run_config") as load_config,
    ):
        state._load_metric_files(job)

    expected = metrics_path.resolve()
    load_state.assert_called_once_with(job, expected)
    load_scalars.assert_called_once_with(job, expected)
    load_samples.assert_called_once_with(job, expected)
    load_config.assert_called_once_with(job, expected)


def test_job_cwd_round_trips_through_dashboard_state(tmp_path: Path):
    job = Job(
        kind="train",
        name="registered train",
        command=["areno", "train"],
        config={},
        metrics_dir="metrics",
        cwd=str(tmp_path),
    )

    restored = Job.from_json(job.to_json())

    assert restored.cwd == str(tmp_path)


def test_get_job_selects_latest_training_run_by_metrics_dir(tmp_path: Path, monkeypatch):
    common = {"kind": "train", "cwd": str(tmp_path), "metrics_dir": "run/metrics"}
    entries = [
        {**common, "pid": 12341, "created_at": 101.1},
        {**common, "pid": 12342, "created_at": 101.2},
        {**common, "pid": 12343, "created_at": 101.3, "kind": "serve"},
    ]
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "registered_job_items", lambda: entries)
    monkeypatch.setattr(server, "pid_is_running", lambda pid: False)
    state = DashboardState()
    with patch.object(server, "modal_flow", side_effect=ImportError):
        jobs = state.list_jobs()

    with patch.object(dashboard, "_get", return_value={"jobs": jobs}):
        job = dashboard.get_job(tmp_path / "run/metrics", port=8766)
        assert state.jobs[job.id].pid == 12342
        assert job.port == 8766
        with pytest.raises(LookupError, match="No AReno training job"):
            dashboard.get_job(tmp_path / "other")


def test_dashboard_job_reads_series_and_latest_values():
    job = dashboard.DashboardJob("selected", 8766)
    points = [{"step": 0, "value": 1.0}, {"step": 1, "value": 0.7}]
    with patch.object(dashboard, "_get", return_value={"points": points}) as fetch:
        assert job.metric("train/loss", expected_steps=2) == {0: 1.0, 1: 0.7}
        fetch.assert_called_once_with(8766, "/selected/metric?name=train%2Floss")
        with pytest.raises(ValueError, match="Expected 3 steps"):
            job.metric("train/loss", expected_steps=3)
    metrics = [{"name": "train/loss", "latest_value": 0.7}]
    with patch.object(dashboard, "_get", return_value={"metrics": metrics}) as fetch:
        assert job.latest() == {"train/loss": 0.7}
        fetch.assert_called_once_with(8766, "/selected/metrics")


def test_metric_updates_latest_job_perf_signal():
    job = Job(
        kind="train",
        name="metric train",
        command=["areno", "train"],
        config={"algo": "gspo"},
        metrics_dir=None,
    )
    state = DashboardState()

    state._add_metric(job, "rollout/rewards_mean", 0.25, 1)
    state._add_metric(job, "rollout/rewards_mean", 0.75, 2)

    assert job.perf["rollout/rewards_mean"] == 0.75
    assert job.step == 2


def test_metric_series_returns_all_points_unless_limit_is_explicit():
    job = Job(kind="train", name="full metric", command=[], config={}, metrics_dir=None)
    state = DashboardState()
    state.jobs = {job.id: job}
    for step in range(6001):
        state._add_metric(job, "train/loss", float(step), step)

    assert len(state.metric_series(job.id, "train/loss")) == 6001
    assert [point["step"] for point in state.metric_series(job.id, "train/loss", limit=2)] == [5999, 6000]


def test_agent_language_instruction_follows_dashboard_language():
    assert "Simplified Chinese" in agent_language_instruction({"language": "zh"})
    assert "commands" in agent_language_instruction({"language": "zh"})
    assert "English" in agent_language_instruction({"language": "en"})


@pytest.mark.parametrize(
    ("name", "package", "command_tail"),
    [
        ("flash_attn import", "flash-attn", ["flash-attn", "--no-build-isolation"]),
        ("flash_linear_attention import", "flash-linear-attention", ["flash-linear-attention"]),
    ],
)
def test_missing_runtime_package_has_executable_fix(name: str, package: str, command_tail: list[str]):
    action = repair_action_for_check({"name": name, "status": "WARN", "next_step": f"Install {package}."})

    assert action["label"] == "Fix"
    assert action["kind"] == "install_package"
    assert action["package"] == package
    assert action["command"][:4] == [sys.executable, "-m", "pip", "install"]
    assert action["command"][4:] == command_tail
    assert action["safe_to_run_automatically"] is True


def test_non_package_runtime_warning_has_no_executable_fix():
    action = repair_action_for_check(
        {"name": "NVIDIA GPU visibility", "status": "WARN", "next_step": "Make a GPU visible."}
    )

    assert action["label"] is None
    assert action["kind"] == "guidance"
    assert action["command"] is None
    assert action["safe_to_run_automatically"] is False


def test_runtime_repair_starts_allowlisted_package_job():
    action = repair_action_for_check({"name": "flash_attn import", "status": "WARN"})

    with patch("areno.dashboard.server.STATE.start", side_effect=lambda job: job) as start:
        job = start_runtime_repair(action)

    start.assert_called_once()
    assert job.kind == "runtime-repair"
    assert job.name == "Install flash-attn"
    assert job.command == [sys.executable, "-m", "pip", "install", "flash-attn", "--no-build-isolation"]


def test_runtime_repair_rejects_untrusted_command():
    action = repair_action_for_check({"name": "flash_attn import", "status": "WARN"})
    action["command"] = ["sh", "-c", "echo unsafe"]

    with pytest.raises(ValueError, match="not allowed"):
        start_runtime_repair(action)


def test_sample_media_references_cover_messages_and_source_record(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    audio = tmp_path / "clip.wav"
    image = tmp_path / "frame.png"
    samples = [
        {
            "prompt_messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": str(video)}},
                        {"type": "audio", "url": str(audio)},
                    ],
                }
            ],
            "source_record": {"image_path": str(image)},
        }
    ]

    assert sample_media_references(samples) == {str(video), str(audio), str(image)}


def test_dashboard_only_resolves_media_referenced_by_sample(tmp_path: Path):
    allowed = tmp_path / "clip.mp4"
    blocked = tmp_path / "secret.mp4"
    allowed.write_bytes(b"video")
    blocked.write_bytes(b"secret")
    job = Job(kind="train", name="media", command=[], config={}, metrics_dir=None, cwd=str(tmp_path))
    job.samples = [{"source_record": {"video_path": str(allowed)}}]
    state = DashboardState()

    with patch.object(state, "get_job", return_value=job):
        assert state.resolve_sample_media(job.id, str(allowed)) == allowed
        assert state.resolve_sample_media(job.id, str(blocked)) is None


def test_jsonl_metrics_keep_full_history_and_wait_for_partial_lines(tmp_path):
    import json

    file = tmp_path / "scalars.jsonl"
    file.write_text("".join(json.dumps({"name": "loss", "value": i, "step": i}) + "\n" for i in range(1001)))
    job = Job(kind="train", name="history", command=[], config={}, metrics_dir=str(tmp_path))
    state = DashboardState()
    with patch.object(state, "_load_tensorboard_scalars"):
        state._load_metric_files(job)
        assert len(job.metrics) == 1001
        with file.open("a") as stream:
            stream.write('{"name":"loss","value":1001,"step":1001}')
        state._load_metric_files(job)
        assert len(job.metrics) == 1001
        with file.open("a") as stream:
            stream.write("\n")
        state._load_metric_files(job)
        assert len(job.metrics) == 1002
        state._load_metric_files(job)
        assert len(job.metrics) == 1002


def test_nonfinite_metrics_do_not_break_json_responses():
    state = DashboardState()
    job = Job(kind="train", name="finite", command=[], config={}, metrics_dir=None)
    for value in (float("nan"), float("inf"), -float("inf")):
        state._add_metric(job, "loss", value, 1)
    assert job.metrics == []


@pytest.mark.parametrize("status", ["stopped", "exited", "failed", "succeeded"])
def test_terminal_time_survives_updates_and_state_reload(status):
    job = Job(kind="train", name="elapsed", command=[], config={}, metrics_dir=None)
    with patch("areno.dashboard.server.now", return_value="2026-09-17T00:01:00+00:00"):
        job.status = status
    job.updated_at = "2026-09-17T01:00:00+00:00"
    with patch("areno.dashboard.server.now", return_value="2026-09-17T02:00:00+00:00"):
        job.status = status
        restored = Job.from_json(job.to_json())
    assert restored.finished_at == "2026-09-17T00:01:00+00:00"
    assert restored.to_summary_json()["finished_at"] == restored.finished_at


def test_legacy_terminal_job_uses_saved_update_time():
    job = Job.from_json({"status": "exited", "updated_at": "2026-09-17T00:01:00+00:00"})
    assert job.finished_at == "2026-09-17T00:01:00+00:00"

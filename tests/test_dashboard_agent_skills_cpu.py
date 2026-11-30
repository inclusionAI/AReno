import json
import threading
from http.client import HTTPConnection

import pytest

from areno.dashboard import server
from areno.dashboard.agent_skills import AgentSkillLibrary, run_agent_shell


def test_skill_catalog_loads_checkout_and_persists_custom_skills(tmp_path):
    repository = tmp_path / "repo"
    directory = repository / ".agents" / "skills" / "inspect-task"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        "---\nname: inspect-task\ndescription: Inspect the task.\n---\n# Instructions\n"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    library = AgentSkillLibrary(workspace, repository)
    assert [item["id"] for item in library.list()] == ["repo/inspect-task"]
    assert library.load("repo/inspect-task")["repository"] == str(repository.resolve())
    created = library.create("check-metrics", "Read: metrics", "Use fetch_metric.")
    assert created["description"] == "Read: metrics"
    assert AgentSkillLibrary(workspace, repository).load(created["id"]) == created
    with pytest.raises(ValueError, match="already exists"):
        library.create("check-metrics", "Changed", "New instructions")
    with pytest.raises(ValueError, match="Invalid"):
        library.load("custom/../inspect-task")


def test_shell_reports_failure_timeout_and_bounded_output(tmp_path):
    failure = run_agent_shell("printf 'stdout'; printf 'stderr' >&2; exit 3", tmp_path)
    assert failure["output"] == "stdoutstderr"
    assert not failure["ok"] and failure["exit_code"] == 3
    truncated = run_agent_shell("head -c 60000 /dev/zero", tmp_path)
    assert truncated["ok"] and truncated["truncated"] and len(truncated["output"]) == 48 * 1024
    assert run_agent_shell("sleep 3", tmp_path, timeout=1)["timed_out"]


@pytest.mark.parametrize(
    ("mode", "same_origin", "approved", "stop", "expected"),
    [
        ("ask", True, True, False, True),
        ("ask", True, False, False, False),
        ("ask", True, False, True, False),
        ("auto", True, None, False, True),
        ("auto", False, None, False, False),
    ],
)
def test_stream_respects_shell_mode(tmp_path, monkeypatch, mode, same_origin, approved, stop, expected):
    monkeypatch.setenv("ARENO_DASHBOARD_ALLOW_SHELL", "1")
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server.STATE, "get_job", lambda _: None)
    library = AgentSkillLibrary(tmp_path, tmp_path)
    skill = library.create("check-shell", "Test shell use.", "Run the command only for the current task.")
    monkeypatch.setattr(server, "AGENT_SKILLS", library)

    def fake_provider(_url, _key, body, *, round_index, stop):
        if round_index:
            yield {"type": "content_delta", "content": "Done."}
            return {"content": "Done."}
        assert "Run the command only for the current task." in body["messages"][-1]["content"]
        assert ("run_shell" in [tool["function"]["name"] for tool in body["tools"]]) == same_origin
        yield {"type": "content_delta", "content": "Checking."}
        return {
            "tool_calls": [
                {
                    "id": "tool-1",
                    "function": {"name": "run_shell", "arguments": json.dumps({"command": "printf verified > marker"})},
                }
            ]
        }

    monkeypatch.setattr(server, "stream_chat_completion", fake_provider)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        port = httpd.server_port
        origin = f"http://127.0.0.1:{port}"
        payload = {
            "request_id": "a" * 32,
            "prompt": "Run the skill",
            "skill_ids": [skill["id"]],
            "shell_mode": mode,
            "provider": {"base_url": "http://mock-provider", "api_key": "test"},
        }
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request(
                "POST",
                "/api/agent/stream",
                json.dumps(payload),
                {"Origin": origin if same_origin else "http://another-origin", "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if not same_origin:
                assert response.status == 403
                assert not (tmp_path / "marker").exists()
                return
            events = []
            while line := response.readline():
                event = json.loads(line)
                events.append(event)
                if event["type"] == "shell_approval":
                    assert not (tmp_path / "marker").exists()
                    approval_connection = HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        approval_connection.request(
                            "POST",
                            "/api/agent/stop" if stop else "/api/agent/shell/approval",
                            json.dumps(
                                {"id": payload["request_id"]}
                                if stop
                                else {"id": event["approval"]["id"], "approved": approved}
                            ),
                            {"Origin": origin, "Content-Type": "application/json"},
                        )
                        assert approval_connection.getresponse().status == 200
                    finally:
                        approval_connection.close()
            assert any(e["type"] == "shell_approval" for e in events) == (approved is not None)
            results = [event["tool_result"] for event in events if event["type"] == "tool_result"]
            assert [result["ok"] for result in results] == ([] if stop else [expected])
            assert (tmp_path / "marker").exists() == expected
        finally:
            connection.close()
            httpd.shutdown()
            thread.join()

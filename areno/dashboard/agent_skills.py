"""Dashboard skill discovery and local assistant shell execution."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import secrets
import selectors
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

_SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_MAX_SKILL_BYTES = 32 * 1024
_MAX_OUTPUT_BYTES = 48 * 1024


def _valid_name(name: str) -> bool:
    return len(name) <= 64 and _SKILL_NAME.fullmatch(name) is not None


class AgentSkillLibrary:
    def __init__(self, workspace: Path, source_root: Path):
        workspace, source_root = workspace.resolve(), source_root.resolve()
        self.repository = workspace if (workspace / ".agents" / "skills").is_dir() else source_root
        self.roots = {
            "repo": self.repository / ".agents" / "skills",
            "custom": workspace / ".areno-dashboard-skills",
        }

    def load(self, skill_id: str) -> dict:
        source, _, name = skill_id.partition("/")
        root = self.roots.get(source)
        if root is None or not _valid_name(name):
            raise ValueError("Invalid skill ID.")
        path = root / name / "SKILL.md"
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Skill not found: {skill_id}")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_SKILL_BYTES + 1)
        if len(raw) > _MAX_SKILL_BYTES:
            raise ValueError(f"Skill exceeds {_MAX_SKILL_BYTES} bytes.")
        content = raw.decode("utf-8")
        frontmatter = content.split("\n---", 1)[0] if content.startswith("---\n") else ""
        match = re.search(r"^description:[ \t]*(.*)$", frontmatter, re.MULTILINE)
        description = match.group(1).strip() if match else ""
        if description.startswith('"'):
            try:
                description = json.loads(description)
            except json.JSONDecodeError:
                pass
        return {
            "id": skill_id,
            "name": name,
            "description": description,
            "source": source,
            "path": str(path),
            "repository": str(self.repository),
            "content": content,
        }

    def list(self) -> list[dict]:
        records = []
        for source, root in self.roots.items():
            for path in sorted(root.glob("*/SKILL.md")):
                try:
                    record = self.load(f"{source}/{path.parent.name}")
                except (OSError, ValueError):
                    continue
                record.pop("content")
                records.append(record)
        return records

    def create(self, name: str, description: str, instructions: str) -> dict:
        if not _valid_name(name):
            raise ValueError("Use a skill name of up to 64 lowercase letters, numbers, and hyphens.")
        description = " ".join(description.split())
        if not description or len(description) > 500 or not instructions.strip():
            raise ValueError("A description of up to 500 characters and instructions are required.")
        content = f"---\nname: {name}\ndescription: {json.dumps(description, ensure_ascii=False)}\n---\n\n{instructions.strip()}\n"
        if len(content.encode()) > _MAX_SKILL_BYTES:
            raise ValueError(f"Skill exceeds {_MAX_SKILL_BYTES} bytes.")
        root = self.roots["custom"]
        directory = root / name
        if directory.resolve() != directory:
            raise ValueError("Skill location must be inside the dashboard workspace.")
        root.mkdir(exist_ok=True)
        try:
            directory.mkdir()
        except FileExistsError:
            raise ValueError(f"Custom skill '{name}' already exists.") from None
        path = directory / "SKILL.md"
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
        except OSError:
            if path.is_file():
                path.unlink()
            directory.rmdir()
            raise
        return self.load(f"custom/{name}")


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def shell_available(bind_host: str, client_host: str, host: str, port: int) -> bool:
    try:
        address = urlsplit(f"http://{host}")
        valid_host = (
            _loopback(address.hostname or "")
            and (address.port or 80) == port
            and not (address.username or address.path or address.query or address.fragment)
        )
    except ValueError:
        return False
    return (
        os.environ.get("ARENO_DASHBOARD_ALLOW_SHELL") == "1"
        and _loopback(bind_host)
        and _loopback(client_host)
        and valid_host
    )


@dataclass
class ShellApproval:
    ready: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


class ShellApprovals:
    def __init__(self):
        self._waiting: dict[str, ShellApproval] = {}
        self._lock = threading.Lock()

    def request(self) -> tuple[str, ShellApproval]:
        approval_id, approval = secrets.token_urlsafe(24), ShellApproval()
        with self._lock:
            self._waiting[approval_id] = approval
        return approval_id, approval

    def decide(self, approval_id: str, approved: bool) -> bool:
        with self._lock:
            approval = self._waiting.get(approval_id)
            if approval is None or approval.ready.is_set():
                return False
            approval.approved = approved
            approval.ready.set()
            return True

    def discard(self, approval_id: str) -> None:
        with self._lock:
            self._waiting.pop(approval_id, None)


def run_agent_shell(command: str, cwd: Path, timeout: int = 30) -> dict:
    if not command.strip() or len(command) > 16_384:
        raise ValueError("A shell command of up to 16,384 characters is required.")
    if not 1 <= timeout <= 120:
        raise ValueError("Shell timeout must be between 1 and 120 seconds.")
    deadline = time.monotonic() + timeout
    output = bytearray()
    truncated = False
    timed_out = False
    with subprocess.Popen(
        ["/bin/sh", "-c", command],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if not selector.select(left):
                        continue
                    block = os.read(process.stdout.fileno(), 4096)
                    if not block:
                        break
                    available = _MAX_OUTPUT_BYTES - len(output)
                    output.extend(block[:available])
                    truncated |= len(block) > available
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return {
        "command": command,
        "cwd": str(cwd),
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "truncated": truncated,
        "output": output.decode("utf-8", errors="replace"),
        "ok": not timed_out and process.returncode == 0,
    }

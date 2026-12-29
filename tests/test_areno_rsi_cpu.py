"""Exercise the Bash bootstrap with a disposable CLI and no network services beyond loopback."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "areno-rsi"


def test_rsi_goal_extension():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Pi uses Node 22+")
    subprocess.run([node, "--test", Path(__file__).with_name("rsi_goal.test.mjs")], check=True, timeout=20)


@pytest.mark.parametrize("hub", ["modelscope", "hf"])
@pytest.mark.parametrize("disable_thinking", [False, True])
def test_rsi_dry_run(tmp_path, hub, disable_thinking, monkeypatch):
    monkeypatch.setenv("ARENO_DISABLE_THINKING", "0")
    args = [] if hub == "modelscope" else ["--model-hub", hub]
    if disable_thinking:
        args.append("--disable-thinking")
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run", "--no-install", "--ckpt", "a/b", "--prompt", "hello", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"hub={hub} ckpt=a/b" in result.stdout and not list(tmp_path.iterdir())
    assert "Pi goal mode=1" in result.stdout
    assert "--tp-size 1 --world-size 1 --max-running-prompts 2 " in result.stdout
    assert ("--disable-thinking" in result.stdout) == disable_thinking


def test_rsi_disable_thinking_from_env(monkeypatch):
    monkeypatch.setenv("ARENO_DISABLE_THINKING", "1")
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run", "--offline", "--ckpt", "a/b", "--prompt", "hi"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("--disable-thinking") == 1


def test_rsi_world_size_defaults_to_tp_size():
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run", "--no-install", "--ckpt", "a/b", "--prompt", "hi", "--tp-size", "4"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--tp-size 4 --world-size 4 --max-running-prompts 2 " in result.stdout


def test_rsi_offline_dry_run_skips_git(tmp_path):
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\ntouch "$HOME/git-called"\nexit 1\n')
    git.chmod(0o700)
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--offline", "--dry-run", "--ckpt", "a/b", "--prompt", "hi"],
        env=dict(os.environ, HOME=str(tmp_path), PATH=f"{tmp_path}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Offline" in result.stdout and "pip install" not in result.stdout
    assert not (tmp_path / "git-called").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--tp-size", "0"],
        ["--world-size", "-2"],
        ["--max-running-prompts", "1.5"],
        ["--world-size", "3", "--tp-size", "2"],
    ],
)
def test_rsi_rejects_invalid_serve_sizes(args):
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run", "--no-install", "--ckpt", "a/b", "--prompt", "hi", *args],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and args[0] in result.stderr


@pytest.fixture
def main_remote(tmp_path):
    # Exercise Git and editable-install metadata without contacting GitHub.
    source = tmp_path / "upstream repo"
    source.mkdir()
    for name in (
        "pyproject.toml",
        "scripts/rsi-goal.mjs",
        "areno/cli/serve_train.py",
        ".agents/skills/areno-serve-train/SKILL.md",
        ".agents/skills/areno-serve-eval/scripts/eval.py",
        ".agents/skills/areno-rsi-dataset-prepare/SKILL.md",
        ".agents/skills/areno-rsi-dataset-prepare/scripts/prepare.py",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).touch()
    env = dict(
        HOME=str(tmp_path),
        PATH="/usr/bin:/bin",
        PYTHON=sys.executable,
        PYTHONPATH=str(tmp_path),
        ARENO_RSI_HOME=str(tmp_path / "cache"),
        GIT_ALLOW_PROTOCOL="file",
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0=f"url.{source.as_uri()}.insteadOf",
        GIT_CONFIG_VALUE_0="https://github.com/inclusionAI/AReno.git",
    )

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=source, env=env, text=True).strip()

    git("init", "-b", "main")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "test")
    metadata = tmp_path / "areno-0.12.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: areno\nVersion: 0.12.0\n")
    return source, env, metadata, git("rev-parse", "HEAD")


@pytest.mark.parametrize("origin", ["editable", "git", "older", "unknown"])
def test_rsi_compares_installed_commit_to_branch(tmp_path, main_remote, origin):
    source, env, metadata, sha = main_remote
    if origin == "editable":
        info = {"dir_info": {"editable": True}, "url": source.as_uri()}
    else:
        info = {"vcs_info": {"vcs": "git", "commit_id": sha if origin == "git" else "1" * 40}}
    if origin != "unknown":
        (metadata / "direct_url.json").write_text(json.dumps(info))
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run", "--ckpt", "a/b", "--prompt", "hello"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"main={sha}" in result.stdout
    assert ("pip install" in result.stdout) == (origin in {"older", "unknown"})
    assert not (tmp_path / "cache").exists()


def test_rsi_installs_pi_once_without_user_input(tmp_path, main_remote):
    _, env, _, sha = main_remote
    tools = tmp_path / "bin"
    tools.mkdir()
    scripts = {
        "node": "exit 0",
        "npm": "exit 1",
        "pi": "exit 1",  # Incompatible command on PATH.
        "python": f"""if [ "$1" = -m ]; then
    test "$*" = "-m pip install -e . --no-build-isolation" || exit 1
    test -f pyproject.toml || exit 1
    exit 42
fi
exec "{sys.executable}" "$@"
""",
        "curl": """case "$*" in *https://pi.dev/install.sh*) ;; *) exit 1;; esac
while [ "$1" != -o ]; do shift; done
echo install >> "$HOME/downloads"
cat > "$2" <<'INSTALL'
set -eu
test ! -t 0
printf '#!/bin/sh\\necho --no-mcp --skill --offline --extension\\n' > "$PI_CODING_AGENT_DIR/bin/pi"
chmod +x "$PI_CODING_AGENT_DIR/bin/pi"
INSTALL""",
    }
    for name, body in scripts.items():
        (tools / name).write_text("#!/bin/sh\n" + body + "\n")
        (tools / name).chmod(0o700)
    env.update(
        PATH=f"{tools}:/usr/bin:/bin",
        PYTHON=str(tools / "python"),
    )
    for _ in range(2):
        result = subprocess.run(
            ["bash", str(LAUNCHER), "--ckpt", "a/b", "--prompt", "hello"],
            cwd=tmp_path,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 42, result.stderr  # Intercept pip in the selected environment.
        assert "cache/pi/bin/pi" in result.stdout
    assert (tmp_path / "downloads").read_text() == "install\n"
    assert (tmp_path / "cache/sources" / sha / "pyproject.toml").exists()


@pytest.mark.parametrize(
    "mode,applied,from_file",
    [
        ("pipe", True, False),
        ("pipe", False, True),
        ("print", True, True),
        ("interactive", True, False),
        ("interactive", False, True),
        ("empty", False, False),
        ("skill", False, False),
        ("goal", False, False),
        ("plain", False, False),
        ("paused", False, False),
    ],
)
@pytest.mark.parametrize("disable_thinking", [False, True])
def test_rsi_launch_and_check_real_status(tmp_path, mode, applied, from_file, disable_thinking, monkeypatch):
    monkeypatch.delenv("ARENO_TRAIN_MAX_UPDATES", raising=False)
    monkeypatch.delenv("ARENO_DISABLE_THINKING", raising=False)
    root = tmp_path / "source with spaces"
    cli = root / "areno/cli"
    cli.mkdir(parents=True)
    shutil.copy(LAUNCHER, root)
    (root / "scripts").mkdir()
    shutil.copy(LAUNCHER.parent / "scripts/rsi-goal.mjs", root / "scripts")
    for name in [
        "areno/__init__.py",
        "areno/cli/__init__.py",
        "areno/cli/serve_train.py",
        ".agents/skills/areno-serve-train/SKILL.md",
        ".agents/skills/areno-debug-runtime/SKILL.md",
        ".agents/skills/areno-serve-eval/SKILL.md",
        ".agents/skills/areno-serve-eval/scripts/eval.py",
        ".agents/skills/areno-rsi-dataset-prepare/SKILL.md",
        ".agents/skills/areno-rsi-dataset-prepare/scripts/prepare.py",
    ]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    (cli / "model_refs.py").write_text("""
import sys
from pathlib import Path
def resolve_model_ref(model, model_hub):
    assert (model, model_hub) == ("org/ckpt", "modelscope")
    print("Downloading 1/1", file=sys.stderr)
    Path("resolved").mkdir()
    return "resolved"
""")
    (root / "modelscope.py").write_text("""
from pathlib import Path
def snapshot_download(ref, *, local_files_only):
    assert ref == "org/ckpt" and local_files_only is True
    Path("resolved").mkdir()
    return "resolved"
""")
    (cli / "main.py").write_text("""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
def arg(key):
    return sys.argv[sys.argv.index(key) + 1]
assert sys.argv[1] == "serve" and arg("--host") == "127.0.0.1"
sizes = ["--tp-size", "--world-size", "--max-running-prompts"]
assert all(sys.argv.count(flag) == 1 for flag in sizes)
assert [arg(flag) for flag in sizes] == os.environ["EXPECT_SERVE_SIZES"].split()
assert sys.argv.count("--disable-thinking") == int(os.environ["EXPECT_DISABLE_THINKING"])
assert os.environ["ARENO_DISABLE_THINKING"] == os.environ["EXPECT_DISABLE_THINKING"]
assert arg("--model-path") == str(Path("resolved").resolve())
assert "ARENO_TRAIN_MAX_UPDATES" not in os.environ
assert os.environ["ARENO_TRAIN_AUTOSAVE"] == "1"
ckpt = Path(os.environ["ARENO_TRAIN_DIR"]) / "peft"
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/train/status"
        assert self.headers["Authorization"] == "Bearer " + os.environ["ARENO_TRAIN_TOKEN"]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(dict(pid=os.getpid(), model=arg("--model-path"), context=32768,
            version=int(ckpt.exists()), checkpoint=str(ckpt) if ckpt.exists() else None)).encode())
HTTPServer(("127.0.0.1", int(arg("--port"))), Handler).serve_forever()
""")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # The pi.dev launcher can depend on a runtime under the caller's HOME.
    node = tmp_path / ".local/share/pi-node/current/bin/node"
    node.parent.mkdir(parents=True)
    node.write_text("#!/bin/sh\nexit 0\n")
    node.chmod(0o700)
    (bin_dir / "pi").write_text(
        f"#!{sys.executable}\n"
        + """
import os, sys, json, shutil
from pathlib import Path
agent = Path(os.environ["PI_CODING_AGENT_DIR"])
assert Path(shutil.which("node")) == agent.parents[3] / ".local/share/pi-node/current/bin/node"
if sys.argv[1:] == ["--help"]:
    print("--no-mcp --skill --offline --extension")
    sys.exit(0)
models = json.loads((agent / "models.json").read_text())
assert models["providers"]["areno"]["baseUrl"] == os.environ["ARENO_TRAIN_URL"] + "/v1"
assert sys.argv[sys.argv.index("--model")+1] == "areno/policy"
assert "--disable-thinking" not in sys.argv and sys.argv[sys.argv.index("--thinking")+1] == "off"
(agent.parent / "pi-thinking.txt").write_text(os.environ["ARENO_DISABLE_THINKING"])
assert not {"--tp-size", "--world-size", "--max-running-prompts"}.intersection(sys.argv)
assert "--append-system-prompt" not in sys.argv and "--system-prompt" not in sys.argv
skills = Path(sys.argv[sys.argv.index("--skill") + 1])
assert skills.is_absolute()
assert Path(os.environ["ARENO_DATASET_SCRIPT"]) == skills / "areno-rsi-dataset-prepare/scripts/prepare.py"
assert Path(os.environ["ARENO_EVAL_SCRIPT"]) == skills / "areno-serve-eval/scripts/eval.py"
assert Path(os.environ["ARENO_SAVE_SCRIPT"]) == skills / "areno-serve-save/scripts/save.py"
assert Path(os.environ["ARENO_EVAL_LOG"]) == agent.parent / "eval-results.jsonl"
assert (skills / "areno-debug-runtime/SKILL.md").is_file()
assert Path(os.environ["SKILL_DIR"]) == skills / "areno-serve-train"
assert (skills / "areno-serve-train/SKILL.md").is_file()
assert not os.getenv("HF_TOKEN") and not os.getenv("ARENO_VLM_API_KEY")
if "--print" in sys.argv:
    prompt = sys.stdin.buffer.read()
else:
    assert sys.stdin.isatty() and sys.stdout.isatty()
    assert os.environ["TERM"] == "xterm-256color"
    prompt = sys.argv[-1].encode() if "--" in sys.argv else b""
    assert not prompt.startswith(b"@")
    assert input() == "follow-up"
    print("interactive response")
hook = Path(sys.argv[sys.argv.index("--extension")+1])
assert hook == skills.parents[1] / "scripts/rsi-goal.mjs" and hook.is_file()
assert "--no-extensions" in sys.argv and "--offline" in sys.argv
enabled = os.environ["ARENO_RSI_GOAL"] == "1"
assert ("rsi_goal" in sys.argv[sys.argv.index("--tools")+1].split(",")) == enabled
if prompt:
    assert (agent.parent / "prompt.txt").read_bytes() == prompt
    instructions = prompt.decode()
else:
    instructions = (agent / "prefix.txt").read_text()
assert ("rsi_goal tool" in instructions) == enabled
if enabled:
    status = "paused" if b"pause here" in prompt else "reached"
    (agent.parent / "goal.json").write_text(json.dumps({"status": status}))
endpoint = models["providers"]["areno"]["baseUrl"] + "/chat/completions"
assert f"POST {endpoint}" in instructions and "choices[0].message.content" in instructions
assert os.environ["ARENO_TRAIN_TOKEN"] not in instructions
(agent.parent / "received.txt").write_bytes(prompt)
if b"apply update" in prompt:
    adapter = agent.parent/"checkpoints/peft"
    adapter.mkdir()
    (adapter/"adapter_config.json").touch()
    (adapter/"adapter_model.safetensors").touch()
    if "--print" in sys.argv:
        import urllib.request
        req = urllib.request.Request(os.environ["ARENO_TRAIN_URL"] + "/train/status",
            headers={"Authorization": "Bearer " + os.environ["ARENO_TRAIN_TOKEN"]})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req) as resp:
            state = json.load(resp)
        with open(os.environ["ARENO_EVAL_LOG"], "w") as results:
            for version in (0, 1):
                print(json.dumps(dict(state, version=version, score=version/2)), file=results)
"""
    )
    for cmd in bin_dir.iterdir():
        cmd.chmod(0o700)
    goal = tmp_path / "goal.txt"
    prompt = ("@example" if from_file else "--help") + " 中文 $(touch injected)\n"
    prompt += ("apply update" if applied else "do nothing") + "\n\n"
    if mode == "skill":
        prompt = "/skill:areno-serve-train Read the training skill"
    if mode == "paused":
        prompt = "pause here"
    goal.write_text(prompt)
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        XDG_DATA_HOME=str(tmp_path / ".local/share"),
        ARENO_RSI_HOME=str(tmp_path / "cache"),
        PYTHON=sys.executable,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        HF_TOKEN="private",
        ARENO_VLM_API_KEY="private",
        ARENO_RSI_START_TIMEOUT="5",
        EXPECT_DISABLE_THINKING=str(int(disable_thinking)),
        EXPECT_SERVE_SIZES="1 8 16" if from_file else "1 1 2",
        TERM="xterm-256color",
    )
    setup = "--offline" if mode in {"print", "goal", "plain", "paused"} else "--no-install"
    args = ["bash", str(root / "areno-rsi"), setup, "--ckpt", "org/ckpt"]
    if from_file:
        args.extend(["--world-size", "8", "--tp-size", "1", "--max-running-prompts", "16"])
    if mode == "empty":
        prompt = ""
    elif mode == "goal":
        args.extend(["--goal", prompt])
    else:
        args.extend(["--prompt-file", str(goal)] if from_file else ["--prompt", prompt])
    if mode == "plain":
        args.append("--no-goal")
    if mode == "print":
        args.append("--print")
    if disable_thinking:
        args.append("--disable-thinking")
    if mode in {"pipe", "goal", "plain", "paused"}:
        result = subprocess.run(args, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=15)
        output = result.stdout
    else:
        master, slave = os.openpty()
        try:
            os.write(master, b"follow-up\n")
            result = subprocess.run(
                args, cwd=tmp_path, env=env, stdin=slave, stdout=slave, stderr=subprocess.PIPE, text=True, timeout=15
            )
            output = os.read(master, 8192).decode()
        finally:
            os.close(master)
            os.close(slave)
        if mode != "print":
            assert "interactive response" in output, result.stderr
    if mode == "paused":
        assert result.returncode != 0 and "RSI goal unfinished" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    assert "[ModelScope] Resolving checkpoint org/ckpt" in output
    assert "[ModelScope] Checkpoint ready at" in output
    assert ("Downloading 1/1" in result.stderr) == (setup == "--no-install")
    assert bool(list(tmp_path.glob("runs/rsi/run.*/pi.log"))) == (mode in {"print", "pipe", "goal", "plain", "paused"})
    run = next(tmp_path.glob("runs/rsi/run.*"))
    assert (run / "pi-thinking.txt").read_text() == str(int(disable_thinking))
    received = (run / "received.txt").read_text()
    if mode == "empty":
        assert received == ""
        instructions = (run / "agent/prefix.txt").read_text()
    else:
        if mode == "skill":
            command, prompt = prompt.split(" ", 1)
            assert received.startswith(command + " ")
            received = received.removeprefix(command + " ")
        instructions, request = received.split("User request\n", 1)
        assert request == prompt
    assert instructions.startswith("You are the live model") and "your own weights" in instructions
    assert "checkpoint is already loaded" in instructions and "Never run areno serve or areno train" in instructions
    assert "SKILL.md" in instructions
    names = ["areno-rsi-dataset-prepare", "areno-serve-eval", "areno-serve-train", "areno-serve-save"]
    positions = [instructions.index(f"{name} skill") for name in names]
    assert positions == sorted(positions)
    assert (
        'python3 "$ARENO_DATASET_SCRIPT" init' in instructions
        and 'python3 "$ARENO_DATASET_SCRIPT" extend' in instructions
    )
    assert "If results fall short" in instructions and "by_category" in instructions
    assert "Before the first update" in instructions and "fixed held-out set" in instructions
    assert "v0 is your pre-training baseline" in instructions and "baseline_score even when zero" in instructions
    assert "in this session" in instructions and "train --file block.json" in instructions
    assert "GRPO or GSPO" in instructions and "For SFT only" in instructions
    assert "messages and tools with POST /train/rollout" in instructions
    assert "judge the full assistant message" in instructions
    assert 'python3 "$ARENO_EVAL_SCRIPT" --infer eval.jsonl' in instructions
    assert "tools_sent" in instructions and "choice.message.tool_calls" in instructions
    assert 'python3 "$ARENO_EVAL_SCRIPT" eval.jsonl' in instructions and "POST /save" in instructions
    assert "skills are independent" in instructions and "in any order" in instructions
    assert "Training never triggers evaluation" in instructions
    assert "After every update, explicitly call areno-serve-eval" in instructions
    assert "unchanged scoring and decoding settings" in instructions
    assert "Omit the Bash timeout" in instructions
    assert "compare with the baseline and previous version" in instructions
    state = json.loads(next(tmp_path.glob("runs/rsi/run.*/result.json")).read_text())
    assert ("goal" in state) == (mode != "plain")
    assert state["version"] == int(applied)
    if applied and mode in {"print", "pipe"}:
        assert "Held-out scores: v0=0.0000, v1=0.5000" in output
    assert "no areno-serve-eval result" not in result.stderr
    assert not list(tmp_path.rglob("injected"))
    with pytest.raises(ProcessLookupError):
        os.kill(state["pid"], 0)

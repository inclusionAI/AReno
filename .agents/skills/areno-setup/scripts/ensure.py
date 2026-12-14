"""Reuse AReno, or clone the official source and run its editable pip installer."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ORIGIN = "https://github.com/inclusionAI/AReno.git"
DEFAULT = Path.home() / ".local" / "share" / "areno" / "AReno"


def probe(command: list[str]) -> dict | None:
    result = subprocess.run([*command, "env", "--json"], capture_output=True, text=True, cwd=Path.home())
    if result.returncode:
        return None
    try:
        report = json.loads(result.stdout)
        if report["areno"]["version"] and report["python"]["executable"]:
            return report
    except (ValueError, KeyError, TypeError):
        pass
    return None


def install(source: Path, *, explicit: bool) -> None:
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", ORIGIN, str(source)], check=True)
    elif not explicit:
        remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=source, text=True).strip()
        if remote != ORIGIN:
            raise ValueError(f"unexpected origin in {source}, select a trusted --checkout")
    if not (source / "scripts/install.sh").is_file() or not (source / "areno/cli/main.py").is_file():
        raise ValueError(f"missing AReno installer or CLI in {source}")
    # Let the upstream installer select compatible CUDA, CANN or MLX dependencies.
    env = os.environ.copy()
    env.pop("PYTHON", None)
    if sys.prefix != sys.base_prefix or (Path(sys.prefix) / "conda-meta").is_dir():
        env["PYTHON"] = sys.executable
    subprocess.run(["bash", "scripts/install.sh"], cwd=source, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Never clone or install")
    parser.add_argument("--checkout", type=Path, help="Trusted AReno source to use for a missing installation")
    args = parser.parse_args()
    source = (args.checkout or DEFAULT).expanduser().absolute()
    commands = [[sys.executable, "-m", "areno.cli.main"]]
    cli = shutil.which("areno")
    if cli:
        commands.append([cli])
    managed = source / ".venv/bin/python"
    for attempt in range(2):
        candidates = [[str(managed), "-m", "areno.cli.main"]] if managed.is_file() else []
        for command in commands + candidates:
            report = probe(command)
            if report is None:
                continue
            python = report["python"]["executable"]
            print(
                json.dumps({"python": python, "version": report["areno"]["version"], "installed_now": bool(attempt)}),
                flush=True,
            )
            return subprocess.run([python, "-m", "areno.cli.main", "check"], cwd=Path.home()).returncode
        if args.check_only or attempt:
            parser.exit(1, "No working AReno CLI found in the selected Python, PATH or checkout venv.\n")
        install(source, explicit=args.checkout is not None)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"AReno setup failed: {exc}") from exc

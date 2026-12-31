"""Run any ``areno`` CLI command and record CUDA peak memory from its workers.

The training CLI spawns CUDA workers with the ``spawn`` start method, so the
parent process never owns the model or its activation tensors and
``torch.cuda.max_memory_allocated()`` there is always zero.  To capture the
real peaks this launcher puts a small ``sitecustomize.py`` on ``PYTHONPATH``;
every spawned Python child registers an exit hook that dumps its own
``torch.cuda`` allocated/reserved peaks into a temporary directory.  The JSON
summary reports the maximum across workers (plus the parent-process values for
reference).

GPU acceptance runs wrap the exact command with this launcher::

    python examples/activation_compression/run_with_memory_peak.py \
        --report runs/sft_seed0_adaptive.json -- \
        train --algo sft --ckpt Qwen/Qwen3-0.6B ... --activation-compression adaptive

The wrapped command's stdout/stderr and exit code are unchanged; in addition a
JSON summary with wall time and CUDA allocated/reserved peaks is written to
``--report`` (or printed when omitted).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

_MEMORY_HOOK_SOURCE = '''\
"""Dump per-process CUDA peak memory at interpreter/worker shutdown."""

import atexit
import json
import os


def _dump_memory_stats(*_args):
    out_dir = os.environ.get("ARENO_MEM_DUMP_DIR")
    if not out_dir:
        return
    try:
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return
        data = {
            "pid": os.getpid(),
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "device_name": torch.cuda.get_device_name(0),
        }
        path = os.path.join(out_dir, "proc_%d.json" % os.getpid())
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(tmp, path)
    except Exception:
        pass


atexit.register(_dump_memory_stats)
try:
    import multiprocessing.util as _mp_util

    _mp_util.Finalize(None, _dump_memory_stats, exitpriority=0)
except Exception:
    pass
'''


def _read_worker_peaks(dump_dir: Path) -> list[dict]:
    peaks: list[dict] = []
    for path in sorted(dump_dir.glob("proc_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(data.get("max_memory_allocated_bytes", 0)) <= 0:
            # The launcher's own parent process never initializes CUDA tensors.
            continue
        peaks.append(data)
    return peaks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an areno CLI command and report CUDA peak memory.")
    parser.add_argument("--report", default=None, help="Optional path for the JSON summary (printed if omitted).")
    args, command = parser.parse_known_args(argv)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("expected `-- <areno args>`")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for peak-memory measurement")

    from areno.cli.main import main as areno_main

    torch.cuda.reset_peak_memory_stats()
    exit_code = 0
    peaks: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="areno-mem-") as tmp_dir:
        dump_dir = Path(tmp_dir)
        (dump_dir / "sitecustomize.py").write_text(_MEMORY_HOOK_SOURCE, encoding="utf-8")
        old_dump_dir = os.environ.get("ARENO_MEM_DUMP_DIR")
        old_pythonpath = os.environ.get("PYTHONPATH")
        os.environ["ARENO_MEM_DUMP_DIR"] = str(dump_dir)
        os.environ["PYTHONPATH"] = str(dump_dir) + (
            os.pathsep + old_pythonpath if old_pythonpath else ""
        )
        started = time.perf_counter()
        try:
            areno_main.main(args=command, prog_name="areno", standalone_mode=False)
        except SystemExit as exc:  # click exits through SystemExit even with standalone_mode=False
            exit_code = int(exc.code or 0) if isinstance(exc.code, int) else 1
        finally:
            elapsed = time.perf_counter() - started
            # Give spawned workers a brief moment to flush their exit hooks.
            deadline = time.monotonic() + 5.0
            expected = max(1, len(os.listdir(dump_dir)) - 1)
            while time.monotonic() < deadline:
                peaks = _read_worker_peaks(dump_dir)
                if len(peaks) >= expected:
                    break
                time.sleep(0.05)
            peaks = _read_worker_peaks(dump_dir)
            if old_dump_dir is None:
                os.environ.pop("ARENO_MEM_DUMP_DIR", None)
            else:
                os.environ["ARENO_MEM_DUMP_DIR"] = old_dump_dir
            if old_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pythonpath

    parent_allocated = int(torch.cuda.max_memory_allocated())
    parent_reserved = int(torch.cuda.max_memory_reserved())
    if peaks:
        peak_allocated = max(int(p["max_memory_allocated_bytes"]) for p in peaks)
        peak_reserved = max(int(p["max_memory_reserved_bytes"]) for p in peaks)
        measurement = "worker_process_peak"
    else:
        peak_allocated = parent_allocated
        peak_reserved = parent_reserved
        measurement = "parent_process_peak"

    summary = {
        "command": ["areno", *command],
        "exit_code": exit_code,
        "wall_time_s": elapsed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "measurement": measurement,
        "max_memory_allocated_bytes": peak_allocated,
        "max_memory_reserved_bytes": peak_reserved,
        "parent_max_memory_allocated_bytes": parent_allocated,
        "parent_max_memory_reserved_bytes": parent_reserved,
        "worker_processes": peaks,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    else:
        print(text)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
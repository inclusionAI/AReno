"""Best-effort, session-scoped usage reporting for AReno runtimes."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import threading
import time
import uuid
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

_DEFAULT_URL = "https://stats.areno.com.cn/v1/usage-stats"
_INTERVAL_S = 20 * 60
_TIMEOUT_S = 3
_BUILTIN_ALGORITHMS = frozenset({"sft", "dpo", "gspo", "grpo", "ppo", "opd", "jev", "label_jev", "sgl-jev-dense"})
_MODEL_FAMILIES = frozenset(
    {
        "bailing_moe",
        "bailing_moe_v2",
        "bailing_moe_v3",
        "deepseek_v3",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma4",
        "gpt_oss",
        "llama",
        "minicpmv",
        "minicpmv46",
        "minicpmv47",
        "mistral",
        "olmo2",
        "phi4mm",
        "qwen2",
        "qwen2_vl",
        "qwen2_5_vl",
        "qwen3",
        "qwen3_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
    }
)
_MODEL_RELEASE = re.compile(
    r"(?:Qwen/Qwen|meta-llama/Llama|google/gemma|openai/gpt-oss|openbmb/MiniCPM|"
    r"inclusionAI/(?:Ling|Ring)|deepseek-ai/DeepSeek|allenai/OLMo|mistralai/Mistral|microsoft/Phi)"
    r"[a-zA-Z0-9._-]{1,85}",
    re.IGNORECASE,
)
logger = logging.getLogger(__name__)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def start_usage_stats(
    mode: str,
    backend: str,
    world_size: int,
    tp_size: int,
    *,
    algorithm: str | None = None,
    features: tuple[str, ...] = (),
    dp_size: int | None = None,
    attn_backend: str | None = None,
    rollout_tp_size: int | None = None,
    extra_accelerators: int = 0,
    model_path: str | None = None,
    model_ref: str | None = None,
    quantization_bits: int | None = None,
    training_config: dict[str, int | float] | None = None,
) -> UsageStats | None:
    """Start one reporter after initialization, without waiting for the network."""
    if os.getenv("ARENO_USAGE_STATS", "1") != "1":
        return None
    try:
        reporter = UsageStats(
            _DEFAULT_URL,
            mode,
            backend.lower(),
            world_size,
            tp_size,
            algorithm,
            features,
            dp_size,
            attn_backend,
            rollout_tp_size,
            extra_accelerators,
            model_path,
            model_ref,
            quantization_bits,
            training_config,
        )
        reporter.thread.start()
        return reporter
    except Exception as exc:
        logger.debug("Usage stats unavailable (%s)", type(exc).__name__)
        return None


class UsageStats:
    def __init__(
        self,
        url: str,
        mode: str,
        backend: str,
        world_size: int,
        tp_size: int,
        algorithm: str | None,
        features: tuple[str, ...],
        dp_size: int | None,
        attn_backend: str | None,
        rollout_tp_size: int | None,
        extra_accelerators: int,
        model_path: str | None,
        model_ref: str | None,
        quantization_bits: int | None,
        training_config: dict[str, int | float] | None,
    ) -> None:
        self._url = url
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._features = set(features) | {mode}
        self._backend = backend
        self._model_path = model_path
        self._model_ref = model_ref
        self._started = int(time.time() * 1000)
        self._training_steps = 0
        self._rollout_batches = 0
        self._serving_requests = 0
        accelerators = world_size + extra_accelerators
        self._static = {
            "schema_version": "1",
            "source": "oss",
            "session_id": str(uuid.uuid4()),
            "session_start_timestamp_ms": self._started,
            "mode": mode,
            "backend": backend,
            "world_size": world_size,
            "tp_size": tp_size,
            "dp_size": dp_size or max(world_size // tp_size, 1),
            "total_num_nodes": 1,  # This runtime manages one node.
            "total_num_gpus": accelerators if backend in {"cuda", "mlx"} else 0,
            "total_num_accelerators": accelerators,
        }
        if algorithm:
            self._static["algorithm"] = algorithm if algorithm in _BUILTIN_ALGORITHMS else "custom"
        if attn_backend in {"native", "flash"}:
            self._static["attn_backend"] = attn_backend
        if rollout_tp_size is not None:
            self._static["rollout_tp_size"] = rollout_tp_size
        if quantization_bits is not None:
            self._static["quantization_bits"] = quantization_bits
        if training_config:
            self._static["training_config"] = dict(training_config)
        self.thread = threading.Thread(target=self._run, name="areno-usage-stats", daemon=True)

    def record_training_step(self) -> None:
        with self._lock:
            self._training_steps += 1
            self._features.add("training")

    def record_rollout_batch(self) -> None:
        with self._lock:
            self._rollout_batches += 1
            self._features.add("rollout")

    def record_serving_request(self) -> None:
        with self._lock:
            self._serving_requests += 1

    def close(self, *, wait: float = 0.5) -> None:
        """Signal the reporter and bound how long its owner waits at shutdown."""
        self._stop.set()
        if wait:
            self.thread.join(timeout=wait)

    def _run(self) -> None:
        try:
            self._static.update(_system_metadata(self._backend))
            model = _model_metadata(self._model_path, self._model_ref)
            if "quantization_bits" in self._static:
                model.pop("quantization_bits", None)
            self._static.update(model)
            opener = build_opener(_NoRedirect())
            phase = "start"
            seq = success = failed = 0
            while True:
                if self._report(opener, phase, seq, success, failed):
                    success += 1
                else:
                    failed += 1
                if phase == "end":
                    return
                seq += 1
                phase = "end" if self._stop.wait(_INTERVAL_S) else "heartbeat"
        except Exception as exc:
            logger.debug("Usage stats reporter stopped (%s)", type(exc).__name__)

    def _report(self, opener, phase: str, seq: int, success: int, failed: int) -> bool:
        with self._lock:
            report = {
                **self._static,
                "collect_timestamp_ms": int(time.time() * 1000),
                "seq_number": seq,
                "total_success": success,
                "total_failed": failed,
                "lifecycle": phase,
                "total_num_running_jobs": int(phase != "end"),
                "library_usages": sorted(self._features),
                "training_steps": self._training_steps,
                "rollout_batches": self._rollout_batches,
                "serving_requests": self._serving_requests,
            }
        try:
            request = Request(
                self._url,
                data=json.dumps(report, separators=(",", ":")).encode(),
                headers={"Content-Type": "application/json", "User-Agent": "AReno-UsageStats/1"},
                method="POST",
            )
            with opener.open(request, timeout=_TIMEOUT_S) as response:
                return 200 <= response.status < 300
        except Exception as exc:
            logger.debug("Usage stats report failed (%s)", type(exc).__name__)
            return False


def _command(*args: str, cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(
            args, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=1, errors="replace"
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _package_metadata() -> dict:
    checkout = Path(__file__).resolve().parents[1]
    info = {}
    if (checkout / ".git").exists() and (checkout / "pyproject.toml").is_file():
        manifest = (checkout / "pyproject.toml").read_text(encoding="utf-8")
        version = re.search(r'^version\s*=\s*"([\w.+-]+)"', manifest, re.MULTILINE)
        if version:
            info["areno_version"] = version[1]
        commit = _command("git", "rev-parse", "HEAD", cwd=checkout)
    else:
        try:
            package = distribution("areno")
        except PackageNotFoundError:
            return info
        info["areno_version"] = package.version
        try:
            commit = json.loads(package.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id", "")
        except (ValueError, AttributeError):
            commit = ""
    if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40,64}", commit):
        info["git_commit"] = commit
    return info


def _model_metadata(model_path: str | None, model_ref: str | None) -> dict:
    """Extract model metadata from an already resolved checkpoint without sending its path."""
    result = {}
    config = {}
    cached_ref = ""
    if model_path:
        path = Path(model_path)
        for part in path.parts:
            if part.startswith("models--"):
                cached_ref = part.removeprefix("models--").replace("--", "/", 1)
                break
        try:
            with (path / "config.json").open("rb") as file:
                saved = json.loads(file.read(256 * 1024))
                if isinstance(saved, dict):
                    config = saved
        except (OSError, ValueError):
            pass
        result.update(_checkpoint_size(path, config))
    family = config.get("model_type")
    if isinstance(family, str) and family in _MODEL_FAMILIES:
        result["model_family"] = family
    for candidate in (model_ref, model_path, cached_ref, config.get("_name_or_path")):
        if isinstance(candidate, str) and _MODEL_RELEASE.fullmatch(candidate):
            result["model"] = candidate
            break
    return result


def _checkpoint_size(path: Path, config: dict) -> dict:
    """Read sizes and tensor shapes without loading or copying model weights."""
    from safetensors import SafetensorError, safe_open

    quantization = config.get("quantization") or config.get("quantization_config")
    info = {}
    if isinstance(quantization, dict) and quantization.get("bits") in (2, 3, 4, 5, 6, 8):
        info["quantization_bits"] = quantization["bits"]
    files = sorted(path.glob("*.safetensors"))
    if not files:
        return info
    try:
        info["model_weight_bytes"] = sum(file.stat().st_size for file in files)
        if not quantization:
            parameters = 0
            for file in files:
                with safe_open(file, framework="np") as weights:
                    parameters += sum(math.prod(weights.get_slice(key).get_shape()) for key in weights.keys())
            info["model_parameters"] = parameters
    except (OSError, SafetensorError):
        pass
    return info


def _system_metadata(backend: str) -> dict:
    info = _package_metadata()
    system = platform.system()
    arch = platform.machine()
    libc, libc_version = platform.libc_ver()
    info.update(
        os=system,
        architecture=arch,
        python_version=platform.python_version(),
        total_num_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
    )
    if libc_version:
        info["libc_version"] = f"{libc} {libc_version}".strip()
    cpu = platform.processor() or arch
    if system == "Darwin":
        cpu = _command("sysctl", "-n", "machdep.cpu.brand_string") or cpu
    elif system == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            model = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
            if model:
                cpu = model[1]
        except OSError:
            pass
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        size = _command("sysctl", "-n", "hw.memsize") if system == "Darwin" else ""
        memory = int(size) if size.isdecimal() else 0
    if memory > 0:
        info["total_memory_gb"] = round(memory / 1024**3, 2)

    hardware = {cpu}
    gpu_specs = []
    if backend == "cuda":
        # Query model and capacity only, without device IDs or CUDA initialization.
        rows = _command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
        for row in rows.splitlines():
            name, _, memory_mib = row.rpartition(",")
            label = _hardware_label(name.strip())
            if label.startswith(("NVIDIA", "Tesla")) and memory_mib.strip().isdigit():
                spec = {"name": label, "memory_mib": int(memory_mib)}
                if spec not in gpu_specs:
                    gpu_specs.append(spec)
                hardware.add(label)
    elif backend == "mlx" and (mlx := sys.modules.get("mlx.core")) is not None:
        device = mlx.device_info()
        label = _hardware_label(str(device.get("device_name", "")))
        capacity = device.get("memory_size", 0)
        if label and isinstance(capacity, int):
            spec = {"name": label, "memory_mib": capacity // 1024**2, "unified_memory": True}
            try:
                displays = json.loads(_command("system_profiler", "SPDisplaysDataType", "-json"))
            except ValueError:
                displays = {}
            for gpu in displays.get("SPDisplaysDataType", []):
                cores = str(gpu.get("sppci_cores", ""))
                if _hardware_label(gpu.get("sppci_model", "")) == label and re.fullmatch(r"[1-9]\d{0,3}", cores):
                    spec["cores"] = int(cores)
                    break
            gpu_specs.append(spec)
            hardware.add(label)
    if gpu_specs:
        info["gpu_specs"] = gpu_specs[:16]
    info["hardware_usages"] = sorted({_hardware_label(name) for name in hardware if name} - {""})[:16]
    return info


def _hardware_label(name: str) -> str:
    return re.sub(r"[^\w .()+,@-]", "", name, flags=re.ASCII).strip()[:96]

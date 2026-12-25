from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from areno.accel import _extension
from areno.cli import diagnostics
from areno.cli.main import main


def _ready_report(tmp_path: str) -> dict:
    return {
        "areno": {"version": "0.1.0"},
        "python": {"version": "3.11.0", "executable": "/python"},
        "platform": {"system": "Linux", "release": "6.0", "machine": "x86_64", "platform": "Linux"},
        "torch": {
            "imported": True,
            "error": None,
            "version": "2.6.0",
            "cuda_build": "12.4",
            "cuda_runtime": "12.4.0",
            "cuda_runtime_error": None,
            "cuda_available": True,
            "device_count": 1,
            "gpus": [{"index": 0, "name": "NVIDIA H100", "capability": "9.0"}],
        },
        "cuda": {
            "cuda_home": "/usr/local/cuda",
            "inferred_cuda_home": "/usr/local/cuda",
            "nvcc": {"path": "/usr/local/cuda/bin/nvcc", "version": "release 12.4"},
            "driver": {"path": "/usr/bin/nvidia-smi", "driver_version": "550.0", "cuda_version": "12.4", "error": None},
        },
        "gpus": [{"index": 0, "name": "NVIDIA H100", "capability": "9.0"}],
        "dependencies": {
            "flash_attn": {
                "distribution": "flash-attn",
                "module": "flash_attn",
                "version": "2.7.0",
                "imported": True,
                "error": None,
            },
            "flash_linear_attention": {
                "distribution": "flash-linear-attention",
                "module": "fla",
                "version": "0.2.0",
                "imported": True,
                "error": None,
            },
            "areno_accel": {
                "distribution": None,
                "module": "areno.accel._areno_accel",
                "version": None,
                "imported": True,
                "error": None,
            },
        },
        "install": {"build_ext_disabled": False},
        "env": {"CUDA_HOME": "/usr/local/cuda", "MAX_JOBS": "8"},
        "paths": {"metrics_log_dir": tmp_path, "hf_cache": tmp_path},
    }


def _mlx_report(tmp_path: str) -> dict:
    report = _ready_report(tmp_path)
    report["platform"].update(system="Darwin", machine="arm64", platform="macOS")
    for key in ("torch", "cuda", "gpus"):
        del report[key]
    report["dependencies"] = {
        name: {"distribution": distribution, "version": "1.0", "imported": True, "error": None}
        for name, distribution in (("mlx", "mlx"), ("mlx_lm", "mlx-lm"), ("mlx_vlm", "mlx-vlm"))
    }
    report["metal"] = {"available": True, "error": None}
    report["install"]["build_ext_disabled"] = True
    return report


def _terminal_check(report: dict, *, verbose: bool = False, color: bool = False) -> tuple[bool, str]:
    with (
        redirect_stdout(io.StringIO()) as output,
        patch.dict(os.environ, {"NO_COLOR": "" if color else "1", "TERM": "xterm"}),
        patch.object(output, "isatty", return_value=True),
        patch.object(diagnostics, "collect_env", return_value=report),
    ):
        ready = diagnostics.check_runtime(verbose=verbose)
    return ready, output.getvalue()


class CliDiagnosticsTest(unittest.TestCase):
    def test_terminal_check_links_to_training_quickstart_only_when_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _mlx_report(tmp)
            ready, output = _terminal_check(report)
            self.assertTrue(ready)
            self.assertEqual(
                output,
                "AReno v0.1.0 is ready! 🎉\n\n"
                "✓ Apple Silicon · MLX 1.0\n"
                "✓ Metal available\n"
                "✓ Cache and logs writable\n\n"
                "Get started with your first local training\n"
                "  https://asystem-ai.io/docs/areno/getting-started/quickstart.html\n\n"
                "Run `areno check -v` for detailed diagnostics.\n",
            )
            self.assertIn("\x1b[", _terminal_check(report, color=True)[1])

            ready, verbose = _terminal_check(report, verbose=True)
            self.assertTrue(ready)
            self.assertIn("OK   MLX Metal availability", verbose)
            self.assertNotIn("quickstart.html", verbose)
            self.assertNotIn("areno check -v", verbose)

            report["metal"]["available"] = False
            ready, failed = _terminal_check(report)
            self.assertFalse(ready)
            self.assertIn("✗ AReno setup is incomplete", failed)
            self.assertIn("Metal-enabled MLX", failed)
            self.assertNotIn("quickstart.html", failed)
            self.assertNotIn("✓ Metal available", failed)

    def test_terminal_mlx_gives_targeted_fixes_for_missing_packages(self):
        requirements = (Path(__file__).resolve().parents[1] / "requirements" / "default.txt").read_text().splitlines()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(diagnostics.importlib_metadata, "requires", return_value=requirements),
        ):
            report = _mlx_report(tmp)
            report["dependencies"]["mlx_vlm"].update(
                imported=False, version=None, error="ModuleNotFoundError: No module named 'mlx_vlm'"
            )
            ready, warning = _terminal_check(report)
            self.assertTrue(ready)
            self.assertIn("⚠ AReno is ready for text models", warning)
            self.assertIn("Image input needs mlx-vlm.", warning)
            self.assertNotIn("quickstart.html", warning)
            self.assertIn("python -m pip install 'mlx-vlm>=0.6.14'\n  areno check", warning)
            self.assertTrue(warning.endswith("Run `areno check -v` for detailed diagnostics.\n"))
            self.assertNotIn("ModuleNotFoundError", warning)
            self.assertNotIn("🎉", warning)

            report["dependencies"]["mlx_lm"].update(
                imported=False, version=None, error="ModuleNotFoundError: No module named 'mlx_lm'"
            )
            ready, failure = _terminal_check(report)
            self.assertFalse(ready)
            self.assertIn("The active environment is missing mlx-lm.", failure)
            self.assertIn("python -m pip install 'mlx-lm>=0.31.3'\n  areno check", failure)
            self.assertTrue(failure.endswith("Run `areno check -v` for detailed diagnostics.\n"))
            self.assertNotIn("mlx-vlm", failure)
            self.assertNotIn("areno train", failure)

            report["dependencies"]["mlx_lm"].update(version="1.0", error="ImportError: broken dependency")
            ready, failure = _terminal_check(report)
            self.assertFalse(ready)
            self.assertIn("broken dependency", failure)
            self.assertNotIn("pip install", failure)

    def test_terminal_storage_warning_and_unknown_version(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.NamedTemporaryFile() as cache:
            report = _mlx_report(tmp)
            report["areno"]["version"] = None
            report["dependencies"]["mlx"]["version"] = None
            self.assertIn("AReno is ready! 🎉", _terminal_check(report)[1])
            report["paths"]["hf_cache"] = cache.name
            ready, warning = _terminal_check(report)
            self.assertTrue(ready)
            self.assertIn("⚠", warning)
            self.assertIn(cache.name, warning)
            self.assertIn("HF_HUB_CACHE", warning)
            self.assertNotIn("Cache and logs writable", warning)
            self.assertNotIn("None", warning)

    def test_npu_collection_never_probes_cuda(self):
        torch = types.SimpleNamespace(npu=types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2))
        with (
            patch.object(diagnostics.platform, "system", return_value="Linux"),
            patch.object(diagnostics, "find_spec", return_value=object()),
            patch.object(diagnostics, "_dependency_info", return_value={"imported": True}),
            patch.object(diagnostics, "import_module", return_value=torch),
            patch.object(diagnostics, "_torch_info", side_effect=AssertionError("CUDA probe")),
        ):
            report = diagnostics.collect_env()
        self.assertEqual(report["npu"]["device_count"], 2)
        self.assertNotIn("cuda", report)
        self.assertIn("areno.accel._areno_accel_npu", report["dependencies"])

    def test_npu_ready_and_missing_extension_without_cuda_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            for key in ("torch", "cuda", "gpus"):
                del report[key]
            report["npu"] = {"available": True, "device_count": 1, "error": None}
            report["dependencies"] = {
                name: {"imported": True, "error": None, "version": "test"}
                for name in ("torch", "torch_npu", "fla", "areno.accel._areno_accel_npu")
            }
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(main, ["check"])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(result.output, "AReno ready | Ascend NPU | devices=1\n")
                self.assertIn("✓ Ascend NPU", _terminal_check(report)[1])
                verbose = CliRunner().invoke(main, ["check", "-v"])
                self.assertEqual(verbose.exit_code, 0, verbose.output)
                self.assertIn("NPU availability", verbose.output)
                self.assertNotIn("CUDA", verbose.output)
                env = CliRunner().invoke(main, ["env"])
                self.assertEqual(env.exit_code, 0, env.output)
                self.assertIn("Backend: NPU", env.output)
                report["dependencies"]["areno.accel._areno_accel_npu"].update(imported=False, error="missing")
                failed = CliRunner().invoke(main, ["check"])
                self.assertEqual(failed.exit_code, 1)
                self.assertIn("bash scripts/install.sh", failed.output)

    def test_mlx_ready_without_torch_or_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            for machine in ("arm64", "aarch64"):
                with self.subTest(machine=machine):
                    report = _mlx_report(tmp)
                    report["platform"]["machine"] = machine
                    with patch.object(diagnostics, "collect_env", return_value=report):
                        result = CliRunner().invoke(diagnostics.check_command)
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertEqual(result.output, "AReno ready | MLX | Metal\n")
                    for text in ("CUDA", "PyTorch", "NVIDIA", "nvcc", "areno_accel", "flash", "ARENO_BUILD_EXT"):
                        self.assertNotIn(text, result.output)

    def test_mlx_missing_required_dependencies_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("mlx", "mlx_lm"):
                with self.subTest(name=name):
                    report = _mlx_report(tmp)
                    report["dependencies"][name].update(imported=False, error="ImportError: broken dependency")
                    with patch.object(diagnostics, "collect_env", return_value=report):
                        result = CliRunner().invoke(diagnostics.check_command)
                    self.assertEqual(result.exit_code, 1)
                    self.assertIn(f"FAIL  {name} import", result.output)
                    self.assertIn("ImportError: broken dependency", result.output)
                    self.assertIn("bash scripts/install.sh", result.output)
                    self.assertNotIn("CUDA", result.output)

    def test_mlx_vlm_missing_warns_for_multimodal_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _mlx_report(tmp)
            report["dependencies"]["mlx_vlm"].update(imported=False, error="ImportError: missing mlx_vlm")
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.check_command)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("WARN  mlx_vlm import — ImportError: missing mlx_vlm", result.output)
        self.assertIn("AReno ready | MLX | Metal", result.output)

    def test_mlx_metal_unavailable_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _mlx_report(tmp)
            report["metal"]["available"] = False
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.check_command)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("FAIL  MLX Metal availability", result.output)
        self.assertNotIn("AReno ready", result.output)

    def test_intel_mac_is_not_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            report["platform"].update(system="Darwin", machine="x86_64")
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.check_command)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("FAIL  Supported platform", result.output)
        self.assertIn("native arm64 Python", result.output)

    def test_collect_mlx_env_never_probes_cuda(self):
        mx = types.SimpleNamespace(metal=types.SimpleNamespace(is_available=lambda: True))
        modules = {"mlx.core": mx, "mlx_lm": object(), "mlx_vlm": object()}
        with (
            patch.object(diagnostics.platform, "system", return_value="Darwin"),
            patch.object(diagnostics.platform, "machine", return_value="arm64"),
            patch.object(diagnostics, "import_module", side_effect=modules.__getitem__) as imports,
            patch.object(diagnostics, "_package_version", return_value="1.0"),
            patch.object(diagnostics, "_torch_info") as torch_info,
            patch.object(diagnostics, "_nvidia_smi_driver_info") as nvidia_info,
            patch.object(diagnostics, "_nvcc_info") as nvcc_info,
        ):
            report = diagnostics.collect_env()
        torch_info.assert_not_called()
        nvidia_info.assert_not_called()
        nvcc_info.assert_not_called()
        self.assertEqual({call.args[0] for call in imports.call_args_list}, set(modules))
        self.assertTrue(report["metal"]["available"])
        self.assertTrue(all(dep["imported"] for dep in report["dependencies"].values()))

    def test_mlx_env_text_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _mlx_report(tmp)
            with patch.object(diagnostics, "collect_env", return_value=report):
                text = CliRunner().invoke(diagnostics.env_command)
                encoded = CliRunner().invoke(diagnostics.env_command, ["--json"])
        self.assertEqual(text.exit_code, 0, text.output)
        self.assertIn("Metal available: True", text.output)
        self.assertIn("mlx_lm: ok", text.output)
        self.assertNotIn("PyTorch CUDA build", text.output)
        self.assertEqual(encoded.exit_code, 0)
        self.assertTrue(json.loads(encoded.output)["metal"]["available"])

    def test_failed_mlx_core_import_is_not_retried_by_dependents(self):
        with (
            patch.object(diagnostics.platform, "system", return_value="Darwin"),
            patch.object(diagnostics.platform, "machine", return_value="arm64"),
            patch.object(diagnostics, "import_module", side_effect=ImportError("Metal device unavailable")) as imports,
            patch.object(diagnostics, "_package_version", return_value="1.0"),
        ):
            result = CliRunner().invoke(diagnostics.check_command)
        imports.assert_called_once_with("mlx.core")
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("ImportError: Metal device unavailable", result.output)
        self.assertIn("Import skipped because mlx.core failed to import", result.output)

    def test_metal_probe_reports_errors(self):
        mx = types.SimpleNamespace(metal=types.SimpleNamespace())
        with patch.object(diagnostics, "import_module", return_value=mx):
            info = diagnostics._metal_info({"imported": True})
        self.assertFalse(info["available"])
        self.assertIn("AttributeError", info["error"])

        with patch.object(diagnostics, "import_module") as imports:
            info = diagnostics._metal_info({"imported": False, "error": "ImportError: missing mlx"})
        imports.assert_not_called()
        self.assertFalse(info["available"])
        self.assertEqual(info["error"], "ImportError: missing mlx")

    def test_collect_linux_env_keeps_cuda_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = _ready_report(tmp)
            with (
                patch.object(diagnostics.platform, "system", return_value="Linux"),
                patch.object(diagnostics.platform, "machine", return_value="x86_64"),
                patch.object(diagnostics, "_torch_info", return_value=expected["torch"]),
                patch.object(diagnostics, "_cuda_home", return_value="/usr/local/cuda"),
                patch.object(diagnostics, "_nvcc_info", return_value=expected["cuda"]["nvcc"]),
                patch.object(diagnostics, "_nvidia_smi_driver_info", return_value=expected["cuda"]["driver"]),
                patch.object(
                    diagnostics, "_dependency_info", return_value=expected["dependencies"]["flash_attn"]
                ) as deps,
                patch.object(diagnostics, "_metal_info") as metal,
            ):
                report = diagnostics.collect_env()
        metal.assert_not_called()
        self.assertEqual(report["torch"], expected["torch"])
        self.assertEqual(report["gpus"], expected["gpus"])
        self.assertEqual(
            {call.args[1] for call in deps.call_args_list},
            {"flash_attn", "fla", "areno.accel._areno_accel"},
        )
        with patch.object(diagnostics, "collect_env", return_value=report):
            result = CliRunner().invoke(diagnostics.env_command)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("NVIDIA H100", result.output)
        self.assertIn("PyTorch CUDA build: 12.4", result.output)

    def test_top_level_cli_lists_env_and_check(self):
        result = CliRunner().invoke(main, ["--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("env", result.output)
        self.assertIn("check", result.output)

    def test_env_json_emits_machine_readable_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.env_command, ["--json"])

        self.assertEqual(result.exit_code, 0)
        parsed = json.loads(result.output)
        self.assertEqual(parsed["areno"]["version"], "0.1.0")
        self.assertEqual(parsed["gpus"][0]["name"], "NVIDIA H100")

    def test_check_reports_failures_with_next_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            report["torch"]["cuda_available"] = False
            report["torch"]["device_count"] = 0
            report["torch"]["gpus"] = []
            report["gpus"] = []
            report["cuda"]["cuda_home"] = None
            report["cuda"]["nvcc"] = {"path": None, "version": None}
            report["dependencies"]["areno_accel"]["imported"] = False
            report["dependencies"]["areno_accel"]["error"] = "ModuleNotFoundError: missing extension"
            ready, terminal = _terminal_check(report)
            self.assertFalse(ready)
            self.assertIn("CUDA_VISIBLE_DEVICES", terminal)
            self.assertNotIn("areno train", terminal)
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.check_command)
                verbose = CliRunner().invoke(diagnostics.check_command, ["-v"])

        self.assertEqual(result.exit_code, 1)
        self.assertNotIn("AReno ready", result.output)
        self.assertIn("FAIL  areno_accel import — ModuleNotFoundError: missing extension", result.output)
        self.assertIn("Reinstall AReno from source", result.output)
        self.assertEqual(verbose.exit_code, 1)
        self.assertIn("AReno check: not ready", verbose.output)
        self.assertIn("WARN CUDA_HOME", verbose.output)
        self.assertIn("WARN nvcc", verbose.output)
        self.assertIn("export CUDA_HOME=/usr/local/cuda", verbose.output)
        self.assertIn("FAIL areno_accel import", verbose.output)

    def test_cuda_toolkit_is_optional_when_runtime_extension_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            report["cuda"]["cuda_home"] = None
            report["cuda"]["nvcc"] = {"path": None, "version": None}
            report["dependencies"]["flash_attn"].update(imported=False, version=None, error="missing flash_attn")
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.check_command)
                verbose = CliRunner().invoke(diagnostics.check_command, ["--verbose"])
                terminal = _terminal_check(report)[1]
                self.assertIn("✓ NVIDIA H100 · CUDA 12.4", terminal)
                self.assertIn("✓ PyTorch 2.6.0", terminal)
                self.assertIn("Get started with your first local training", terminal)
                self.assertNotIn("flash_attn", terminal)

        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.output, "AReno ready | NVIDIA H100 | CUDA 12.4\n")
        self.assertEqual(verbose.exit_code, 0, verbose.output)
        self.assertIn("AReno check: ready", verbose.output)
        self.assertIn("WARN flash_attn import", verbose.output)
        self.assertIn("OK   CUDA_HOME", verbose.output)
        self.assertIn("not required for runtime", verbose.output)
        self.assertIn("OK   nvcc", verbose.output)

    def test_installer_checks_flash_import_only_when_requested(self):
        # Feed the real CLI output to the installer without requiring a CUDA host.
        verify = r"""
source scripts/lib/common.sh
areno::install::init_state
ARENO_INSTALL_FLASH=$1
compact=$2
verbose=$3
areno::install::pip() { [[ "$1" == check ]]; }
check_python() {
    case "$*" in
        "-m areno.cli.main check") printf '%s' "$compact" ;;
        "-m areno.cli.main check --verbose") printf '%s' "$verbose" ;;
        *) return 2 ;;
    esac
}
ARENO_INSTALL_PYTHON_BIN=check_python
areno::install::verify
"""
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            for installed in (True, False):
                report["dependencies"]["flash_attn"]["imported"] = installed
                with patch.object(diagnostics, "collect_env", return_value=report):
                    compact = CliRunner().invoke(main, ["check"])
                    verbose = CliRunner().invoke(main, ["check", "--verbose"])
                for requested in (True, False):
                    with self.subTest(installed=installed, requested=requested):
                        result = subprocess.run(
                            ["bash", "-ec", verify, "verify", str(requested).lower(), compact.output, verbose.output],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True,
                            text=True,
                        )
                        if requested and not installed:
                            self.assertEqual(result.returncode, 1)
                            self.assertIn("Explicitly requested FlashAttention", result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)
                        if not requested:
                            self.assertIn("AReno ready |", result.stdout)

    def test_check_reports_build_ext_disabled_runtime_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _ready_report(tmp)
            report["install"]["build_ext_disabled"] = True
            report["dependencies"]["areno_accel"]["imported"] = False
            report["dependencies"]["areno_accel"]["error"] = "ModuleNotFoundError: missing extension"
            with patch.object(diagnostics, "collect_env", return_value=report):
                result = CliRunner().invoke(diagnostics.check_command)

        self.assertEqual(result.exit_code, 1)
        self.assertIn("FAIL  ARENO_BUILD_EXT", result.output)
        self.assertIn("ARENO_BUILD_EXT=0 skipped the runtime CUDA extension", result.output)
        self.assertIn("Reinstall without ARENO_BUILD_EXT=0", result.output)

    def test_writable_path_check_warns_for_existing_file(self):
        with tempfile.NamedTemporaryFile() as tmp_file:
            result = diagnostics._writable_path_check("cache", tmp_file.name)

        self.assertEqual(result.status, "WARN")
        self.assertIn("exists but is a file", result.detail)

    def test_version_check_pads_short_versions(self):
        self.assertTrue(diagnostics._version_at_least("3", (2, 6)))
        self.assertFalse(diagnostics._version_at_least("2", (2, 6)))

    def test_torch_info_handles_missing_cuda_build_attr(self):
        fake_torch = types.SimpleNamespace(
            __version__="2.6.0",
            cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
            version=types.SimpleNamespace(),
        )
        with patch.object(diagnostics, "import_module", return_value=fake_torch):
            info = diagnostics._torch_info()

        self.assertTrue(info["imported"])
        self.assertIsNone(info["cuda_build"])

    def test_nvidia_smi_empty_output_is_reported(self):
        completed = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="", stderr="")
        with (
            patch.object(diagnostics.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            patch.object(diagnostics.subprocess, "run", return_value=completed),
        ):
            info = diagnostics._nvidia_smi_driver_info()

        self.assertEqual(info["error"], "nvidia-smi returned empty output")

    def test_runtime_extension_missing_error_is_actionable(self):
        _extension._EXT = None
        with (
            patch.dict("os.environ", {"ARENO_BUILD_EXT": "0"}),
            patch.object(_extension.importlib, "import_module", side_effect=ModuleNotFoundError("missing")),
            self.assertRaises(RuntimeError) as exc,
        ):
            _extension.extension()
        message = str(exc.exception)
        self.assertIn("ARENO_BUILD_EXT=0", message)
        self.assertIn("pip install -e . --no-build-isolation", message)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch


def test_public_api_imports_do_not_load_engine_heavy_modules():
    """Public API imports stay on the lazy side of the engine/backend boundary.

    Importing the SDK surface -- ``areno``, ``areno.api``, ``areno.api.trainer``,
    and the lazy seam modules (``areno.api.backend.base`` resolves concrete
    backends via ``__import__``; ``areno.api.tokenizer`` wraps the engine
    tokenizer loader) -- must not eagerly construct ``ArenoEngine`` or pull in a
    concrete backend / engine implementation module.

    Only the heavy modules that matter are asserted, so the test does not break
    when an unrelated dependency adds a new transitive import.
    """

    script = textwrap.dedent(
        """
        import importlib
        import sys

        for module_name in [
            "areno",
            "areno.api",
            "areno.api.trainer",
            "areno.api.backend",
            "areno.api.backend.base",
            "areno.api.tokenizer",
        ]:
            importlib.import_module(module_name)

        heavy_modules = [
            "areno.api.backend.cuda",
            "areno.api.backend.mlx",
            "areno.api.backend.npu",
            "torch_npu",
            "triton",
            "areno.engine.api",
            "areno.engine.inference",
            "areno.engine.worker",
            "areno.engine.data.tokenizer",
        ]
        for name in heavy_modules:
            assert name not in sys.modules, f"{name} was unexpectedly loaded"
        """
    )

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
    )


def test_cuda_worker_configures_torch_runtime_before_model_build(monkeypatch):
    """Spawned workers must restore Dynamo limits before model construction or compilation."""

    from areno.engine import worker as worker_mod

    events = []

    class ModelBuildReached(Exception):
        pass

    def build_model(*args, **kwargs):
        del args, kwargs
        events.append("build_model")
        raise ModelBuildReached

    monkeypatch.setattr(worker_mod, "_configure_torch_runtime", lambda: events.append("configure_torch"))
    monkeypatch.setattr(worker_mod, "configure_unified_memory_budget", lambda device: events.append("configure_memory"))
    monkeypatch.setattr(worker_mod, "get_tp_context", lambda: SimpleNamespace(device=torch.device("cuda:0")))
    monkeypatch.setattr(worker_mod, "build_model_on_device", build_model)

    with pytest.raises(ModelBuildReached):
        worker_mod.ArenoWorker(SimpleNamespace(lora=None))

    assert events == ["configure_torch", "configure_memory", "build_model"]

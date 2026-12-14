---
name: areno-setup
description: Detect the AReno Python environment, automatically clone and pip install a missing runtime, and check CUDA, Ascend or Apple Silicon readiness. Use for AReno setup and 环境检查.
---

# Prepare the AReno execution host

Run on the intended training or serving host, with the user's Python environment active. Resolve SKILL_DIR to this SKILL.md's absolute parent. For a remote host make the helper available there. Use Python 3.10+ and Git. On Apple Silicon, verify `uname -m` reports `arm64`. If the terminal runs under Rosetta, switch to a native shell with `arch -arm64 /bin/bash` and select native Python before installing MLX.

```bash
python3 "$SKILL_DIR/scripts/ensure.py"
```

The helper probes the current interpreter, PATH and the checkout venv using `areno env --json`. If absent it clones https://github.com/inclusionAI/AReno.git to `~/.local/share/areno/AReno` and runs the project's `bash scripts/install.sh`. That installer handles backend dependencies and editable pip installation. It can install into the active venv or Conda environment. Activate a dedicated environment when the current one must stay unchanged. For Ascend select the prepared CANN and torch_npu Python. Pass `--checkout PATH` for an explicitly trusted development tree or alternative clone destination. Do not reset or pull over local edits. Use `--check-only` for inspection-only requests.

Use the printed Python path for subsequent helpers and `"$PYTHON" -m areno.cli.main` in place of `areno`, or activate that environment. Verify the version and imported source match the intended workload. For a source change use the requested working tree, with its own editable install if needed. A nonzero `check` on an existing installation indicates a readiness issue. Inspect the failed item, fix the specific cause within scope and recheck before training. Avoid repeated installs for missing drivers or hardware. Keep CPU-only data preparation and offline reports available. For private runs, `ARENO_USAGE_STATS=0` disables AReno usage reporting.

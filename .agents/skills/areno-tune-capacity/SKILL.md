---
name: areno-tune-capacity
description: Fit an AReno training or rollout workload to available GPUs by tuning TP, mini-batch, batch, sample count, and rollout concurrency. Use for fastest measured configuration, OOM prevention, memory headroom, smoke-infer, smoke-train, or tune-params requests. Do not change semantic token limits unless requested.
---

# Tune AReno Capacity

Set `SKILL_DIR` to the absolute directory containing this SKILL.md. Run helpers from the task workspace.

Before local AReno execution, follow [setup](../areno-setup/SKILL.md) on the target host. It checks the runtime and automatically clones and pip installs AReno if missing. Skip installation for offline artifact analysis.

Check `areno train --help` and the installed `areno.cli.auto_tune` module for backend support. Validate relationships first:

```bash
python "$SKILL_DIR"/scripts/check_capacity.py \
  --batch-size N --n-samples N --max-running-prompts N \
  --mini-bs N --world-size N --tp-size N
```

## Workflow

1. Record GPU count/memory, model config, dtype, TP constraints, optimizer, and semantic token lengths.
2. Measure rollout with `--smoke-infer` when useful; it must allocate cache and capture decode graphs.
3. Measure train with `--smoke-train`; it skips rollout/prefill and uses the candidate microbatch.
4. On CUDA rollout workloads, `--tune-params` probes capacity with synthetic inputs, can change batch settings, and **continues into training**. Bound it with `--max-steps` and a separate metrics directory. Smoke flags exit after probing. Skip unsupported CUDA probes on MLX and NPU. Keep peak memory at or below the requested fraction, never above `0.9` when selecting a default safety target.
5. Avoid excessive probes. Probe to make a decision, then confirm the chosen setting.
6. Run a bounded real workload if the overall user goal is a working task.

Preserve `max_new_tokens` and `max_context_len`. Read [references/parameter-relations.md](references/parameter-relations.md) before adjusting multiple dimensions.

## Find the fastest measured configuration

For speed requests, compare at least two feasible configurations within the user's budget. Start each trial from the same checkpoint and pin model, backend, hardware, optimizer, dataset order, seed, effective batch, sample count, decoding, token limits and step count. Vary one execution setting such as `--max-running-prompts` or `--mini-bs`. Use fresh absolute metrics directories. Preserve each command, exit status and measured peak memory. Exclude failures, OOMs, non-finite metrics, over-budget peaks and invalid rollouts.

For fixed-size rollout trials with TensorBoard events, compare median end-to-end step seconds after warmup. The helper also reports sequences per wall second. Check response lengths, skips and reward quality for comparable work.

```bash
python "$SKILL_DIR/scripts/rank_trials.py" "$RUN/a/metrics" "$RUN/b/metrics" --warmup 1 > "$RUN/ranking.json"
```

Repeat close results if the budget allows. Report uncertainty and the fastest **among tested candidates** only. With insufficient measurements, report a feasible setting and the missing comparison. Reapply the selected explicit flags without `--tune-params` for the final job.

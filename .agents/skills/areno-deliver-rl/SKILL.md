---
name: areno-deliver-rl
description: Deliver an end-to-end AReno reinforcement learning request from a model and task description. Use for custom rewards, game RL such as 井字棋, automatic setup, speed comparisons, real training, held-out evaluation, charts and Dashboard delivery.
---

# Deliver a custom RL task

Set SKILL_DIR to the absolute directory containing this SKILL.md. The linked workflows are siblings in the full skills installation. Resolve each helper relative to its own skill. Keep generated task files, commands and results in a new workspace outside the skills.

## Translate the request into evidence

1. Preserve the requested model, backend, dataset, algorithm, training budget and success criterion. Identify the policy's observation, action, verifier and held-out metric. Distinguish one decision per position from playing complete episodes. Use the [tic-tac-toe recipe](references/tictactoe.md) for a runnable single-turn example. Use [agentic workflows](../areno-build-agentic-workflow/SKILL.md) for stateful tool interaction, bounded turns, opponent transitions and terminal rewards.
2. Run [setup](../areno-setup/SKILL.md) on the target host before using AReno. Automatically install a missing runtime with `python3 "$SKILL_DIR/../areno-setup/scripts/ensure.py"`. Check `areno train --help` in that environment. Record version, devices, free memory and compatible model adapter. Use local assets or ModelScope. Respect the host's execution permissions and any user limits. With no budget, state a small bounded plan including trials and final steps. Never silently change models or reserve external resources.
3. Implement a local dataset, loader if needed, and `reward_fn(record) -> float`. Keep targets out of the prompt. Validate good, partial, malformed and illegal outputs before training. Inspect normalized rows with [run training](../areno-run-training/SKILL.md). For GRPO or GSPO, sample multiple completions per prompt and check within-group reward variation. Investigate flat rewards before scaling up.
4. Evaluate the starting model on a fixed held-out split. Use [capacity and speed tuning](../areno-tune-capacity/SKILL.md) to benchmark feasible settings on this host when the budget permits. Count trials against the budget. Keep a table of settings, observed memory, step time, response length, speed, quality and failures. If constrained, prioritize the requested real run and state what could not be compared.

## Run and hand off

Start the final run from the original checkpoint with explicit selected flags, an absolute `--metrics-log-dir`, a fresh `--save-path` and a reachable save interval. Use enough rows and epochs. Monitor exit status and actual optimizer steps, check finite metrics and inspect a scored completion. On failure preserve the attempt and use [runtime diagnostics](../areno-debug-runtime/SKILL.md) for a bounded retry. Never label a smoke test as training.

Reload the saved checkpoint or adapter with [serving](../areno-run-serving/SKILL.md). Compare identical held-out prompts and decoding settings before and after training. Report regressions and uncertainty. Training reward alone cannot show generalization.

Finish with [the run report](../areno-report-run/SKILL.md). Return the verified Dashboard job URL, metrics chart, summary, trial comparison, held-out results, task files, exact commands, checkpoint and observed status. For partial runs, name the last verified step and missing evidence. If execution is blocked, still build and test the CPU-side task and supply the exact resumption command.

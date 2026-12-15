---
name: areno-build-agentic-workflow
description: Create or debug an AReno multi-turn agentic dataset, run_agent implementation, tool schemas, tool execution, reward, loss masks, interactive TUI game with OpenAI-compatible LLM inference, or agentic training example. Use for text or multimodal agentic workflows, not ordinary single-turn rollout.
---

# Build an AReno Agentic Workflow

Set `SKILL_DIR` to the absolute directory containing this SKILL.md. Run helpers from the task workspace.

Before local AReno execution, follow [setup](../areno-setup/SKILL.md) on the target host. It checks the runtime and automatically clones and pip installs AReno if missing. Skip installation for offline artifact analysis.

Inspect the installed `areno.api.agentic` types. When available, compare the nearest `examples/agentic/` example. Outside a checkout, keep task hooks in the experiment directory and use the local loader path below.

Develop on a local branch and pull committed changes into remote validation
hosts. Use ModelScope for remote checkpoint and dataset references.

```bash
python "$SKILL_DIR"/scripts/validate_transcript.py transcript.json
python "$SKILL_DIR"/../areno-run-training/scripts/inspect_dataset.py \
  --dataset-path data.jsonl --loader ./dataset_loader.py --algo gspo
```

## Workflow

1. Define one deterministic environment/game domain and valid dataset records.
2. Keep dataset loaders processor/tokenizer independent.
3. Define strict JSON tool schemas and bounded execution. Read [references/message-contract.md](references/message-contract.md).
4. Build trajectories using AReno public agentic types. Preserve assistant tool-call and tool-result ordering.
5. Reward the intended outcome and process separately; test invalid, partial, and optimal paths.
6. Verify concurrency, timeout, cancellation, context truncation, multimodal content, and loss masks.
7. Run a bounded agentic rollout, inspect one full transcript, then one real training step.

Do not fabricate missing tool calls or alter raw model text to make a trajectory appear valid. Surface parser/capability failures.

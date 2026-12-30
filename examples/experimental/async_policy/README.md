# Experimental async policy: Bash Game

This recipe runs the repository's official Bash Game workload through
`async-grpo`. It is intentionally limited to one node with two disjoint CUDA
devices: GPU 0 trains while GPU 1 performs rollout.

## Prepare

Use a CUDA environment that can already run AReno training, then generate the
official deterministic dataset from the repository root:

```bash
python examples/agentic/bash_game/dataset_generator.py \
  --output /path/to/bash-data --split-all 400 48 48 \
  --seed 42 --n-max 100 --max-takes 2 3 4 5 6

python .agents/skills/areno-run-training/scripts/inspect_dataset.py \
  --dataset-path /path/to/bash-data/train.jsonl \
  --loader examples/agentic/bash_game/dataset_loader.py \
  --algo grpo --model-hub modelscope
```

Do not start training unless inspection reports `"ok": true`.

## Run

The launcher fixes the training seed to 42 and keeps the official Bash Game
training parameters: batch size 8, 8 samples per prompt, 48 generated tokens,
and 120 optimizer steps. Use the same seed and workload settings for the
synchronous comparison; a prior run with `seed=None` is not a strict A/B
baseline.

The recipe prefetches at most one complete training batch. The producer waits
before sampling when the queue is full or the remaining steps are already
covered by batches in flight. A dropped stale batch frees that step's budget.

First run a two-step smoke:

```bash
python examples/experimental/async_policy/bash_game.py \
  --ckpt /path/to/Ling-3.0-tiny \
  --dataset-path /path/to/bash-data/train.jsonl \
  --output-dir /path/to/async-grpo-smoke \
  --max-steps 2
```

Then run the fixed 120-step workload and retain the complete log:

```bash
mkdir -p /path/to/async-grpo-120
python examples/experimental/async_policy/bash_game.py \
  --ckpt /path/to/Ling-3.0-tiny \
  --dataset-path /path/to/bash-data/train.jsonl \
  --output-dir /path/to/async-grpo-120 \
  2>&1 | tee /path/to/async-grpo-120/train.log
```

The metrics directory contains TensorBoard events and agent-event JSONL. The
log exposes `async_timeline` rollout/train intervals, `policy_sync` intervals,
separate rollout/train reward means, queue and staleness counters, and the final
`async_summary`. Those records are inputs to the later overlap and throughput
comparison; their presence alone does not prove overlap or speedup.

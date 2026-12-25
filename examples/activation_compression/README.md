# Adaptive saved-activation compression

This directory contains verification helpers for the opt-in compression of
floating activations autograd saves for backward (`--activation-compression
adaptive`). The implementation lives in
`areno/engine/runtime/activation_compression.py`; the concept guide is
`docs/concepts/activation-compression.rst`.

## Status

- CPU verification in this repository: `tests/test_activation_compression_cpu.py`
  (53 tests) plus `tests/test_trainer_api_cpu.py` (13 config/API tests; 66
  passed together) and `verify_cpu.py` below. These run without a GPU. CUDA
  regression coverage is in `tests/test_activation_compression_cuda.py`
  (33 tests, all passed on 2026-12-25).
- **GPU smoke and 3-seed acceptance checks passed (2026-12-25, WSL2 Ubuntu,
  RTX 5060 Ti 8 GB, CUDA 13.2, torch 2.16.0+cu132, AReno CUDA extension built
  for sm_120).** Ran
  14-step SFT on `openai-community/gpt2` (124M, BF16, batch 2, local 64-row
  JSONL, ~15-token sequences), 2 warmup steps + 12 measured steps (steps 3-14):
  - baseline (`--activation-compression none`): exit 0; peak allocated
    2,441,824,768 B (2.274 GiB), peak reserved 2,579,496,960 B (2.402 GiB);
    mean step train time 0.676 s.
  - adaptive (budget 1%): exit 0; calibrated 13/13 slots at step 0 (12x 8-bit,
    1x 4-bit), calibration error 0.4269%, held-out error 0.3590%, per-step
    stored/raw 168,024 / 299,520 B = 0.561 (codes 144,000 B + scales 18,720 B +
    outlier metadata 5,304 B; FP32 workspace 599,040 B; offloaded 160,416 B);
    mean step train time 0.681 s; peak allocated/reserved identical to baseline
    because model + optimizer state dominate at this sequence length.
  - save/resume smoke: a 2-step checkpoint wrote
    `activation_compression_plan.json`; resuming from `step_000002` produced no
    new `actc calibrated` line at step 0 and reported the same stored/raw ratio
    0.561.
  - Qwen3-0.6B 14-step smoke on the same local JSONL (`--adam-4bit`, required
    to fit the 8 GiB card): baseline exit 0 with peak allocated/reserved
    6,194,295,808 / 6,316,621,824 B and mean step time 2.551 s; adaptive
    (budget 1%) exit 0 with the same peak, calibration 0.7839% / held-out
    0.7737%, 4 of 29 slots compressed (8-bit), per-step stored/raw 1,454,592 /
    1,544,192 B = 0.942 (ratio stays below 1 across variable-length batches;
    only slots whose gradient error fits the 1% budget are compressed), mean
    step time 1.883 s.
  - Qwen3-0.6B 3-seed SFT validation check (48 train / 16 held-out local rows,
    14 steps, `--adam-4bit`, seeds 0-2, `--shuffle`): mean final validation
    loss delta vs baseline +0.0092% (per-seed -0.20% / +0.26% / -0.04%),
    calibration and held-out gradient errors 0.75-0.84%, 5-6 of 29 slots
    compressed to 8-bit, stored/raw 0.913-0.927, peak memory identical to
    baseline.
  - Qwen3-0.6B 3-seed GSPO acceptance (16-row local prompt JSONL, bounded
    synthetic smoke reward, 14 steps, `--batch-size 2 --n-samples 2
    --mini-bs 1 --max-prompt-tokens 64 --max-new-tokens 16`, `--adam-4bit`):
    all 6 runs exited 0 with peak allocated/reserved 6,194,323,968 /
    6,291,456,000 B for both modes; adaptive compressed 5/29 slots at 8-bit
    (stored/raw 0.9274, calibration/held-out errors 0.69-0.84%). Mean measured
    reward over steps 2-13: baseline 0.092743 vs adaptive 0.095000 (delta
    +0.002257; last-4-step delta +0.011667). Native
    `train/logp_abs_diff_mean` from `train_stats` and TensorBoard was 0.0 on
    every step of every GSPO run; no substitute metric was computed.
    Calibration overhead is a one-time ~115-138 s at step 0; measured per-step
    time is ~3.825 s adaptive vs ~3.721 s baseline.
  - Public Trainer save/resume passed for both GSPO (seed-0 step-14 checkpoint,
    2 resumed updates, plan reused with no new `actc calibrated` line) and SFT
    (2 steps saved then 2 resumed; adaptive plan reused; resumed validation
    loss 8.244364 vs 8.223504 baseline, +0.2536%).
  - Raw logs, `memory.json`, plain-text run configs, persisted plan JSONs,
    `summary.json`, `gspo_reward_curves.csv` and the acceptance scripts are
    committed under `results/baseline_acceptance_2026-12-25/`; TensorBoard
    event files, live agent event streams, dashboard state and duplicate JSON
    run configs are ignored by `results/.gitignore`. Full tables, commands and
    limitations are in `REPORT.md`.
  - These are smoke-scale numbers only on tiny local datasets. **A longer
    Alpaca-scale GPU training run remains optional follow-up work**, not part
    of this baseline acceptance package. The protocol below lists the full
    target setup.

## Outlier-divisor search (Direction A, 2026-12-25)

The follow-up adds `outlier_divisor` as a second calibration dimension
(`--activation-compression-outlier-divisors 0,64,32`; `0` disables exact outlier
channels) and a greedy monotonic byte-saving selection over `(bits, outlier
divisor)`. The default candidate remains `(64,)`, and old version-1 plan files
load with divisor 64; `outlier_divisor=1` is rejected.

- 3-seed Qwen3-0.6B SFT GPU ablation (same 48/16-row local data, 14 steps,
  `--adam-4bit`, RTX 5060 Ti 8 GB): fixed 1/64 vs adaptive `{0, 1/64, 1/32}`.
  Mean final validation loss: fixed 7.426685 vs adaptive 7.449825 (+0.31%,
  within the +2% guardrail); all calibration/held-out gradient errors <= 1%.
  Mean stored/raw: fixed 0.9178 vs adaptive 0.9132 (0.46 points smaller, with
  s0 compressing 6 slots instead of 5); mean wall time 172 s vs 402 s because
  adaptive measures 9 options/slot instead of 3 (~3x calibration cost; per-step
  time is dominated by GPU clock jitter at this 12-step window).
- CPU frontier script `bytes_error_frontier.py` sweeps a heavy-tailed 256x512
  BF16 tensor and compares fixed 1/64 vs adaptive on a 3-seed MLP: stored/raw
  0.502 vs 0.466, worst gradient error 0.8717% vs 0.9605% (adaptive uses the
  budget more fully; both within 1%).
- Raw GPU ablation logs, plans, commands, summary JSON/CSV/markdown table:
  `results/ablation_outlier_2026-12-25/` (bulky TensorBoard events, agent event
  streams and dashboard state are omitted and ignored by `results/.gitignore`);
  detailed tables and discussion are in `REPORT.md` and
  `docs/concepts/activation-compression.rst`.

## Quick start

CLI, single GPU, dense text model, full-parameter training only:

```bash
areno train \
  --algo sft \
  --ckpt Qwen/Qwen3-0.6B \
  --dataset-path yahma/alpaca-cleaned \
  --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
  --tp-size 1 --world-size 1 \
  --batch-size 2 --mini-bs 1 \
  --activation-compression adaptive \
  --activation-compression-error-budget 0.01 \
  --activation-compression-outlier-divisors 0,64,32
```

SDK (`TrainerConfig`) accepts the same knobs:

```python
config = TrainerConfig(
    algo="sft",
    backend="cuda",
    ckpt="Qwen/Qwen3-0.6B",
    dataset_path="yahma/alpaca-cleaned",
    dataset_loader_fn="examples/sft/alpaca/dataset_loader.py",
    tp_size=1,
    world_size=1,
    activation_compression="adaptive",
    activation_compression_error_budget=0.01,
    activation_compression_outlier_divisors=(0, 64, 32),
)
```

The outlier-divisor candidate is optional and defaults to `(64,)` (fixed 1/64
outlier channels, preserving the original behavior). `0` disables exact outlier
channels, every integer `>= 2` is a candidate divisor (`64` keeps 1/64 of the
hidden channels exact, `32` keeps 1/32), and `1` is rejected; calibration
searches all `bit width x divisor` combinations with a greedy monotonic
byte-saving downgrade (each step must reduce stored bytes).

Lower-level `RuntimeConfig` additionally exposes
`activation_compression_candidate_bits` (default `(8, 4, 2)`),
`activation_compression_outlier_divisors` (default `(64,)`) and
`activation_compression_check_interval` (default `50` steps).

Requirements: `backend=cuda`, one GPU (`tp_size=1`, `dp_size=1`), a dense model
(`model.num_experts is None`), full-parameter training (no LoRA), and not the
JEV decision path. Unsupported configurations fail at config validation (or,
for JEV, at the first train step).

## CPU verification

```bash
pytest tests/test_activation_compression_cpu.py tests/test_trainer_api_cpu.py
python examples/activation_compression/verify_cpu.py --seeds 3 --budget 0.01
python examples/activation_compression/bytes_error_frontier.py
```

`verify_cpu.py` prints markdown tables for round-trip fidelity/byte accounting
and gradient-sensitivity calibration on a tiny CPU MLP. `bytes_error_frontier.py`
sweeps bit width x outlier divisor on a heavy-tailed synthetic tensor and
compares fixed 1/64 vs adaptive `{0, 1/64, 1/32}` on a 3-seed MLP. They are
sanity checks of the encoding, frontier and calibration logic, not a substitute
for the GPU acceptance runs.

## GPU acceptance protocol

Follow the issue acceptance criteria:

1. Fix and record the commit, model revision, seed, dtype (BF16), batch /
   context length, and software versions (driver/CUDA/torch/AReno, `pip freeze`).
2. Use one supported small text-only dense model that fits comfortably in
   memory (e.g. Qwen3-0.6B; optionally repeat for Qwen3-1.7B). Keep identical
   checkpoint settings (`--activation-checkpointing` on/off) between baseline
   (`--activation-compression none` or omitted) and adaptive
   (`--activation-compression adaptive`) runs.
3. Wrap every run with `run_with_memory_peak.py` to capture CUDA
   `max_memory_allocated` / `max_memory_reserved` from the spawned worker
   processes (the CLI runs training in `spawn` workers, so the wrapper installs
   a `sitecustomize` exit hook and reports `measurement:
   worker_process_peak`; the parent process itself holds no CUDA tensors), and
   pass `--metrics-log-dir` so TensorBoard events record the native training
   metrics (including `train/logp_abs_diff_mean` and `train/actc_*`).
4. Warm up 2 steps and measure at least 10 steps (for example `--max-steps 14`:
   report steps 3-14). Do not overlap setup/config validation with measured
   steps.
5. Fixed data/budget, at least 3 seeds for SFT (and optionally GSPO):
   final validation loss must be at most +2% over baseline; for RL report the
   reward curve and mean final-window reward within 0.05 of baseline on [0, 1].
6. Confirm the public `Trainer` end-to-end path (updates + save/resume):
   `save_checkpoint` writes `activation_compression_plan.json` next to the
   weights; resuming from that checkpoint reuses the plan (no new `actc
   calibrated` log line at step 0) and reports the same storage ratio.
7. For unified-memory devices also report system memory; do not count CPU
   offload as total memory savings.

Example loop (single GPU, Alpaca SFT, 3 seeds, baseline vs adaptive):

```bash
set -e
for seed in 0 1 2; do
  for mode in none adaptive; do
    python examples/activation_compression/run_with_memory_peak.py \
      --report "runs/sft_seed${seed}_${mode}/memory.json" -- \
      train --algo sft --ckpt Qwen/Qwen3-0.6B \
        --dataset-path yahma/alpaca-cleaned \
        --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
        --tp-size 1 --world-size 1 --batch-size 2 --mini-bs 1 \
        --max-steps 300 --seed "$seed" \
        --activation-compression "$mode" \
        --activation-compression-error-budget 0.01 \
        --save-path "runs/sft_seed${seed}_${mode}/ckpt" \
        --metrics-log-dir "runs/sft_seed${seed}_${mode}/metrics" \
        > "runs/sft_seed${seed}_${mode}/train.log" 2>&1
  done
done
```

Step timing can be derived from adjacent `global_step` timestamps in the
TensorBoard events or from the trainer log; compression overhead is the
adaptive-versus-baseline difference. Gradient error comes from the `actc
calibrated` / `actc recheck` log lines (`calibration_error`,
`validation_error`) and `train/actc_ratio`; saved activation bytes including
codes, scales and outlier metadata are reported per step as
`train/actc_codes_bytes`, `train/actc_scale_bytes`,
`train/actc_outlier_bytes`, `train/actc_raw_bytes`, `train/actc_stored_bytes`;
`train/actc_workspace_bytes` is the FP32 reconstruction workspace.

### Report template

Fill after the GPU runs (all numbers must come from saved logs/JSON):

| Model | Path | Seed | Peak allocated GiB | Peak reserved GiB | Step time ms | Saved act. raw -> stored (GiB) | Stored/raw | `train/logp_abs_diff_mean` | Val loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | baseline | 0..2 | | | | | | | |
| Qwen3-0.6B | adaptive | 0..2 | | | | | | | |

| Model | Budget | Calibration err | Held-out err | Final val loss delta vs baseline | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | 1% | | | | |

Keep raw logs, `memory.json`, TensorBoard event files and the exact commands
with each report.
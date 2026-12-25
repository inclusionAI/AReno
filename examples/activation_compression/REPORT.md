# Adaptive saved-activation compression: reproducibility report

Date: 2026-12-25 (UTC). Branch: `feat/activation-compression` on top of
`fb8150d`. This report records the smoke, 3-seed SFT and 3-seed GSPO runs
requested by issue #591, with raw logs committed under
`examples/activation_compression/results/baseline_acceptance_2026-12-25/`.
It is a small-scale local reproducibility report on an 8 GiB consumer card,
not a claim of full-Alpaca training quality.

## Environment and fixed configuration

| Item | Value |
| --- | --- |
| Hardware | NVIDIA GeForce RTX 5060 Ti, 8151 MiB, WSL2 Ubuntu 26.04 |
| Driver / CUDA / PyTorch | 621.47 / CUDA 13.2 / `torch==2.16.0+cu132` (capability sm_120) |
| Python / AReno deps | Python 3.12.16, `transformers==5.24.1`, `datasets==5.0.1` |
| Checkpoints | `openai-community/gpt2` (124M, `model.safetensors` sha256 `248dfc391186...`), `Qwen/Qwen3-0.6B` from ModelScope master (`config.json` sha256 `660db3b7...`, `model.safetensors` sha256 `f47f71177f32...`, 1,503,300,328 B) |
| Training dtype | BF16 weights/activations; full-parameter SFT / GSPO |
| SFT fixed batch/context | `--batch-size 2 --mini-bs 1 --max-prompt-tokens 128 --max-new-tokens 64`, `--max-steps 14` (steps 0-1 warmup, steps 2-13 measured) |
| GSPO fixed batch/context | `--algo gspo --batch-size 2 --n-samples 2 --mini-bs 1 --max-prompt-tokens 64 --max-new-tokens 16 --max-steps 14` (steps 0-1 warmup, steps 2-13 measured), sampling temperature 1.0, top_p 1.0, top_k disabled |
| Seeds | 0, 1, 2 (Qwen3 SFT and GSPO 3-seed comparisons), seed 0 (smoke and save/resume runs) |
| SFT data | 64-row local arithmetic Alpaca JSONL (no external data required); 3-seed comparison uses a disjoint split: 48 train / 16 held-out validation rows |
| GSPO data / reward | 16-row local arithmetic prompt JSONL `acceptance/rl_smoke.jsonl`; bounded synthetic conciseness reward `acceptance/reward_smoke.py` in [0, 1] that exercises the native RL trainer and metric path (not a benchmark quality claim) |
| Measurement | `examples/activation_compression/run_with_memory_peak.py`, `measurement="worker_process_peak"` from the spawned training worker; CUDA `max_memory_allocated` / `max_memory_reserved` |

Qwen3-0.6B requires `--adam-4bit` to fit the 8 GiB card (FP32 Adam and
`--adam-8bit` trigger host-memory fallback and are unusably slow at this size).

All run commands are stored verbatim in `memory.json["command"]` inside each
run directory; the same commands appear in the raw acceptance script
(`acceptance/run_acceptance.sh` is the template).

## GPT-2 14-step smoke (seed 0, 64-row data)

Command:

```bash
python examples/activation_compression/run_with_memory_peak.py \
  --report runs/gpt2_adaptive/memory.json -- \
  train --algo sft --ckpt /path/to/gpt2 \
  --dataset-path sft_smoke.jsonl \
  --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
  --tp-size 1 --world-size 1 --batch-size 2 --mini-bs 1 \
  --max-prompt-tokens 128 --max-new-tokens 64 \
  --max-steps 14 --seed 0 \
  --activation-compression adaptive \
  --activation-compression-error-budget 0.01
```

| Mode | Exit | Peak allocated | Peak reserved | Mean step s (steps 2-13) | Stored/raw | Calibration / held-out grad err |
| --- | --- | --- | --- | --- | --- | --- |
| none | 0 | 2,441,824,768 B (2.274 GiB) | 2,579,496,960 B (2.402 GiB) | 0.6759 | 1.000 | n/a |
| adaptive | 0 | 2,441,824,768 B (2.274 GiB) | 2,579,496,960 B (2.402 GiB) | 0.6813 | 0.561 (13/13 slots: 12x8-bit, 1x4-bit) | 0.4269% / 0.3590% |

Per-step adaptive storage at this length: raw 299,520 B -> stored 168,024 B
(codes 144,000 + scales 18,720 + outlier metadata 5,304); FP32 reconstruction
workspace 599,040 B; host-offloaded 160,416 B. Save/resume smoke: a 2-step
checkpoint wrote `activation_compression_plan.json`; resuming from
`step_000002` emitted no new `actc calibrated` line and reported the same
stored/raw ratio 0.561.

## Qwen3-0.6B 14-step smoke (seed 0, 64-row data, `--adam-4bit`)

| Mode | Exit | Peak allocated | Peak reserved | Mean step s (steps 2-13) | Stored/raw | Calibration / held-out grad err |
| --- | --- | --- | --- | --- | --- | --- |
| none | 0 | 6,194,295,808 B (5.77 GiB) | 6,316,621,824 B (5.88 GiB) | 2.551 | 1.000 | n/a |
| adaptive | 0 | 6,194,295,808 B (5.77 GiB) | 6,316,621,824 B (5.88 GiB) | 1.883 | 0.942 (4/29 slots, 8-bit) | 0.7839% / 0.7737% |

## Qwen3-0.6B SFT 3-seed validation comparison (`--adam-4bit`)

Command pattern (run for each `seed in 0 1 2` and `mode in none adaptive`, with
`--shuffle --seed "$seed" --validation-dataset-path sft_quality_val16.jsonl
--eval-interval 7 --eval-batches 8`):

```bash
python examples/activation_compression/run_with_memory_peak.py \
  --report runs/s${seed}_${mode}/memory.json -- \
  train --algo sft --ckpt /path/to/qwen3_0.6b \
  --dataset-path sft_quality_train48.jsonl \
  --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
  --validation-dataset-path sft_quality_val16.jsonl \
  --eval-interval 7 --eval-batches 8 \
  --shuffle --seed "$seed" \
  --tp-size 1 --world-size 1 --batch-size 2 --mini-bs 1 \
  --max-prompt-tokens 128 --max-new-tokens 64 --max-steps 14 \
  --adam-4bit --activation-compression "$mode" \
  --activation-compression-error-budget 0.01
```

| Seed | Mode | Peak allocated B | Peak reserved B | Mean step s | Stored/raw (steps 2-13) | Compressed slots | Grad err cal / held-out | Val loss @ step 14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | none | 6,194,295,808 | 6,316,621,824 | 1.759 | 1.000 | 0/29 | n/a | 7.413253 |
| 0 | adaptive | 6,194,295,808 | 6,316,621,824 | 1.770 | 0.927 | 5/29 | 0.7524% / 0.7491% | 7.398762 (-0.20%) |
| 1 | none | 6,194,295,808 | 6,316,621,824 | 2.236 | 1.000 | 0/29 | n/a | 7.472876 |
| 1 | adaptive | 6,194,295,808 | 6,316,621,824 | 1.859 | 0.913 | 6/29 | 0.8357% / 0.8239% | 7.492390 (+0.26%) |
| 2 | none | 6,194,295,808 | 6,316,621,824 | 1.781 | 1.000 | 0/29 | n/a | 7.452886 |
| 2 | adaptive | 6,194,295,808 | 6,316,621,824 | 1.800 | 0.913 | 6/29 | 0.8239% / 0.8304% | 7.449919 (-0.04%) |

Mean final validation loss: baseline 7.446339, adaptive 7.447023, **delta
+0.0092%** (acceptance threshold: <= +2%). Each seed stays within +/-0.26%.
All six runs exited 0 with no step fallback (`actc_slots_compressed > 0`,
`actc_ratio < 1` on every measured step), including variable-length batches.
Adaptive wall time is ~160.9 s vs ~50.7 s baseline, the difference being the
one-time calibration at step 0 (~117-118 s); measured per-step time is ~1.81 s
vs ~1.93 s baseline.

## Qwen3-0.6B GSPO 3-seed acceptance (`--adam-4bit`)

Command pattern (run for each `seed in 0 1 2` and `mode in none adaptive`):

```bash
python examples/activation_compression/run_with_memory_peak.py \
  --report runs/gspo/s${seed}_${mode}/memory.json -- \
  train --algo gspo --ckpt /path/to/qwen3_0.6b \
  --dataset-path examples/activation_compression/acceptance/rl_smoke.jsonl \
  --reward-fn-path examples/activation_compression/acceptance/reward_smoke.py \
  --tp-size 1 --world-size 1 --batch-size 2 --n-samples 2 --mini-bs 1 \
  --max-prompt-tokens 64 --max-new-tokens 16 --max-steps 14 \
  --seed "$seed" --adam-4bit \
  --activation-compression "$mode" \
  --activation-compression-error-budget 0.01 \
  --save-interval 14 --save-path runs/gspo/s${seed}_${mode}/ckpt \
  --metrics-log-dir runs/gspo/s${seed}_${mode}/metrics
```

| Seed | Mode | Peak allocated B | Peak reserved B | Mean step s (2-13) | Stored/raw (2-13) | Compressed slots | Grad err cal / held-out | Reward mean (2-13) | Tail-4 reward (10-13) | Native `train/logp_abs_diff_mean` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | none | 6,194,323,968 | 6,291,456,000 | 3.946 | 1.000 | 0/29 | n/a | 0.098021 | 0.089063 | 0.0 (all steps) |
| 0 | adaptive | 6,194,323,968 | 6,291,456,000 | 3.511 | 0.927 | 5/29 | 0.7637% / 0.6885% | 0.097188 | 0.100938 | 0.0 (all steps) |
| 1 | none | 6,194,323,968 | 6,291,456,000 | 3.854 | 1.000 | 0/29 | n/a | 0.090625 | 0.084375 | 0.0 (all steps) |
| 1 | adaptive | 6,194,323,968 | 6,291,456,000 | 3.715 | 0.927 | 5/29 | 0.8364% / 0.8316% | 0.094063 | 0.093750 | 0.0 (all steps) |
| 2 | none | 6,194,323,968 | 6,291,456,000 | 3.362 | 1.000 | 0/29 | n/a | 0.089583 | 0.081250 | 0.0 (all steps) |
| 2 | adaptive | 6,194,323,968 | 6,291,456,000 | 4.247 | 0.927 | 5/29 | 0.8199% / 0.8276% | 0.093750 | 0.095000 | 0.0 (all steps) |

GSPO 3-seed aggregate over measured steps 2-13:

- Reward mean: baseline 0.092743, adaptive 0.095000, **adaptive - baseline =
  +0.002257** (well inside the "not lower by more than 0.05" requirement).
- Last-4-step reward mean (steps 10-13): baseline 0.084896, adaptive 0.096563,
  delta **+0.011667**.
- Per-step reward curve (mean across seeds 0-2; full per-seed values in
  `gspo_reward_curves.csv`):

| Step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0.09958 | 0.09125 | 0.09250 | 0.08750 | 0.09750 | 0.10042 | 0.10125 | 0.09667 | 0.09875 | 0.09875 | 0.07875 | 0.08167 | 0.07917 | 0.10000 |
| adaptive | 0.09208 | 0.09125 | 0.08917 | 0.07417 | 0.08875 | 0.10458 | 0.10708 | 0.10750 | 0.08333 | 0.09917 | 0.09333 | 0.09583 | 0.10333 | 0.09375 |

- `train/logp_abs_diff_mean`: read from the native `train_stats` emitted by
  `PolicyOnlyTrainer` (and logged as the TensorBoard scalar
  `train/logp_abs_diff_mean`). It is **0.0 on every step of all 6 runs**
  (`logp_abs_diff_mean` and `logp_diff_mean` both 0.0; rollout and train
  logprobs means match to float rounding). No substitute metric is computed.
  This is expected for the native attention/backend path at BF16 because
  rollout and training evaluate the same policy with identical kernels; an
  alternate backend/compile path can produce non-zero values.
- Adaptive wall time ~190.8 s vs ~65.7 s baseline. The extra ~125 s is the
  one-time calibration at step 0 (step train time ~122.8 / 114.7 / 137.6 s
  vs ~2.7 / 2.0 / 2.3 s baseline). Measured per-step end-to-end time is
  ~3.825 s adaptive vs ~3.721 s baseline (~+2.8%, within run-to-run noise).
- Peak CUDA allocated/reserved is identical between baseline and adaptive
  (6.19 GB / 6.29 GB) because weights, optimizer state and forward-time
  activations dominate at this tiny batch/length; compression only reduces
  payload retained between forward and backward (stored/raw 0.9274, i.e. 5 of
  29 slots compressed to 8-bit, saving ~7.3% of saved activation bytes
  including metadata). No CPU-offload trick is counted as memory savings.

## Public Trainer save/resume acceptance

All save/resume runs use the public `areno train` CLI / trainer path with
`--metrics-log-dir`; adaptive runs load `activation_compression_plan.json`
from the checkpoint directory.

| Path | Source -> resumed steps | Exit | Peak alloc / reserved B | Plan behavior | Result |
| --- | --- | --- | --- | --- | --- |
| GSPO none | seed-0 `step_000014` -> 2 update steps | 0 | 6,194,319,872 / 6,291,456,000 | no plan | reward 0.097500, native `train/logp_abs_diff_mean` 0.0 |
| GSPO adaptive | seed-0 `step_000014` -> 2 update steps | 0 | 6,194,319,872 / 6,291,456,000 | plan reused; no new `actc calibrated` line; 5/29 slots, ratio 0.92741 | reward 0.098750, native `train/logp_abs_diff_mean` 0.0 |
| SFT none | 2 saved steps (`step_000002`) -> 2 resumed steps | 0 | 6,194,295,808 / 6,316,621,824 | no plan | resumed val loss 8.223504 |
| SFT adaptive | 2 saved steps (`step_000002`) -> 2 resumed steps | 0 | 6,194,295,808 / 6,316,621,824 | plan reused; no new `actc calibrated` line; 5/29 slots, ratio 0.92747 | resumed val loss 8.244364 (+0.2536% vs none resume) |

The SFT initial 2-step adaptive run calibrated 5/29 slots at step 0
(calibration 0.7524%, held-out 0.7491%, same as the 14-step run) and wrote
`ckpt/step_000002/activation_compression_plan.json`; the resumed run emitted
no calibration line and applied the same 5-slot 8-bit plan immediately. The
GSPO adaptive checkpoint `ckpt/step_000014/activation_compression_plan.json`
was likewise reused. Checkpoint weights (~1.5 GB each) are not committed to
the repository; the small plan JSON files are copied under `ckpt_plans/`.

## Calibration robustness fix found during acceptance

The first seed-2 GSPO adaptive attempt hit a zero-advantage calibration batch:
all reference parameter gradients were zero, so
`relative_grad_error(...)` returned `0/0 -> 0.0` for every bit width and the
greedy selector picked 2-bit codes for all 29 slots with 0.0000% reported
error. That would silently over-compress in real RL runs with a tie group.
`calibrate_plan` now detects zero reference-gradient norm before measuring
slot sensitivities, returns an all-uncompressed plan with `skipped=True`
(`rounds=0`), and the trainer retries calibration on the next step (at most
once) instead of trusting `0/0`. A CPU regression test
(`test_calibration_skips_zero_reference_gradients`) covers this. The seed-2
adaptive GSPO run was then repeated with the fixed code and produced the
normal 5/29 8-bit plan reported above.

## Acceptance notes and limitations

- Gradient errors are relative L2 against the uncompressed reference gradient;
  both calibration and independent held-out batch are <= 1% in every run.
- Saved activation bytes include codes, scales and outlier metadata and are
  strictly below the BF16 raw bytes. `actc_offloaded_bytes` is host offload and
  is **not** counted as a CUDA memory reduction; peak CUDA allocated/reserved is
  reported unchanged because model weights and optimizer state dominate at this
  short sequence length.
- GSPO seeds: each run records `--seed` 0/1/2 and its full command. In this
  AReno revision `PolicyOnlyTrainer` does not populate `SamplingParams.seed`,
  so CUDA stochastic sampling uses the process RNG; the three GSPO runs are
  independent stochastic realizations rather than bitwise-replayable seeds.
  SFT `--seed` drives the dataset shuffle. This is an upstream trainer
  limitation outside this activation-compression change.
- The GSPO dataset/reward are a tiny synthetic smoke task (16 prompts, bounded
  length-based reward, 16 new tokens per response) used to exercise the native
  RL trainer, reward logging, rollout-vs-train logprob metric and
  save/resume on an 8 GiB card. It is not a claim about real RL task quality.
- Raw logs and artifacts are committed under
  `examples/activation_compression/results/baseline_acceptance_2026-12-25/`:
  - `gspo/s{0,1,2}_{none,adaptive}/`: `train.log`, `memory.json`,
    `metrics/{events.out.tfevents.*,areno_run_config.*,rollout_samples.*,agent_events.*}`;
  - `sft/quality/s{0,1,2}_{none,adaptive}/`: `train.log`, `memory.json`,
    `metrics/{validation_metrics.jsonl,events.out.tfevents.*,...}`;
  - `save_resume/gspo_resume/*`, `save_resume/sft_resume/*`: resumed run logs,
    memory reports, metrics and source-run configs;
  - `ckpt_plans/*.plan.json`: persisted compression plans extracted from
    checkpoints;
  - `summary.json` (machine-readable parse of all runs), `gspo_reward_curves.csv`
    (per-step rewards/native logp/step times/actc ratio),
    `acceptance_status.log`, `s2_adaptive_rerun.status`;
  - `acceptance/summarize_results.py` regenerates `summary.json` and
    `gspo_reward_curves.csv` from the raw logs only;
  - original WSL working copies remain at `/home/xiekai/areno_runs/acceptance/`
    and `/home/xiekai/areno_runs/quality/` (including full checkpoints).
- This is a 14-step, 48-row SFT / 16-prompt GSPO local check on an 8 GiB
  consumer card; it validates the end-to-end public Trainer path,
  storage/error accounting, memory-peak measurement, save/resume, 3-seed loss
  parity and native RL logprob/reward reporting, but does not replace a long
  Alpaca-scale training run. Early smoke outputs for GPT-2/Qwen remain under
  `/home/xiekai/areno_runs/{gpt2_*,qwen_*}` in WSL.
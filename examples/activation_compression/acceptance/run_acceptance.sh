#!/bin/bash
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARENO_ROOT="${ARENO_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ARENO_ROOT" || exit 1
PYTHON="${PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the local Qwen3-0.6B checkpoint directory}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to the directory holding sft_quality_train48.jsonl and sft_quality_val16.jsonl}"
OUT="${OUT_DIR:-$HOME/areno_runs/acceptance}"
DATA="$DATA_DIR"
RLDATASET="${RLDATASET:-$ARENO_ROOT/examples/activation_compression/acceptance/rl_smoke.jsonl}"
REWARD="${REWARD:-$ARENO_ROOT/examples/activation_compression/acceptance/reward_smoke.py}"
rm -rf "$OUT"
mkdir -p "$OUT"/gspo "$OUT"/gspo_resume "$OUT"/sft_resume
STATUS="$OUT/status.log"
echo "start $(date -u +%FT%TZ)" >> "$STATUS"

# 1) GSPO 3 seeds, 14 steps (2 warmup + 12 measured), baseline vs adaptive
for seed in 0 1 2; do
  for mode in none adaptive; do
    dir="$OUT/gspo/s${seed}_${mode}"
    mkdir -p "$dir"
    if [ "$mode" = adaptive ]; then
      EXTRA="--activation-compression adaptive --activation-compression-error-budget 0.01"
    else
      EXTRA="--activation-compression none"
    fi
    $PYTHON examples/activation_compression/run_with_memory_peak.py \
      --report "$dir/memory.json" -- \
      train --algo gspo --ckpt "$MODEL_PATH" \
      --dataset-path "$RLDATASET" --reward-fn-path "$REWARD" \
      --tp-size 1 --world-size 1 --batch-size 2 --n-samples 2 --mini-bs 1 \
      --max-prompt-tokens 64 --max-new-tokens 16 \
      --max-steps 14 --seed "$seed" --adam-4bit $EXTRA \
      --save-interval 14 --save-path "$dir/ckpt" \
      --metrics-log-dir "$dir/metrics" \
      > "$dir/train.log" 2>&1
    echo "gspo seed=$seed mode=$mode rc=$?" >> "$STATUS"
  done
done

# 2) GSPO save/resume for both modes from seed 0 step-14 checkpoints
for mode in none adaptive; do
  src="$OUT/gspo/s0_${mode}"
  rdir="$OUT/gspo_resume/s0_${mode}"
  mkdir -p "$rdir"
  if [ "$mode" = adaptive ]; then
    EXTRA="--activation-compression adaptive --activation-compression-error-budget 0.01"
  else
    EXTRA="--activation-compression none"
  fi
  $PYTHON examples/activation_compression/run_with_memory_peak.py \
    --report "$rdir/memory.json" -- \
    train --algo gspo --ckpt "$src/ckpt/step_000014" \
    --dataset-path "$RLDATASET" --reward-fn-path "$REWARD" \
    --tp-size 1 --world-size 1 --batch-size 2 --n-samples 2 --mini-bs 1 \
    --max-prompt-tokens 64 --max-new-tokens 16 \
    --max-steps 2 --seed 0 --adam-4bit $EXTRA \
    --metrics-log-dir "$rdir/metrics" \
    > "$rdir/train.log" 2>&1
  echo "gspo_resume mode=$mode rc=$?" >> "$STATUS"
done

# 3) SFT save/resume for both modes (public Trainer path, fixed 48-train dataset)
for mode in none adaptive; do
  src="$OUT/sft_resume/${mode}_src"
  rdir="$OUT/sft_resume/${mode}_resume"
  mkdir -p "$src" "$rdir"
  if [ "$mode" = adaptive ]; then
    EXTRA="--activation-compression adaptive --activation-compression-error-budget 0.01"
  else
    EXTRA="--activation-compression none"
  fi
  $PYTHON examples/activation_compression/run_with_memory_peak.py \
    --report "$src/memory.json" -- \
    train --algo sft --ckpt "$MODEL_PATH" \
    --dataset-path "$DATA/sft_quality_train48.jsonl" \
    --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
    --validation-dataset-path "$DATA/sft_quality_val16.jsonl" \
    --eval-interval 2 --eval-batches 8 \
    --shuffle --seed 0 \
    --tp-size 1 --world-size 1 --batch-size 2 --mini-bs 1 \
    --max-prompt-tokens 128 --max-new-tokens 64 \
    --max-steps 2 --adam-4bit $EXTRA \
    --save-interval 2 --save-path "$src/ckpt" \
    --metrics-log-dir "$src/metrics" \
    > "$src/train.log" 2>&1
  echo "sft_resume_src mode=$mode rc=$?" >> "$STATUS"
  $PYTHON examples/activation_compression/run_with_memory_peak.py \
    --report "$rdir/memory.json" -- \
    train --algo sft --ckpt "$src/ckpt/step_000002" \
    --dataset-path "$DATA/sft_quality_train48.jsonl" \
    --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
    --validation-dataset-path "$DATA/sft_quality_val16.jsonl" \
    --eval-interval 2 --eval-batches 8 \
    --shuffle --seed 0 \
    --tp-size 1 --world-size 1 --batch-size 2 --mini-bs 1 \
    --max-prompt-tokens 128 --max-new-tokens 64 \
    --max-steps 2 --adam-4bit $EXTRA \
    --metrics-log-dir "$rdir/metrics" \
    > "$rdir/train.log" 2>&1
  echo "sft_resume mode=$mode rc=$?" >> "$STATUS"
done
echo "ALL_DONE $(date -u +%FT%TZ)" >> "$STATUS"
#!/bin/bash
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARENO_ROOT="${ARENO_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ARENO_ROOT" || exit 1
PYTHON="${PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the local Qwen3-0.6B checkpoint directory}"
OUT="${OUT_DIR:-$HOME/areno_runs/acceptance}"
RLDATASET="${RLDATASET:-$ARENO_ROOT/examples/activation_compression/acceptance/rl_smoke.jsonl}"
REWARD="${REWARD:-$ARENO_ROOT/examples/activation_compression/acceptance/reward_smoke.py}"
OLD="$OUT/gspo/s2_adaptive_pre_fix_zero_grad"
NEW="$OUT/gspo/s2_adaptive"
if [ -d "$NEW" ] && [ ! -d "$OLD" ]; then
  mv "$NEW" "$OLD"
fi
rm -rf "$NEW"
mkdir -p "$NEW"
$PYTHON examples/activation_compression/run_with_memory_peak.py \
  --report "$NEW/memory.json" -- \
  train --algo gspo --ckpt "$MODEL_PATH" \
  --dataset-path "$RLDATASET" \
  --reward-fn-path "$REWARD" \
  --tp-size 1 --world-size 1 --batch-size 2 --n-samples 2 --mini-bs 1 \
  --max-prompt-tokens 64 --max-new-tokens 16 \
  --max-steps 14 --seed 2 --adam-4bit \
  --activation-compression adaptive --activation-compression-error-budget 0.01 \
  --save-interval 14 --save-path "$NEW/ckpt" \
  --metrics-log-dir "$NEW/metrics" \
  > "$NEW/train.log" 2>&1
echo "s2_adaptive_rerun rc=$? $(date -u +%FT%TZ)" > "$OUT/s2_adaptive_rerun.status"
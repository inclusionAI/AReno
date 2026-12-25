#!/bin/bash
set -u
export PATH=/home/xiekai/areno-gpu-venv/bin:$PATH
cd /mnt/d/project/AReno
PY=/home/xiekai/areno-gpu-venv/bin/python
OUT=/home/xiekai/areno_runs/acceptance
OLD="$OUT/gspo/s2_adaptive_pre_fix_zero_grad"
NEW="$OUT/gspo/s2_adaptive"
if [ -d "$NEW" ] && [ ! -d "$OLD" ]; then
  mv "$NEW" "$OLD"
fi
rm -rf "$NEW"
mkdir -p "$NEW"
$PY examples/activation_compression/run_with_memory_peak.py \
  --report "$NEW/memory.json" -- \
  train --algo gspo --ckpt /home/xiekai/models/qwen3_0.6b \
  --dataset-path /mnt/d/project/AReno/examples/activation_compression/acceptance/rl_smoke.jsonl \
  --reward-fn-path /mnt/d/project/AReno/examples/activation_compression/acceptance/reward_smoke.py \
  --tp-size 1 --world-size 1 --batch-size 2 --n-samples 2 --mini-bs 1 \
  --max-prompt-tokens 64 --max-new-tokens 16 \
  --max-steps 14 --seed 2 --adam-4bit \
  --activation-compression adaptive --activation-compression-error-budget 0.01 \
  --save-interval 14 --save-path "$NEW/ckpt" \
  --metrics-log-dir "$NEW/metrics" \
  > "$NEW/train.log" 2>&1
echo "s2_adaptive_rerun rc=$? $(date -u +%FT%TZ)" > "$OUT/s2_adaptive_rerun.status"
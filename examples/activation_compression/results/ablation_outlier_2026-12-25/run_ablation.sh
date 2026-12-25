#!/bin/bash
set -u
export PATH=/home/xiekai/areno-gpu-venv/bin:$PATH
cd /mnt/d/project/AReno
PY=/home/xiekai/areno-gpu-venv/bin/python
OUT=/home/xiekai/areno_runs/ablation
DATA=/home/xiekai/areno_runs/data
rm -rf "$OUT"
mkdir -p "$OUT"
STATUS="$OUT/status.log"
echo "start $(date -u +%FT%TZ)" >> "$STATUS"
for seed in 0 1 2; do
  for mode in fixed64 adaptive; do
    dir="$OUT/s${seed}_${mode}"
    mkdir -p "$dir"
    if [ "$mode" = fixed64 ]; then
      EXTRA="--activation-compression adaptive --activation-compression-error-budget 0.01 --activation-compression-outlier-divisors 64"
    else
      EXTRA="--activation-compression adaptive --activation-compression-error-budget 0.01 --activation-compression-outlier-divisors 0,64,32"
    fi
    start=$(date +%s)
    $PY examples/activation_compression/run_with_memory_peak.py \
      --report "$dir/memory.json" -- \
      train --algo sft --ckpt /home/xiekai/models/qwen3_0.6b \
      --dataset-path "$DATA/sft_quality_train48.jsonl" \
      --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
      --validation-dataset-path "$DATA/sft_quality_val16.jsonl" \
      --eval-interval 7 --eval-batches 8 \
      --shuffle --seed "$seed" \
      --tp-size 1 --world-size 1 --batch-size 2 --mini-bs 1 \
      --max-prompt-tokens 128 --max-new-tokens 64 --max-steps 14 \
      --adam-4bit $EXTRA \
      --save-interval 14 --save-path "$dir/ckpt" \
      --metrics-log-dir "$dir/metrics" \
      > "$dir/train.log" 2>&1
    rc=$?
    end=$(date +%s)
    echo "seed=$seed mode=$mode rc=$rc wall=$((end-start))s end=$(date -u +%FT%TZ)" >> "$STATUS"
    if [ -f "$dir/ckpt/step_000014/activation_compression_plan.json" ]; then
      cp "$dir/ckpt/step_000014/activation_compression_plan.json" "$dir/plan.json"
    fi
    rm -rf "$dir/ckpt"
  done
done
echo "ALL_DONE $(date -u +%FT%TZ)" >> "$STATUS"
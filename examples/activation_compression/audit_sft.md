# Auditing saved-activation experiments

A plan can meet a gradient budget at calibration and drift later. The
[saved-plan probe](https://github.com/inclusionAI/AReno/blob/dde9c42f5458a901a51ed87207e142f6c3cf7f3d/examples/activation_compression/results/sft/gradient_error/actc_once_s1_step300_saved_plan.json)
for a Qwen3-0.6B run illustrates this. The first held-out error was 0.762%.
All eight batches at step 300 exceeded 1%, even though final validation loss
changed very little.

[`audit_sft.py`](audit_sft.py) checks the SFT evidence for
[#591](https://github.com/inclusionAI/AReno/issues/591) offline with Python 3.10+.
It reads each run's `run.json` and `metrics.jsonl`, or a shared `runs.json`
keyed by directory name and compressed `metrics.jsonl.gz` logs. These are the
formats from [the experiment driver in #646](https://github.com/inclusionAI/AReno/blob/dde9c42f5458a901a51ed87207e142f6c3cf7f3d/examples/activation_compression/sft_validation.py).
No AReno installation, GPU or model download is needed for the audit.

## Replay the published logs

The tables below are independent calculations on
[the archived logs from #646](https://github.com/inclusionAI/AReno/tree/dde9c42f5458a901a51ed87207e142f6c3cf7f3d/examples/activation_compression/results).
The [original commands and configurations](https://github.com/inclusionAI/AReno/blob/dde9c42f5458a901a51ed87207e142f6c3cf7f3d/examples/activation_compression/README.md)
describe how the training data were produced. From the repository root in
Bash, extract only the recorded data into a temporary directory.

```bash
rev=dde9c42f5458a901a51ed87207e142f6c3cf7f3d
git fetch https://github.com/inclusionAI/AReno.git "$rev"
tmp=$(mktemp -d)
git archive "$rev" examples/activation_compression/results | tar -x -C "$tmp"
R="$tmp/examples/activation_compression/results"
A=examples/activation_compression/audit_sft.py

for mode in ckpt nockpt; do
  pair="$R/bench/q06_${mode}_mb64"
  python "$A" --baseline "${pair}_bf16" --adaptive "${pair}_actc"
done

# Deliberately permute the seed order. Expect exit 1 for seed 1, batches 0 through 7.
python "$A" --baseline "$R"/sft/bf16_s{3,2,1} --adaptive "$R"/sft/actc_once_s{1,2,3} \
  --probe "$R/sft/gradient_error/actc_once_s1_step300_saved_plan.json"
```

Exit **0** means the supplied checks passed. Exit **1** preserves the JSON
report with failed thresholds. Exit **2** identifies invalid or incomparable
evidence. For example, replacing `actc_once_s` with `actc_s` and omitting
`--probe` in the last command reports a source revision mismatch. The latter
runs used periodic checks on a different commit.

## What is compared

- Pair fresh runs by recorded seed. Require identical clean source revisions,
  model and data digests, environment and training settings across the group.
  Check contiguous updates and per-step target counts. Matching counts alone
  cannot establish that token IDs match.
- Require two warm-up steps and at least ten subsequent updates. Include
  warm-up in correctness checks. Compare storage and performance after warm-up.
  With validation enabled, require at least three seeds, the same validation
  token count and a final evaluation at the configured step. Compare mean
  final losses with the 2% limit.
- Check the selected plan's calibration and held-out errors against the tighter
  of 1% and the configured budget. An over-budget periodic check requires
  immediate recalibration or a full fallback. A fallback must keep all bytes at
  original precision. A run without a mean storage reduction fails the memory
  check. Any plan miss fails the audit.
- Repeat `--probe` for each available final checkpoint. Match the saved path
  to the training log and check **each** batch independently. Unprobed seeds
  have `final_probe: null`. The audit covers the supplied SFT evidence only.
  Trainer save/resume and native RL metrics require their own checks.

## Results from the archive

The logs record one NVIDIA RTX PRO 5000 72GB Blackwell, BF16, PyTorch
2.8.0+cu128, CUDA 12.8, Qwen3-0.6B and Alpaca. Both experiments used batches
of 128, microbatches of 64 and prompt/response limits of 256/512 tokens.
The JSON report includes the source revision, digests and software versions.

### Storage and timing

Seed 1, revision `3a8a0cd07296ab3c171096128d99f6e39a2e396e`, steps 3–14.
Storage is the mean per microbatch in MiB. The BF16 column counts the same
eligible slots at original precision. The last column is the largest logged
step value for reconstruction workspace, accounted for separately.

| Recompute | BF16 | Codes | Scales | Outliers | Kept | Stored | Reduction | Workspace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| On | 615.27 | 190.95 | 23.87 | 5.97 | 233.38 | 454.16 | 26.18% | 23.07 |
| Off | 2397.44 | 525.10 | 86.19 | 21.56 | 1018.38 | 1651.23 | 31.13% | 23.07 |

Each peak is the maximum over both training and optimizer phases. Throughput
divides total target tokens by total training time in the measured window.

| Recompute | Mode | Allocated GiB | Reserved GiB | Median step (s) | Target tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| On | BF16 | 14.409 | 15.146 | 2.0620 | 4252 |
| On | Adaptive | 14.412 | 15.217 | 2.0554 | 4236 |
| Off | BF16 | 21.957 | 24.711 | 1.6962 | 5138 |
| Off | Adaptive | 21.009 | 22.748 | 1.7431 | 4974 |

With recomputation on, saved activations shrank while peak allocation rose
slightly. With recomputation off, peak allocation fell by 0.95 GiB and median
step time rose by 2.77%.

### Calibration and final validation

Revision `e1b76396568ed21fc2c7f069b2f0fef7ecae5045`, recomputation on,
calibration at step 1 only, 300 updates, 1,000 validation rows.

| Seed | Calibration | Held out | BF16 loss | Adaptive loss | Final probe within budget |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 0.768% | 0.762% | 1.333049 | 1.333138 | 0/8 |
| 2 | 0.664% | 0.731% | 1.332613 | 1.332685 | Unmeasured |
| 3 | 0.780% | 0.805% | 1.332728 | 1.332812 | Unmeasured |

Mean loss increased by 0.0061%. Seed 1's final relative L2 errors ranged
from 1.588% to 1.693%. This failure applies to the plan calibrated once.
The periodically recalibrated run has a [separate probe](https://github.com/inclusionAI/AReno/blob/dde9c42f5458a901a51ed87207e142f6c3cf7f3d/examples/activation_compression/results/sft/gradient_error/actc_s1_step300_saved_plan.json).

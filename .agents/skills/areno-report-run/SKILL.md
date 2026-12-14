---
name: areno-report-run
description: Turn an AReno training attempt into metrics charts, a numeric summary and a verified Dashboard job URL. Use for reporting live or finished jobs, including 训练曲线 and 训练报告.
---

# Report an AReno run

Set SKILL_DIR to the absolute directory containing this SKILL.md. Work on the training host, under the training account. Identify the exact attempt from its command and absolute `--metrics-log-dir`. For a live run, label the snapshot step. Keep retries separate.

Before local AReno execution, follow [setup](../areno-setup/SKILL.md) on the target host. It checks the runtime and automatically clones and pip installs AReno if missing. Skip installation for offline artifact analysis.

1. Reuse the AReno Dashboard or start it with `areno dashboard --start --host 127.0.0.1 --port 8765` on a free port. CLI jobs register automatically. A startup message alone does not identify the job.
2. With TensorBoard installed, run the helper below. It checks the job list, detail and UI. It writes `metrics.svg` and `summary.json` even when Dashboard lookup fails. On a nonzero exit inspect the error before using any output. Omit `--dashboard` for offline reports.

```bash
python "$SKILL_DIR/scripts/report.py" "$METRICS" --output "$RUN/report" --dashboard http://127.0.0.1:8765
```

3. Open the chart. The JSON lists available tags and [step, value] pairs. Repeat `--tag` for custom series. Review reward, gradient, loss, logprob drift and step time where available. Positive reward fraction is meaningful as accuracy only for an appropriate verifier. Separate held-out evaluation from training metrics.
4. Return the chart, summary, exact command, exit status, observed step, checkpoint and evaluation evidence. Link the matching job. For remote runs use an authorized tunnel, e.g. `ssh -N -L 18765:127.0.0.1:8765 HOST`, and verify the forwarded job page and ID from the client before giving its URL. Keep the Dashboard private. If inaccessible, explain the cause and give the offline artifacts and reconnection steps. Never substitute a different job.

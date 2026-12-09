# Capture Dashboard metrics and build the notebook

Use `assets/report-template.ipynb` to guide the reader from environment setup and task checks through data, reward, training, inference, and checkpoint reuse. See `assets/demo-report.ipynb` for a filled fictional example. Put copyable commands and a representative input and output beside the steps they explain.

In the local experiment directory, keep `run.json`, `dataset-manifest.json`, `environment.json`, `train.log`, `metrics/scalars.json`, and `screenshots/` as available. The report helper reads `run.json` in this form.

```json
{
  "case": "Experiment name",
  "description": "What this case trains and what success means.",
  "facts": {
    "AReno revision": "Verified commit SHA",
    "Model": "Model ID and resolved revision or checkpoint",
    "Dataset": "Source and split, verified row count and transfer digest",
    "GPU": "GPU type, count and topology",
    "Run": "Attempt ID, start and end time, completed and requested steps, exit code",
    "Dashboard job": "Verified job ID",
    "Checkpoint": "Verified path and load result or disabled"
  },
  "command": ["areno", "train", "--algo", "gspo"],
  "guide": {
    "summary": "Observed run status and the result that matters to the reader.",
    "setup": "How to enter the verified environment and check its prerequisites.",
    "checks": "What a valid output looks like and how obvious shortcuts are checked.",
    "data": "How to stage the splits and recognize a valid sample.",
    "reward": "How the scorer works and examples that earn or fail to earn a reward.",
    "training": "Why the relevant settings were chosen and where to check progress.",
    "training_check": "What a reader should see after launching training and when it finishes.",
    "inference": "How to try the checkpoint, with an observed input and output.",
    "results": "What the results show about the success criterion and any measured baseline.",
    "reuse": "Which checkpoint to load and how to reload it."
  },
  "demo_url": "",
  "notes": ["Observed outcomes, recovery actions and any limits on interpretation."]
}
```

The `guide` fields accept Markdown. Write to the reader in the order they perform the steps. Explain why each action matters and give a concrete check before they move on. For a trained model, show the command or demo interaction, the actual input, and the observed response together. If a step failed, explain what stopped it and what the reader can reproduce from the available evidence.

Use `.agents/skills/areno-run-training/scripts/read_metrics.py` in the environment that has TensorBoard and the attempt's event files. Set `--last` at least as high as the number of steps observed and save its JSON output to `metrics/scalars.json`. Use `--metric` to retain the available target series or keep all series. Prefer `train/grad_norm`, `rollout/rewards_mean`, `train/rollout_logprobs_mean` or `rollout/logprobs_mean`, and `train/train_logprobs_mean`. Keep rollout and training logprobs distinct. A run may legitimately emit only a subset of the metrics.

Use a local Playwright environment and browser, or use the browser available to the agent. With Playwright, pass the verified Dashboard base address and job ID to the script. `--browser-channel chrome` can select an installed Chrome. Run from the AReno repository root.

```bash
python .agents/skills/areno-gpu-training-report/scripts/report.py "notebook/$experiment" \
  --dashboard-url "$dashboard_url" --job-id "$dashboard_job_id"
```

The helper opens the job in the real Dashboard, selects each available metric under **Metrics**, and captures the chart with smoothing set to zero. If Playwright or its Dashboard selectors are unavailable, use the browser UI on the same job and save the chart screenshots in `screenshots/`. Use the chart IDs `grad-norm`, `reward-mean`, `rollout-logprobs`, and `train-logprobs`, with filenames of the form `<chart-id>.png`. Record the exact selected series in `screenshots/index.json`, for example `{"job_id":"job-id","charts":{"grad-norm":{"tag":"train/grad_norm","file":"grad-norm.png"}}}`. An unavailable screenshot can have `{"reason":"Specific cause"}` in place of its file. Run the helper again without the Dashboard arguments to embed these captures.

The helper renders `report.ipynb` with run metadata, the command, scalar summaries and dashboard screenshots embedded as notebook attachments. The PNG files and source metrics remain accessible alongside it. Verify actual images, metric labels, step range, and reported completion before handing off the notebook.

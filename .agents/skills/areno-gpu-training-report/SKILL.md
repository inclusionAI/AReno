---
name: areno-gpu-training-report
description: Run an AReno experiment on a supplied GPU environment from a case description, dataset, and model. Use CUDA QLoRA by default when training. Use when asked to download data locally, upload it to the training host, run training, and deliver a Jupyter Notebook with AReno Dashboard metric screenshots.
---

# Run and Report AReno GPU Training

## Inputs

Use the experiment name, case description, dataset source, starting model, and GPU access method supplied by the user. Accept a local file or directory, a ModelScope dataset ID, or a user-provided download URL. A model can be a ModelScope ID or a checkpoint path. Use the supplied SSH alias or command, authenticated terminal, or environment connector, including its file transfer and port access methods. Keep credentials in the relevant auth mechanism.

Read AReno's `AGENTS.md` and `../areno-run-training/SKILL.md`. Resolve the algorithm and hooks from the case or a matching recipe. Use the user's step limit, topology and checkpoint settings. If the budget is unspecified, select a short real run appropriate to the case and state the limit. Confirm that batches across epochs can reach that limit. Ask only for inputs that remain necessary, such as an unresolved access method or RL reward.

## Run the experiment

1. Create `notebook/<experiment-name>/` under the local AReno repository root. Keep the supplied experiment name as one directory component and record its display name in `run.json`. For a distinct rerun of the same experiment, use an attempt subdirectory to preserve earlier evidence.
2. Follow `references/remote-workflow.md` to materialize the dataset locally, inspect its training schema, upload it, and verify the remote copy. Record source, split, revision when known, row count, and transfer digest in `dataset-manifest.json`.
3. Verify the remote checkout, AReno runtime, and GPU availability. Run the real `areno train` command with the verified remote dataset path and an attempt-specific metrics directory. Record the full command, job identity, logs and exit status. Start or reuse `areno dashboard` on the training host and verify that the job and metric directory match the attempt.
4. Monitor progress through the requested run limit or terminal failure. Recover within the authorized budget when the failure has a concrete fix. Give each retry its own metrics directory and keep the earlier failure evidence.
5. Copy the run evidence back to the local experiment directory. Open the actual Dashboard job and capture available gradient norm, mean reward, rollout logprobs and training logprobs. Follow `references/notebook.md` to generate `report.ipynb` from `assets/report-template.ipynb`. `assets/demo-report.ipynb` shows the filled structure with fictional results.

## Deliver

Write `report.ipynb` as a tutorial that someone can follow from the initial task to a verified result. For each key step, explain the purpose, give the action, and describe what the reader should see before continuing. Show one complete dataset example, the exact training command, and a verified inference request with its observed response. Explain how to interpret the evaluation and reuse the checkpoint. Verify that the notebook opens, embedded charts render, and numeric summaries agree with TensorBoard. Include the original PNGs and source evidence beside the notebook. For unavailable evidence, record the cause and last verified step. Return the notebook path, observed run status and Dashboard job link when reachable.

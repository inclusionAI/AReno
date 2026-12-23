---
name: areno-rsi-dataset-prepare
description: Prepare data before AReno RSI training and add targeted training cases when evaluation reveals weaknesses. Use for self-training, held-out splits, 数据集准备, 生成训练数据 or 按评测结果补数据.
---

# Prepare data for self-training

Run this skill first when asked to train in `areno-rsi`. Work in the session directory. This skill only prepares data. Never load a checkpoint, start a server or launch training here.

## Prepare the initial splits

1. Derive the task, judge, success criteria and constraints from the user. Choose the amount and mix of data based on task diversity, difficulty, verification cost and available budget. Cover meaningful variations and edge cases. Include enough independent held-out cases to assess each important category. Avoid padding with near-duplicates.
2. Write a task-specific `generate.py` defining `generate()` that yields dictionaries, or prepare a JSONL source from trusted data. Use a reproducible generator and independently verify targets. Never treat unchecked model completions as ground truth.
3. Give each case a `split` of `train` or `eval`, a `prompt`, and a short `category` describing the capability. Include a verified `expected` string for supervised training and exact-match evaluation. For a custom judge, include its required metadata. Assign related variants a shared `group` and keep the whole group on one side of the split.
4. Run the helper and check its reported counts. Replace `generate.py` with the JSONL path when importing data.

```bash
python3 "$ARENO_DATASET_SCRIPT" init generate.py
```

The helper writes `train.jsonl` and `eval.jsonl`. It rejects duplicate prompts, overlapping groups and attempts to replace existing splits. Reuse prepared files on follow-ups. Outside the launcher, resolve `ARENO_DATASET_SCRIPT` to this skill's `scripts/prepare.py`.

For training requests, run `areno-serve-eval` on the fixed held-out set before the first update. Use only `train.jsonl` for `areno-serve-train`. For preparation alone, stop after reporting the files and counts.

## Adapt to evaluation

Compare the measured overall and category scores with the user's goal, baseline and previous version. If results fall short, inspect weak categories and the training distribution. Decide whether more data would help. Generate fresh, independently verified training cases targeting the missing skills. Preserve coverage of previously strong categories. Never copy held-out prompts, answers or close variants into training.

```bash
python3 "$ARENO_DATASET_SCRIPT" extend additional.py
```

Use the same generator contract or a JSONL file. Extension accepts only training cases. Prioritize the new cases in the next authorized block and reassess after that update. Stop on the user's stopping rule or exhausted budget. If evidence is unreliable or progress stalls, report it instead of generating data indefinitely.

---
name: areno-serve-eval
description: Evaluate your live AReno model before training and after each update. Use for held-out scores, baseline comparisons, regression checks, 训前评估, 训中评测 or 自评.
---

# Evaluate your live model

In `areno-rsi`, the server is already running your model. Use its existing `ARENO_TRAIN_URL` and `ARENO_TRAIN_TOKEN`. Never start another server, launch a training job, load a checkpoint or print credentials.

1. For RSI training, start with `areno-rsi-dataset-prepare` and use its fixed `eval.jsonl` in the session work directory. Carry out any user-specified evaluation protocol. Keep all held-out prompts, answers and variants out of training.
2. Run the helper through Bash before the first update. The RSI training helper repeats the evaluation after every update. Omit the Bash tool's `timeout` for both helpers and wait for evaluation to finish. Pass the same `--judge` to both helpers when using custom scoring. For evaluation alone, run it once.
3. Read the JSON result and report the version, count, score and available changes from baseline and previous version. Flag negative changes. If the command fails, pause training and report why. Never infer a score from training loss or a saved checkpoint.

Use `by_category` to identify weak areas. When scores fall short, decide whether to extend training data with `areno-rsi-dataset-prepare`. Keep the held-out set fixed.

For exact match, put one JSON object per line with a unique `prompt` and a verified `expected` string. Specify the required answer format in the prompt. The helper ignores surrounding whitespace.

```bash
python3 "$ARENO_EVAL_SCRIPT" eval.jsonl
```

For other tasks, use the requested judge. Supply a trusted local Python file defining `score(case, answer)` that returns a number from 0 to 1, higher is better. Raise an error if the judge fails. Each case must have a `prompt` and can include private grading data.

```bash
python3 "$ARENO_EVAL_SCRIPT" eval.jsonl --judge judge.py
```

The helper sends only the prompt to `POST /v1/chat/completions` in a new conversation at temperature zero. It checks the server version before and after the run. Completed results go to `ARENO_EVAL_LOG`. Outside the launcher, use this skill's `scripts/eval.py` in a dedicated work directory. The default log is `eval-results.jsonl`.

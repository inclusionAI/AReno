---
name: areno-rsi-dataset-prepare
description: Generate or import training data, evaluation cases or both for AReno RSI. Use for self-training, held-out splits, 数据集准备, 生成训练数据 or 按评测结果补数据.
---

# Prepare data for self-training

Use this skill whenever you need new data. It works without a model, server, previous dataset or evaluation. If suitable data already exists, the training and evaluation skills can use it directly.

## Write cases

Provide a JSONL file or a trusted local Python script defining `generate()` that yields dictionaries. Set `split` to `train` (the default) or `eval`. The helper removes `split` and preserves the remaining fields. Choose fields for the consumer. Exact-match evaluation uses `prompt` and `expected`. Scored rollouts can use prompts and task-specific grading metadata.

For tool tasks, include `messages` and a top-level `tools` array of OpenAI function schemas in training and evaluation cases. Use the same schemas for both. Keep expected arguments and private labels outside the messages and tool definitions. When preparing SFT targets for tool use, supply the full assistant tool-call text in the model's native format.

```bash
python3 "$ARENO_DATASET_SCRIPT" init generate.py
```

**`init` replaces only the splits present in the input.** The default destinations are `train.jsonl` and `eval.jsonl`. Use `--train-output PATH` and `--eval-output PATH` to choose different files. Outside the launcher, use this skill's `scripts/prepare.py`.

## Append cases

```bash
python3 "$ARENO_DATASET_SCRIPT" extend additional.jsonl
```

`extend` appends to either or both outputs and creates missing files. Both commands report how many rows they wrote. Neither reads past cases, deduplicates prompts or enforces group membership.

Choose the data mix and size based on task diversity, coverage, verification cost and budget. Verify targets independently. For comparable evaluations, keep held-out examples and related variants separate from training. If scores fall short, use the category breakdown to decide which new training examples could help.

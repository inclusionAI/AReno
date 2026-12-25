---
name: areno-serve-eval
description: Inspect live chat inference and tool_calls or evaluate the current AReno model on supplied cases. Use for held-out scores, baseline comparisons, regression checks, 训前评估, 训中评测 or 自评.
---

# Evaluate your live model

In `areno-rsi`, the server is already running your model. Use its existing `ARENO_TRAIN_URL` and `ARENO_TRAIN_TOKEN`. Never start another server, launch a training job, load a checkpoint or print credentials.

Run this skill independently at any version. Each invocation scores the supplied cases from scratch. You can change the file or judge and repeat a measurement on the same weights. Outside the launcher, use this skill's `scripts/eval.py`.

For exact match, supply one JSON object per line with a `prompt` and verified `expected` string. The helper ignores surrounding whitespace. Add a `category` string for a breakdown by category.

```bash
python3 "$ARENO_EVAL_SCRIPT" eval.jsonl
```

For other tasks, supply a trusted Python file defining `score(case, answer)` that returns a finite number in the task's scoring units. Include any grading metadata in the case. Raise an error if the judge fails.

```bash
python3 "$ARENO_EVAL_SCRIPT" cases.jsonl --judge judge.py
```

## Inspect inference and tool calls

For tool tasks, include the actual OpenAI function definitions in the top-level `tools` array of each case. A tool name in the prompt or `tool_choice` alone cannot register a tool. Start by inspecting one response.

```json
{"messages":[{"role":"user","content":"Check order 7."}],"tools":[{"type":"function","function":{"name":"order_status","parameters":{"type":"object","properties":{"order_id":{"type":"integer"}},"required":["order_id"]}}}],"tool_choice":"required"}
```

```bash
python3 "$ARENO_EVAL_SCRIPT" --infer cases.jsonl
```

This sends the first case to the same chat endpoint as evaluation and returns `tools_sent` and the full `choice`. It skips judging and logging. If `tools_sent` is zero, check the case before diagnosing the model. If tools were supplied, inspect `choice.finish_reason`, `choice.message.tool_calls` and `choice.message.content`. A text reply or truncated response can occur even when the endpoint supports tools.

For scored evaluation with tools, use `--judge`. The `answer` in `score(case, answer)` is the assistant message dictionary. Its `content` can be null. Read each call's `function.name` and parse the JSON string in `function.arguments`. Check the arguments against the task's acceptance criteria. Never convert a plain text answer into a successful tool call. The report distinguishes `tool_cases` from `cases_with_tool_calls`. For text cases the judge receives the content string. The helper never executes tools.

The helper sends only the prompt or messages and tool settings to `POST /v1/chat/completions` in a fresh conversation at temperature zero. It checks the server version before and after the run. Optionally pin a specific version with `--expected-version VERSION`. Omit the Bash tool's timeout and wait for evaluation to finish.

Read the JSON result for the current version, count, score and optional `by_category`. **The measured v0 score is the pre-training baseline**, including when `baseline_score` is zero. No earlier model or evaluation is needed. When `ARENO_EVAL_LOG` is set, the helper appends a record with individual scores. It never reads that log.

For self-improvement, measure before training and explicitly repeat after updates. Compare measurements that use the same cases, judge and decoding settings. Report regressions and avoid inferring scores from training loss or checkpoints.

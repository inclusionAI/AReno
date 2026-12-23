---
name: areno-serve-train
description: In areno-rsi, train yourself through POST /train on the model already generating your replies. No checkpoint path is needed. Use for local self-training, scored GRPO or GSPO rollouts, supervised corrections, 在线训练, 阻塞式训练 or 训练自己 in Pi, Codex or Claude Code.
---

# Train the serving policy

**In `areno-rsi`, you are training yourself.** The server has already loaded the checkpoint that generates your replies. A successful `POST /train` updates your live LoRA weights in place. Your next reply uses the updated weights automatically.

Do not ask for a checkpoint path, search for model files, download weights or reload the model. Send only the training block. To save your updated weights, use `areno-serve-save` on the same server.

**Submit every weight update through the existing server's `POST /train` endpoint. Never run `areno train` or launch a separate training job. Never run `areno serve` or restart the server.**

The bundled `scripts/train.py train` command is an HTTP client. It sends one block to `POST /train` and waits for the server to update the live model.

`areno-rsi` supplies the current server's loopback URL (including its port) in `ARENO_TRAIN_URL` and its credential in `ARENO_TRAIN_TOKEN`. The helper reads both directly. Keep them unchanged. Never print the token or pass it as a command-line argument.

If either variable is missing, the server is unreachable or authentication fails, stop and report the problem. Do not guess a port or generate a new token.

Resolve `SKILL_DIR` to this file's parent. Outside `areno-rsi`, confirm the target model with `GET /v1/models` before training. For scored training, use its `POST /train/rollout` endpoint to sample.

Check that the task, accepted feedback source and update budget are clear. Default to one update when asked for a single training round. For explanation or payload preparation only, do not submit a block.

## Evaluate your own live model

Before training and after each completed update, send each held-out question to the same server in a fresh request. Replace `<question>` with the task input using a JSON encoder. Keep Pi history, tools, reference answers and the training token out of the request.

```bash
curl -fsS --noproxy '*' "$ARENO_TRAIN_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"<question>"}],"temperature":0,"stream":false}'
```

Score `choices[0].message.content` separately. Use the same questions, scoring and decoding settings for each version. If inference or scoring fails, pause training and report the failure. Keep evaluation cases out of training blocks.

## Choose one block

For verified text corrections, pipe a JSON object to the helper. Replace example data with actual authorized training data. The prompt is a user turn, the response is the target. Only the response and its EOS are supervised.

```bash
python3 "$SKILL_DIR/scripts/train.py" train <<'JSON'
{"algo":"sft","examples":[{"prompt":"What is 3 + 4?","response":"7"}],"mini_bs":1,"save":true}
JSON
```

For scored learning, sample the current policy before training. Keep each group intact. Use a separate prompt per call. Store the returned JSON and preserve completion order.

```bash
python3 "$SKILL_DIR/scripts/train.py" rollout <<'JSON'
{"prompt":"Write an SVG of a blue square centered inside a red circle.","n":4,"max_tokens":1024}
JSON
```

Evaluate every completion against the same task and rubric using the requested verifier. For SVG, evaluate the rendered output when visual judging is requested. A judge outage or missing evidence is not a model failure. Drop incomplete groups. Never manufacture scores. Complete all generation, tool calls and judging before submitting training. The server cannot serve a nested request during an update.

Submit a JSON file with the returned group IDs and actual numeric scores. This example illustrates the shape only.

```json
{"algo":"grpo","groups":[{"group_id":"<returned id>","rewards":[0.2,0.9,0.4,0.1]}],"mini_bs":1,"save":true}
```

```bash
python3 "$SKILL_DIR/scripts/train.py" train --file block.json
```

Use `gspo` for sequence-level ratios. The server holds the last 16 groups and invalidates them when training begins. Never reuse pre-update groups. Uniform scores carry no group-relative signal. Each request accumulates all microbatches into one optimizer update. Saving is optional and requires a server-side `ARENO_TRAIN_DIR`. Without saving the live update is lost on restart.

## Check the result

Wait for the blocking response. Report the target, algorithm, version, row count, metrics and checkpoint or save error. Compare held-out results using the same evaluation protocol before claiming improvement. Updates are applied in place without automatic rollback. A lost response can still mean the update ran. Never retry a write blindly. On 409 resample and rejudge. On 422 fix the data. On 5xx inspect server state before continuing.

---
name: areno-serve-train
description: Update the running AReno chat model through blocking POST /train. Use for local self-training, scored GRPO or GSPO rollouts, supervised corrections, 在线训练, 阻塞式训练 or 训练自己 in Pi, Codex or Claude Code.
---

# Train the serving policy

Use this for a requested weight update on an existing, trusted AReno server. Resolve `SKILL_DIR` to this file's parent. The caller supplies `ARENO_TRAIN_TOKEN` through the environment. The helper targets `http://127.0.0.1:8000` by default. Set `ARENO_TRAIN_URL` to another loopback server root if needed. Never print the credential or pass it as a CLI argument.

Confirm the target model using `GET /v1/models`. A Pi conversation can be hosted by a different model. Only the target server learns. Check that the task, accepted feedback source and update budget are clear. Default to one update when asked for a single training round. For explanation or payload preparation only, do not submit a block.

## Server setup when requested

Run with this AReno checkout installed, using a training-capable host. Bind to localhost. Supply a secret token shared by server and client. Leave the token unset on ordinary inference servers. For a new shell pair, generate the credential once in their shared parent with `export ARENO_TRAIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"`.

```bash
ARENO_TRAIN_DIR=./checkpoints ARENO_TRAIN_LR=1e-5 \
  areno serve --model-path "$MODEL" --host 127.0.0.1 --port 8000 \
  --world-size 1 --tp-size 1 --attn-backend native --lora-rank 8
```

LoRA limits updated parameters. Omitting LoRA trains all trainable weights and costs more memory. Use ordinary CUDA or MLX chat serving, one data-parallel replica, no speculative decoding or MLX Q4. A running inference-only server requires a restart to enable training. Do not replace a running service without the user's authorization.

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

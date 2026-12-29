---
name: areno-serve-train
description: In areno-rsi, train yourself through POST /train on the model already generating your replies. No checkpoint path is needed. Use for local self-training, agentic tool calls, multi-turn GRPO or GSPO rollouts, supervised corrections, 在线训练, 阻塞式训练 or 训练自己 in Pi, Codex or Claude Code.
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

## Submit an update directly

Use this skill independently with the block you have. You can send JSON on stdin or with `--file block.json`. The helper never checks dataset membership, requires a baseline or calls evaluation. Execute the requested training in this session and inspect the receipt. Omit the Bash timeout and wait for the response.

Follow the requested algorithm or choose one based on available feedback. For verified SFT pairs, you can also build a block from a JSONL file.

```bash
python3 "$SKILL_DIR/scripts/train.py" train --sft --file pairs.jsonl --limit 64
```

Each row supplies a `prompt` or chat `messages` with optional `tools`, plus a verified `response` or `expected` string. For a tool action, use the assistant text in the model’s native tool-call format. Put earlier calls and tool results in the context. The default file is `train.jsonl`. Select a zero-based starting row with `--sft OFFSET` and a row count with `--limit N`. Without a limit, the helper submits all selected rows as one block. Keep each block within the server's capacity.

For quality comparisons, call `areno-serve-eval` separately before and after updates with the same held-out cases and judge. Keep held-out cases and their variants out of training. An evaluation failure does not reverse a training update. Retry evaluation separately. For a requested save, use `areno-serve-save`.

## Choose one block

For verified text corrections, map each selected training row to `prompt` and `response` using its verified `expected` string as the response. Submit up to 64 pairs per SFT block. Pipe a JSON object to the helper. Replace example data with actual authorized training data. The prompt is a user turn, the response is the target. Only the response and its EOS are supervised.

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

## Train on agent trajectories

Use `rollout` with OpenAI `messages`, optional function `tools` and `tool_choice`. The server returns a `group_id` and ordered `choices`. Each choice contains the assistant `message`, sample `index` and current `turn`. Keep one environment per choice. The server stores the original tokens and log probabilities.

```bash
python3 "$SKILL_DIR/scripts/train.py" rollout --file start.json
```

For single-action tasks such as Bash Game, score each `message.tool_calls` directly. Check the function name and arguments against the game rules. Score missing or invalid actions according to the rubric. Submit one reward per choice using the regular GRPO or GSPO block above.

For multiple turns, validate and execute the allowed tools in the task environment. Pass only the new observations to `rollout`. Use the returned group ID, choice index, turn and tool call IDs. Send one result per call in order. A text reply can instead receive a new `user` message.

```json
{"group_id":"<id>","index":0,"turn":1,"messages":[{"role":"tool","tool_call_id":"<id from choice 0>","content":"<observed result>"}]}
```

The server retains previous messages and tools. Use the new choice's `turn` for the next step. After all trajectories finish, submit each final reward once in original index order. Include the final `turn_counts` when any choice continued. For example, if the first choice took two turns and the second took one, the block has this shape.

```json
{"algo":"gspo","groups":[{"group_id":"<id>","turn_counts":[2,1],"rewards":[1,0]}]}
```

Each model call keeps its own prompt. Earlier replies and tool results are masked as context. All turns in a trajectory share its advantage and stay together in a microbatch. A stale step or a changed trajectory length returns HTTP 409.

## Check the result

Wait for the blocking response. Report the target, algorithm, version, row count, metrics and checkpoint or save error. Compare held-out results using the same evaluation protocol before claiming improvement. Updates are applied in place without automatic rollback. A lost response can still mean the update ran. Never retry a write blindly. On 409 resample and rejudge. On 422 fix the data. On 5xx inspect server state before continuing.

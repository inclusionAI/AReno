---
name: areno-serve-save
description: Save live weights through POST /save. In areno-rsi, these are your own current weights. Use for checkpointing a live model, saving a LoRA adapter, 保存当前权重, 保存模型 or 训练后存档.
---

# Save the live model

**In `areno-rsi`, you are saving your own live weights.** The server already holds the model generating your replies and chooses where to save its LoRA adapter. Do not ask for a checkpoint path or look for model files. Report the path returned by `POST /save`.

**Use the existing server's `POST /save` endpoint. Never run `areno serve`, restart the server or launch another instance.**

`areno-rsi` supplies the current server's loopback URL (including its port) in `ARENO_TRAIN_URL` and its credential in `ARENO_TRAIN_TOKEN`. The helper reads both directly. Keep them unchanged. Never print the token or pass it as a command-line argument.

If either variable is missing, the server is unreachable or authentication fails, stop and report the problem. Do not guess a port or generate a new token.

Resolve `SAVE_DIR` to the directory containing this SKILL.md. The launcher sets `SKILL_DIR` to the training skill. The server must already have `ARENO_TRAIN_DIR` configured.

Read the live version from the server. A previous checkpoint is optional. For a status or path lookup, stop here.

```bash
python3 "$SAVE_DIR/scripts/save.py" --status
```

For a requested save, pin the version the user chose or evaluated. If they asked for the current weights, use the version from the status response.

```bash
python3 "$SAVE_DIR/scripts/save.py" --expected-version "$VERSION"
```

Wait for the queued save. Report the returned `version` and server-side `checkpoint` path. LoRA saves a PEFT adapter for use with the same base model. Full training saves a native checkpoint. Saving requires no training block.

On HTTP 409, check status again and report the version change. An older version can only be recovered from an existing checkpoint. On timeout or HTTP 5xx, check status and the server log before retrying. Each successful save writes a new copy.

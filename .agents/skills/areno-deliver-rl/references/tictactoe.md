# Single-turn tic-tac-toe

Train X to select an optimal move against perfect play. This measures move selection. For a request to play complete games, implement a multi-turn environment, alternate sides against a fixed opponent and report win/draw/loss and illegal moves.

Set SKILL_DIR to the areno-deliver-rl folder. Run these Bash snippets in one session. Set PYTHON to the path printed by setup, or use python3 for CPU-only preparation. Copy the task file to the execution host along with the split if preparing locally.

```bash
PYTHON=${PYTHON:-python3}
RUN=$(mktemp -d)
cp "$SKILL_DIR/scripts/tictactoe.py" "$RUN/task.py"
"$PYTHON" "$RUN/task.py" "$RUN/data" --seed 42
"$PYTHON" "$SKILL_DIR/../areno-run-training/scripts/inspect_dataset.py" --dataset-path "$RUN/data/train.jsonl" --algo grpo
"$PYTHON" - "$RUN/task.py" <<'PYTHON_CHECK'
import runpy, sys
from types import SimpleNamespace
reward = runpy.run_path(sys.argv[1])["reward_fn"]
scores = [reward(SimpleNamespace(source_record={"board": "XX.OO...."}, completion=m))
          for m in ("3", "6", "1", "3 or 6")]
assert scores == [1, 0, -1, -1], scores
PYTHON_CHECK
```

The generator enumerates reachable nonterminal X turns, groups rotations and reflections, and excludes positions with no meaningful choice. A legal minimax-optimal digit scores 1, another legal digit 0 and an occupied cell or malformed answer −1. On `XX.OO....`, check that `3`, `6`, `1` and `3 or 6` score 1, 0, −1 and −1. The same file is the reward hook.

For a compatible one-device model, use two four-step trials when budget allows. Substitute the requested model. Run each trial separately and inspect its exit status, sampled responses, peak memory and log before proceeding.

```bash
MODEL=Qwen/Qwen3-0.6B
run_areno_trial() {
  local attempt="$RUN/$1" concurrency="$2" steps="$3"
  shift 3
  mkdir "$attempt" || return 1
  "$PYTHON" -m areno.cli.main train --ckpt "$MODEL" --model-hub modelscope --algo grpo \
    --dataset-path "$RUN/data/train.jsonl" --reward-fn-path "$RUN/task.py" \
    --world-size 1 --tp-size 1 --batch-size 4 --n-samples 4 --mini-bs 2 \
    --max-running-prompts "$concurrency" --seed 42 --disable-thinking \
    --max-context-len 512 --max-new-tokens 16 --max-steps "$steps" \
    --metrics-log-dir "$attempt/metrics" "$@" > "$attempt/train.log" 2>&1
}
run_areno_trial a 4 4
run_areno_trial b 8 4
```

Rank only comparable, successful trials. Set CONCURRENCY to the selected value and STEPS to the remaining final budget. Verify the actual saved path.

```bash
"$PYTHON" "$SKILL_DIR/../areno-tune-capacity/scripts/rank_trials.py" "$RUN/a/metrics" "$RUN/b/metrics" > "$RUN/ranking.json"
run_areno_trial final "${CONCURRENCY:?choose from ranking}" "${STEPS:?set final steps}" \
  --save-path "$RUN/final/checkpoints" --save-interval "$STEPS"
```

For both base and reloaded model, send each eval.jsonl prompt once through the same chat template and deterministic decoding. Save the unmodified response content in JSONL with fields `board` and `completion`. Keep invalid responses. For each predictions file, set ATTEMPT to its directory and run

```bash
"$PYTHON" "$RUN/task.py" "$RUN/data" --predictions "$ATTEMPT/predictions.jsonl"
```

Compare legal and optimal move rates on the same boards. Duplicate, missing or unknown boards invalidate the comparison.

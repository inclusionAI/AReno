# Gymnasium rollout

This directory contains the Issue #669 examples. The rollout factory creates
the run_agent and reward_fn functions expected by the existing training CLI.

Install the environment packages separately because they are optional:

~~~bash
pip install gymnasium
pip install crafter
~~~

Create a small prompt dataset:

~~~bash
cat >cartpole.jsonl <<'EOF2'
{"prompt":"Keep the pole balanced. Choose an action for each observation.","seed":7}
EOF2
~~~

Run a CartPole rollout with the same command hooks used by other agentic
examples:

~~~bash
areno train \
  --ckpt Qwen/Qwen3-0.6B \
  --dataset-path cartpole.jsonl \
  --agent-fn examples/gymnasium/cartpole_task.py \
  --reward-fn-path examples/gymnasium/cartpole_task.py \
  --algo gspo \
  --tp-size 1 \
  --world-size 1 \
  --batch-size 1 \
  --n-samples 1 \
  --max-new-tokens 8 \
  --max-context-len 2048 \
  --max-steps 1
~~~

crafter_task.py sends each RGB observation as an OpenAI image content part.
Use it with a VLM checkpoint and the same training hooks. JSONL prompts are
loaded by the CLI's default dataset loader.
The interface treats an environment return of `(observation, reward, done,
info)` and the Gymnasium five-value return equivalently.

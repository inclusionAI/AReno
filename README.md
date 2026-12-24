👋 Hi, everyone! AReno is a fast, effortless, and self-contained toolkit that scales RL post-training up locally, initiated by the inclusionAI ASystem team
and maintained by the AReno community.

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg"></a>
  <a href="https://github.com/ml-explore/mlx"><img alt="MLX" src="https://img.shields.io/badge/Apple_Silicon-MLX-555555.svg"></a>
  <a href="docs/concepts/npu.rst"><img alt="Ascend NPU" src="https://img.shields.io/badge/Ascend-NPU-d0021b.svg"></a>
  <a href="https://asystem-ai.io/docs/areno/"><img alt="Documentation" src="https://img.shields.io/badge/documentation-AReno-2ea44f.svg"></a>
</p>

<p align="center">
  <img alt="AReno" src="docs/_static/asystem_areno_logo.svg" width="640">
</p>

## AReno: ASystem Reinforcement Learning Nano

AReno is a local LLM post-training toolkit for RL, SFT/DPO-style training, serving, and agentic RL. It was originally developed by engineers from the ASystem Team at Ant Group.

Built on a **self-contained, full-stack design**, AReno is optimized to extract maximum performance from a single node, making it well-suited for **fast, local post-training** with no external training or inference backend in the loop.

AReno's mission is to make LLM RL **accessible** for a broad community of researchers and developers — so you can go from a base checkpoint to a trained, served model on a single node, without standing up a cluster or wiring together a training framework, an inference server, and a kernel library.

> Small but complete, like its name — nano in footprint, full-stack in capability.
> We hope AReno makes scaling up your ideas locally both fast and
> delightful. Enjoy!

## Recursive self-improvement with `areno-rsi`

Run [`areno-rsi`](areno-rsi) from any directory in Bash or Zsh. It serves your checkpoint locally and adds the AReno skill instructions to your first message to [Pi](https://pi.dev/). Pi uses the [areno-serve-train](.agents/skills/areno-serve-train/SKILL.md) skill to update the model serving its own requests and the [areno-serve-save](.agents/skills/areno-serve-save/SKILL.md) skill to save the trained LoRA adapter. The base checkpoint stays unchanged.

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/inclusionAI/AReno/main/areno-rsi) \
  --ckpt Qwen/Qwen3.5-9B \
  --prompt 'Train yourself on high-precision floating-point division, then save your checkpoint.'
```

Pi first uses [areno-rsi-dataset-prepare](.agents/skills/areno-rsi-dataset-prepare/SKILL.md) to prepare training data and a fixed held-out set. [areno-serve-eval](.agents/skills/areno-serve-eval/SKILL.md) scores the live model before training and after each update. If scores fall short, Pi can add training examples for weak categories.

Goal mode is on by default. The bundled [Pi extension](scripts/rsi-goal.mjs) checks the live version, held-out results and saved adapter before accepting a training goal. Use `/goal` to inspect progress, `--no-goal` for a regular session or `--print` to exit after the run. See [RSI in Concepts](https://asystem-ai.io/docs/areno/concepts/rsi.html) ([source](docs/concepts/rsi.rst)).

## Agent skills

Install the [AReno skills](.agents/skills) from any directory with Node.js 22.20+ and Git. Run this command in a terminal and select your coding agents. No local AReno checkout is required.

```bash
npx --yes skills add inclusionAI/AReno -g --skill '*'
```

For a non-interactive install, append the flags for your agent. Start a new session after installation.

| Agent | Append to the command | Example invocation |
| --- | --- | --- |
| [Claude Code](https://code.claude.com/docs/en/quickstart) | `-a claude-code -y` | `/areno-deliver-rl` |
| [Codex](https://github.com/openai/codex) | `-a codex -y` | `$areno-deliver-rl` |
| [Pi](https://pi.dev/) | `-a pi -y` | `/skill:areno-deliver-rl` |

Try a natural-language request in any supported agent.

- **Train a policy** — “Train Qwen/Qwen3-0.6B on tic-tac-toe with AReno. Compare two configurations on this host, train the faster one and return held-out scores, charts and the Dashboard link.”
- **Adapt a model** — “Add my checkpoint family to AReno and verify save and reload.”
- **Profile performance** — “Identify the slowest stage in my AReno training run.”

Before running a workload, [setup](.agents/skills/areno-setup/SKILL.md) checks the target environment. If AReno is missing, it clones the official repository and runs its pip installer. Training still needs a supported backend.

## Highlights

- 🔌 **Plug-and-play**: Run SFT, DPO, GSPO, GRPO, and PPO through a unified CLI or the Python [Trainer](areno/api/trainer.py) API.
- 📦 **Self-contained**: An integrated training and inference stack for a single node, with no separate training framework, inference server, or cluster launcher to deploy. Supports NVIDIA GPUs, Apple Silicon, and Ascend NPUs.
- 🧩 **Extensible**: Register new algorithms and model adapters, plug in custom reward functions, and build on shared backend interfaces.

## Installation

Use Python 3.10 or later. Choose one installation method below.

- **[CUDA](docs/getting-started/installation.rst#install-cuda-areno)** — On Linux or WSL2, install the CUDA toolkit, CUDA-enabled PyTorch 2.6 or later, and `psutil`.
- **[Ascend NPU](docs/concepts/npu.rst#installation)** — Set up CANN and compatible versions of PyTorch and `torch_npu`.
- **Apple Silicon** — Use native arm64 Python for MLX and omit `--no-build-isolation`.

For CUDA and Ascend, install `setuptools>=69` and `wheel` first. The commands below use `--no-build-isolation` so native extensions build against the PyTorch packages in your active environment.

### Python Package

Install the latest release from [PyPI](https://pypi.org/project/areno/).

```bash
pip install areno --no-build-isolation
```

On Apple Silicon, run `pip install areno`.

### From source

Install the latest changes from the `main` branch before the next release.

```bash
pip install git+https://github.com/inclusionAI/AReno.git --no-build-isolation
```

On Apple Silicon, run `pip install git+https://github.com/inclusionAI/AReno.git`.

### Repository

Clone the repository and install AReno in editable mode to run the [Quick Start](#quick-start) examples or work on the code.

```bash
git clone https://github.com/inclusionAI/AReno.git
cd AReno
pip install -e . --no-build-isolation
```

On Apple Silicon, use `pip install -e .` for the last step.

### Docker

Use our official [AReno image](https://ghcr.io/inclusionai/areno) `inclusionai/areno` container. Run:

```bash
# Please make sure the host has an NVIDIA driver and NVIDIA Container Toolkit.
docker run --gpus all --rm -it \
  ghcr.io/inclusionai/areno:v0.11.0 \
  areno check
```

## Quick Start

### Command Line Interface (CLI)

You can use the AReno Command Line Interface (CLI) to quickly get started with post-training methods like Supervised Fine-Tuning (SFT) or Group Sequence Policy Optimization (GSPO):

**SFT:**

```bash
areno train \
  --algo sft \
  --ckpt Qwen/Qwen3-0.6B \
  --dataset-path data/alpaca.jsonl \
  --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
  --tp-size 1 --world-size 1 \
  --save-path outputs/qwen3-sft
```

**GSPO:**

```bash
areno train \
  --algo gspo \
  --ckpt Qwen/Qwen3-0.6B \
  --dataset-path gsm8k:main \
  --dataset-loader-fn examples/math/dataset_loader.py \
  --reward-fn-path examples/math/math_verify_reward.py \
  --tp-size 1 --world-size 1 \
  --save-path outputs/qwen3-gspo
```

**JEV:**

```bash
areno train \
  --algo jev \
  --ckpt Qwen/Qwen3-0.6B \
  --dataset-path data/jev.jsonl \
  --tp-size 1 --world-size 1 \
  --save-path outputs/qwen3-jev
```

### Python SDK

AReno provides core API abstractions for LLM post-training, with AReno SDK, RL loop is a short cycle of `Trainer` calls. Each step below maps a concept to the SDK call that performs it:

![AReno training loop](docs/_static/train_loop.png)

1. **Create the trainer** — construct a `Trainer` on the AReno backend and `init()` it to load the tokenizer and start workers.
2. **Rollout** — inside `rollout_session(...)`, `rollout_batch(...)` generates on-policy completions for each prompt.
3. **Score** — reward each completion and turn rewards into advantages (your reward function, not AReno's).
4. **Train** — pack the rollout into `TrainSequence` objects and call `train(batch, loss_fn)` to run one optimizer step.
5. **Repeat** — new weights produce new rollouts; loop until done, then `close()`.

```python
import asyncio

from datasets import load_dataset

from areno import Trainer
from areno.api import RewardRecord, SamplingParams, TrainSequence, gspo_loss_fn
from areno.api.rewards import compute_group_advantages
from examples.math.math_verify_reward import reward_fn


async def main():
    # 1. Create the trainer
    trainer = Trainer(world_size=1, model_path="Qwen/Qwen3-0.6B")
    trainer.init()
    tokenizer = trainer.get_tokenizer()

    row = load_dataset("gsm8k", "main", split="train[0:1]")[0]
    target = str(row["answer"]).rsplit("####", 1)[-1].strip()
    prompt = f"Solve the problem and put the final answer in \\boxed{{}}.\n\nProblem: {row['question']}\nSolution:"
    prompt_tokens = tokenizer.encode(prompt)
    sampling = SamplingParams(max_new_tokens=512)

    # 2. Rollout on-policy completions
    async with trainer.rollout_session(sampling_params=sampling, proxy=False):
        sequences = trainer.rollout_token_batch([prompt_tokens], n_samples=8, sampling_params=sampling)[0].sequences

    # 3. Score and normalize rewards within the sample group
    rewards = [
        reward_fn(RewardRecord(prompt=prompt, completion=tokenizer.decode(seq.resp_tokens), answer=[target]))
        for seq in sequences
    ]
    advantages = compute_group_advantages(rewards)

    # 4. Train one step
    batch = [
        TrainSequence(
            tokens=prompt_tokens + seq.resp_tokens,
            logprobs=[0.0] * len(prompt_tokens) + seq.resp_logprobs,
            prompt_len=len(prompt_tokens),
            scalar_advantage=advantage,
            reward=reward,
            eos_token_id=tokenizer.eos_token_id,
        )
        for seq, reward, advantage in zip(sequences, rewards, advantages, strict=True)
    ]
    trainer.train(batch, gspo_loss_fn)

    # 5. Repeat for more prompts, then close
    trainer.close()


asyncio.run(main())
```

See the documentation for the full `Trainer` API.

## Development

Read the [contribution guide](CONTRIBUTING.md) and complete the [editable install](#repository). From the repository root, set up the pre-commit hooks.

```bash
pip install pre-commit
pre-commit install --install-hooks
```

New algorithms, model adapters, kernels, reward functions, and hardware backends all have first-class extension points, so most contributions land without forking the core.

## Citation and Acknowledgement

If you find the project helpful, please cite:

```bibtex
@misc{areno2026,
  title        = {AReno: A Self-Contained, Full-Stack Toolkit for Single-Node LLM RL Post-Training},
  author       = {Zibo He and Le Su and Zongyu Li and Xiaowei Zhu and Cheng Wang and Zhenxuan Pan},
  year         = {2026},
  url          = {https://github.com/inclusionAI/AReno},
  license      = {Apache-2.0}
}
```

AReno's API design is inspired by [Tinker](https://github.com/ThinkingMachine/Tinker) from ThinkingMachines. We would like to express our gratitude for their pioneering work.

## License

This repository's source code is available under the [Apache 2.0 License](LICENSE).

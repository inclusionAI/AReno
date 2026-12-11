"""Run the official Bash Game workload with experimental async GRPO."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, help="Ling-3.0-tiny checkpoint path or ModelScope model ID")
    parser.add_argument("--dataset-path", required=True, help="Generated Bash Game train.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints and metrics")
    parser.add_argument("--max-steps", type=int, default=120, help="Optimizer steps; use 2 for a smoke run")
    args = parser.parse_args()

    from areno.cli.train import run
    from areno.experimental.async_policy import AsyncPolicyTrainerConfig

    repo_root = Path(__file__).resolve().parents[3]
    task_root = repo_root / "examples" / "agentic" / "bash_game"
    output_dir = Path(args.output_dir).expanduser().resolve()

    config = AsyncPolicyTrainerConfig(
        algo="async-grpo",
        ckpt=args.ckpt,
        dataset_path=args.dataset_path,
        model_hub="modelscope",
        dataset_loader_fn=os.fspath(task_root / "dataset_loader.py"),
        reward_fn_path=os.fspath(task_root / "reward.py"),
        agent_fn=os.fspath(task_root / "run_agent.py"),
        save_path=os.fspath(output_dir / "checkpoints"),
        metrics_log_dir=os.fspath(output_dir / "metrics"),
        max_steps=args.max_steps,
        save_interval=20,
        world_size=1,
        tp_size=1,
        train_devices=[0],
        rollout_tp_size=1,
        rollout_devices=[1],
        batch_size=8,
        n_samples=8,
        mini_bs=1,
        max_running_prompts=8,
        temperature=1.0,
        max_new_tokens=48,
        max_prompt_tokens=2048,
        optimizer_lr=1e-5,
        optimizer_min_lr=1e-6,
        lr_decay_style="cosine",
        adam_4bit=True,
        chat_template_enable_thinking=False,
        seed=42,
        queue_capacity=1,
        max_staleness=1,
        stale_policy="drop",
    )
    run(config)


if __name__ == "__main__":
    main()

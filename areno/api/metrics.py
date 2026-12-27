"""TensorBoard metric recording for the trainer loop.

`Trainer.train` calls `MetricsRecorder.record_train_step` after each backend
step. The recorder summarises the per-sequence rollout signals
(rewards/advantages/lengths/logprobs) and writes both rollout-side and
backend-reported training scalars to TensorBoard. Keeping the recording in a
single small module makes it trivial to turn off (just pass
`metrics_log_dir=None`) and easy to swap for another backend.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from areno.api.agent_events import AgentEvents


class MetricsRecorder:
    """Small TensorBoard facade used by `Trainer.train`."""

    def __init__(self, log_dir: str):
        """Create a writer under `log_dir`."""

        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = create_tensorboard_writer(log_dir)
        self._state_file = self._log_dir / f"dashboard_state.{os.getpid()}.json"
        self._sample_file = self._log_dir / f"rollout_samples.{os.getpid()}.jsonl"
        self._closed = False
        self.agent_events = AgentEvents(log_dir)

    def record_train_step(self, *, step: int, train_result, train_batch, timings: dict[str, float] | None = None):
        """Record rollout, training, and timing metrics for one step."""

        # `collect_train_batch_stats` extracts only the response-side numbers
        # (prompt tokens are masked out) so reported means match what the loss
        # actually trained on.
        stats = collect_train_batch_stats(train_batch)
        record_training_stats(self._writer, stats, step, train_result, train_batch, timings=timings)

    def record_rollout_sample(self, sample: dict) -> None:
        """Record a representative decoded rollout sample beside TensorBoard events."""

        sample = dict(sample)
        sample.setdefault("pid", os.getpid())
        with self._sample_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def record_validation_stats(self, stats: dict[str, float], *, step: int) -> None:
        """Persist token-weighted validation loss in TensorBoard and JSONL."""

        for name, value in stats.items():
            self._writer.add_scalar(f"validation/{name}", value, step)
        with (self._log_dir / "validation_metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **stats}) + "\n")

    def record_dashboard_state(
        self,
        *,
        stage: str,
        step: int | None = None,
        epoch: int | None = None,
        role: str | None = None,
        status: str = "running",
        extra: dict | None = None,
    ) -> None:
        """Persist low-latency dashboard state without relying on TensorBoard parsing."""

        payload = {
            "pid": os.getpid(),
            "stage": stage,
            "status": status,
            "updated_at": time.time(),
        }
        if step is not None:
            payload["step"] = int(step)
        if epoch is not None:
            payload["epoch"] = int(epoch)
        if role is not None:
            payload["role"] = role
        if extra:
            payload.update(extra)
        self.agent_events.record("stage", step=step or 0, stage=stage, status=status, **(extra or {}))
        tmp_file = self._state_file.with_suffix(self._state_file.suffix + ".tmp")
        tmp_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_file.replace(self._state_file)

    def close(self) -> None:
        """Flush and close the underlying TensorBoard writer."""

        if self._closed:
            return
        self._closed = True
        self.agent_events.close()
        self._writer.close()

    def __enter__(self) -> MetricsRecorder:
        """Return the recorder for context-manager usage."""

        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        """Close the writer on context-manager exit."""

        self.close()

    def __del__(self):
        """Best-effort writer cleanup when callers forget `close()`."""

        try:
            self.close()
        except Exception:
            pass


def create_tensorboard_writer(log_dir: str):
    """Create a TensorBoard writer from torch or tensorboardX.

    `torch.utils.tensorboard` is preferred when torch is installed; otherwise
    the older `tensorboardX` package is used. An explicit error is raised when
    neither is available so misconfigured environments fail loudly.
    """

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        try:
            from tensorboardX import SummaryWriter
        except ImportError as exc:
            raise ImportError("install TensorBoard: pip install tensorboard or pip install tensorboardX") from exc
        # Unlike PyTorch, tensorboardX omits the PID. The dashboard uses
        # the .<pid>. marker to isolate runs sharing a metrics directory.
        return SummaryWriter(log_dir=log_dir, filename_suffix=f".{os.getpid()}.0")
    return SummaryWriter(log_dir=log_dir)


def collect_train_batch_stats(train_batch) -> dict:
    """Summarize rewards, advantages, lengths, and rollout logprobs.

    Walks every `TrainSequence` and isolates response-only slices using the
    prompt layout. Rows carry either a per-token `prompt_mask` list or the
    structured `prompt_len`/`scalar_advantage` convention (the policy-only
    trainer uses the latter); prompt positions carry zeroed advantage/logprob
    entries by construction (see trainer code), so dropping them gives an
    honest mean over the tokens that actually participated in the loss.
    """

    stats = init_rollout_stats()
    for seq in train_batch:
        if seq.prompt_mask:
            # `prompt_mask[i] == True` marks a prompt token; rollout signals
            # only exist on response positions so we filter the prefix out.
            prompt_mask = list(seq.prompt_mask)
            response_logprobs = [lp for lp, is_prompt in zip(seq.logprobs, prompt_mask) if not is_prompt]
            response_advantages = [adv for adv, is_prompt in zip(seq.advantages, prompt_mask) if not is_prompt]
            prefix_len = sum(1 for is_prompt in prompt_mask if is_prompt)
        else:
            prefix_len = int(seq.prompt_len or 0)
            response_logprobs = list(seq.logprobs[prefix_len:])
            if seq.scalar_advantage is not None:
                response_advantages = [float(seq.scalar_advantage)] * len(response_logprobs)
            else:
                response_advantages = list(seq.advantages[prefix_len:])
        response_len = len(response_logprobs)
        stats["rewards"].append(seq.reward)
        stats["advantages"].extend(response_advantages)
        record_rollout_sequence_stats(
            stats,
            prefix_len=prefix_len,
            response_logprobs=response_logprobs,
            response_len=response_len,
        )
    return stats


def init_rollout_stats(skipped_long: int = 0, total_skipped_long: int = 0) -> dict:
    """Create the mutable stats accumulator used by metric helpers."""

    return {
        "rewards": [],
        "logprobs": [],
        "advantages": [],
        "seq_len": [],
        "prompt_len": [],
        "response_len": [],
        "skipped_long": skipped_long,
        "total_skipped_long": total_skipped_long,
    }


def record_rollout_sequence_stats(stats, *, prefix_len: int, response_logprobs, response_len: int):
    """Append per-sequence rollout statistics into an accumulator."""

    stats["logprobs"].extend(response_logprobs)
    stats["seq_len"].append(prefix_len + response_len)
    stats["prompt_len"].append(prefix_len)
    stats["response_len"].append(response_len)


def record_training_stats(writer, stats, step, train_res, train_batch, timings: dict[str, float] | None = None):
    """Write scalar metrics for one training step to TensorBoard.

    Output channels:
        rollout/* - sample-side statistics computed from the train batch.
        train/*   - whatever scalars the backend returned in `train_res`.
        time/*    - per-stage wall times (rollout, reward, advantage, train).
    """

    rewards = np.asarray(stats.get("rewards", []), dtype=np.float32)
    advantages = np.asarray(stats.get("advantages", []), dtype=np.float32)
    logprobs = np.asarray(stats.get("logprobs", []), dtype=np.float32)

    if rewards.size:
        writer.add_scalar("rollout/rewards_mean", rewards.mean(), step)
        writer.add_scalar("rollout/rewards_std", rewards.std(), step)
        writer.add_scalar("rollout/rewards_max", rewards.max(), step)
        writer.add_scalar("rollout/rewards_min", rewards.min(), step)
        # Binary verifier rewards conventionally use {0,1}; recording the
        # fraction of strictly-positive rewards approximates pass-rate.
        writer.add_scalar("rollout/accuracy", (rewards > 0).mean(), step)
    if advantages.size:
        writer.add_scalar("rollout/advantages_mean", advantages.mean(), step)
        writer.add_scalar("rollout/advantages_std", advantages.std(), step)
    if logprobs.size:
        writer.add_scalar("rollout/logprobs_mean", logprobs.mean(), step)
    for key in ("seq_len", "prompt_len", "response_len"):
        values = stats.get(key, [])
        if values:
            writer.add_scalar(f"rollout/{key}_mean", np.mean(values), step)
    writer.add_scalar("rollout/num_sequences", len(train_batch), step)
    for key in ("skipped_long", "total_skipped_long"):
        if key in stats:
            writer.add_scalar(f"rollout/{key}", stats[key], step)

    # Backend-supplied training metrics (loss, policy_loss, ratio_mean, ...).
    for key, value in train_res.items():
        writer.add_scalar(f"train/{key}", value, step)
    metric_timings = timings or stats
    for key in ("rollout", "reward", "advantage", "train"):
        if key in metric_timings:
            writer.add_scalar(f"time/{key}", metric_timings[key], step)
    writer.flush()

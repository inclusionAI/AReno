"""Experimental rollout/train pipeline with one bounded batch queue."""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np

from areno.api.tokenizer import configure_chat_template_enable_thinking
from areno.api.trainers.export import export_gguf_if_configured
from areno.api.trainers.policy_only import PolicyOnlyTrainer, _rollout_logprob_mean
from areno.experimental.async_policy.queue import AsyncTrainBatch, AsyncTrainBatchQueue, QueueClosed
from areno.experimental.async_policy.staleness import StalenessGuard


class AsyncPolicyTrainer(PolicyOnlyTrainer):
    """Overlap rollout materialization with optimizer steps on disjoint CUDA engines."""

    def fit(self) -> None:
        error: BaseException | None = None
        try:
            self.areno.init()
            self._fit_initialized()
            export_gguf_if_configured(self)
        except BaseException as exc:
            error = exc
        try:
            self.areno.close()
        except BaseException as close_error:
            if error is None:
                raise
            error.add_note(f"backend close also failed: {close_error!r}")
        if error is not None:
            raise error

    def _fit_initialized(self) -> None:
        import areno.api

        tokenizer = self.areno.get_tokenizer()
        processor = self.areno.get_processor()
        configure_chat_template_enable_thinking(tokenizer, getattr(self.config, "chat_template_enable_thinking", None))
        configure_chat_template_enable_thinking(processor, getattr(self.config, "chat_template_enable_thinking", None))
        sampling_params = areno.api.SamplingParams(
            greedy=self.config.greedy,
            temperature=self.config.temperature,
            max_new_tokens=self.config.max_new_tokens,
            max_context_len=self.config.max_context_len,
            max_prompt_len=self.config.max_prompt_tokens,
            top_k=self.config.top_k,
            top_p=self.config.top_p,
            seed=self.config.seed,
        )
        self.areno.enable_async_overlap(policy_sync_timeout_s=self.config.policy_sync_timeout_s)
        max_steps = self.config.max_steps
        queue = AsyncTrainBatchQueue(
            self.config.queue_capacity,
            self.config.queue_timeout_s,
            max_batches=None if max_steps is None else max(1, max_steps),
        )
        guard = StalenessGuard(self.config.max_staleness, self.config.stale_policy)
        self._run_pipeline(tokenizer, sampling_params, queue, guard)

    def _run_pipeline(self, tokenizer, sampling_params, queue, guard) -> None:
        stop = threading.Event()
        pipeline_started_at_s = time.time()

        def producer_main() -> None:
            try:
                self._produce(tokenizer, sampling_params, queue, stop)
            except QueueClosed as error:
                if not stop.is_set():
                    queue.fail(error)
            except BaseException as error:
                queue.fail(error)
            finally:
                queue.close()

        producer = threading.Thread(target=producer_main, name="areno-async-rollout", daemon=False)
        producer.start()
        error: BaseException | None = None
        try:
            self._consume(queue, guard, stop, pipeline_started_at_s)
        except BaseException as exc:
            error = exc
            queue.fail(exc)
        finally:
            stop.set()
            queue.close(discard=True)
            producer.join(self.config.shutdown_timeout_s)

        if producer.is_alive():
            timeout_error = TimeoutError(
                f"rollout producer did not stop within {self.config.shutdown_timeout_s:.1f} seconds"
            )
            queue.fail(timeout_error)
            try:
                self.areno.close()
            except BaseException as close_error:
                timeout_error.add_note(f"backend close also failed: {close_error!r}")
            producer.join(self.config.shutdown_timeout_s)
            if error is None:
                error = timeout_error
            else:
                error.add_note(str(timeout_error))
        if error is not None:
            raise error

    def _produce(self, tokenizer, sampling_params, queue: AsyncTrainBatchQueue, stop: threading.Event) -> None:
        batch_id = 0
        for epoch in range(self.config.epochs):
            for prompt_batch in self.areno.load_prompt_batches(
                self.dataset,
                batch_size=self.config.batch_size,
                max_prompt_tokens=self.config.max_prompt_tokens,
            ):
                while not stop.is_set():
                    try:
                        queue.wait_for_rollout_slot()
                        break
                    except TimeoutError:
                        continue
                if stop.is_set():
                    return
                current_batch_id = batch_id
                batch_id += 1
                rollout_started_at_s = time.time()
                self._dashboard_epoch = epoch
                self._dashboard_step = current_batch_id
                if self._agentic_enabled():
                    agent_batch = asyncio.run(self._run_agentic_rollout(sampling_params, prompt_batch))
                    train_batch, rewards, rollout_logprobs = self._materialize_agentic_train_batch(
                        tokenizer, prompt_batch, agent_batch
                    )
                    rollout_policy_version = self.areno.rollout_policy_version()
                else:
                    rollout_results = asyncio.run(self._run_prompt_rollout(sampling_params, prompt_batch))
                    self._record_sample_completions(
                        tokenizer,
                        epoch,
                        current_batch_id,
                        prompt_batch,
                        rollout_results,
                    )
                    train_batch, rewards, rollout_logprobs = self._materialize_train_batch(
                        tokenizer, prompt_batch, rollout_results
                    )
                    versions = {result.policy_version for result in rollout_results}
                    if len(versions) != 1:
                        raise RuntimeError(f"one rollout batch reported different policy versions: {versions}")
                    rollout_policy_version = versions.pop()
                if rollout_policy_version is None:
                    raise RuntimeError("async rollout did not report a policy version")
                rollout_finished_at_s = time.time()
                rollout_tokens = sum(
                    sum(sequence.loss_mask)
                    if sequence.loss_mask
                    else max(len(sequence.tokens) - int(sequence.prompt_len or 0), 0)
                    for sequence in train_batch
                )
                reward_mean = float(np.mean(rewards)) if rewards else None
                self.areno.record_agent_event(
                    "async_stage",
                    step=current_batch_id,
                    stage="rollout_materialize",
                    epoch=epoch,
                    batch=current_batch_id,
                    started_at_s=rollout_started_at_s,
                    finished_at_s=rollout_finished_at_s,
                    duration_s=rollout_finished_at_s - rollout_started_at_s,
                    samples=len(train_batch),
                    tokens=rollout_tokens,
                    reward_mean=reward_mean,
                    policy_version=rollout_policy_version,
                )
                self.logger.info(
                    "async_timeline stage=rollout_materialize epoch=%d batch=%d started_at_s=%.6f "
                    "finished_at_s=%.6f duration_s=%.6f samples=%d tokens=%d reward_mean=%s policy_version=%d",
                    epoch,
                    current_batch_id,
                    rollout_started_at_s,
                    rollout_finished_at_s,
                    rollout_finished_at_s - rollout_started_at_s,
                    len(train_batch),
                    rollout_tokens,
                    reward_mean,
                    rollout_policy_version,
                )
                if rewards:
                    self.logger.info(
                        "epoch=%d batch=%d metric=rollout_reward_mean value=%.6f",
                        epoch,
                        current_batch_id,
                        reward_mean,
                    )
                rollout_logprob_mean = _rollout_logprob_mean(rollout_logprobs)
                if rollout_logprob_mean is not None:
                    self.logger.info(
                        "epoch=%d batch=%d metric=rollout_logprob_mean value=%.6f",
                        epoch,
                        current_batch_id,
                        rollout_logprob_mean,
                    )
                if not train_batch:
                    continue
                batch = AsyncTrainBatch(
                    batch_id=current_batch_id,
                    epoch=epoch,
                    train_sequences=train_batch,
                    rollout_policy_version=rollout_policy_version,
                )
                queue.put(batch)

    def _consume(
        self,
        queue: AsyncTrainBatchQueue,
        guard: StalenessGuard,
        stop: threading.Event,
        pipeline_started_at_s: float,
    ) -> None:
        step = 0
        trained_samples = 0
        trained_tokens = 0
        stop_reason = "data_exhausted"
        while True:
            try:
                batch = queue.get()
            except TimeoutError:
                continue
            except QueueClosed:
                break
            train_policy_version = self.areno.train_policy_version()
            if train_policy_version is None:
                raise RuntimeError("async trainer did not report a train policy version")
            if not guard.admit(batch, train_policy_version=train_policy_version):
                queue.refund_rollout_slot()
                self.logger.warning(
                    "dropping stale batch batch=%d rollout_version=%d train_version=%d",
                    batch.batch_id,
                    batch.rollout_policy_version,
                    train_policy_version,
                )
                continue
            train_started_at_s = time.time()
            result = self.areno.train(
                batch.train_sequences,
                self.loss_fn,
                mini_bs=self.config.mini_bs,
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            )
            train_finished_at_s = time.time()
            batch_samples = len(batch.train_sequences)
            batch_tokens = sum(
                sum(sequence.loss_mask)
                if sequence.loss_mask
                else max(len(sequence.tokens) - int(sequence.prompt_len or 0), 0)
                for sequence in batch.train_sequences
            )
            trained_samples += batch_samples
            trained_tokens += batch_tokens
            duration_s = train_finished_at_s - train_started_at_s
            queue_stats = queue.stats()
            staleness_stats = guard.stats()
            train_policy_version = self.areno.train_policy_version()
            reward_mean = float(np.mean([sequence.reward for sequence in batch.train_sequences]))
            self.areno.record_agent_event(
                "async_stage",
                step=step,
                stage="train",
                epoch=batch.epoch,
                batch=batch.batch_id,
                started_at_s=train_started_at_s,
                finished_at_s=train_finished_at_s,
                duration_s=duration_s,
                samples=batch_samples,
                tokens=batch_tokens,
                samples_per_s=batch_samples / max(duration_s, 1e-12),
                tokens_per_s=batch_tokens / max(duration_s, 1e-12),
                reward_mean=reward_mean,
                rollout_policy_version=batch.rollout_policy_version,
                train_policy_version=train_policy_version,
                queue=queue_stats,
                staleness=staleness_stats,
                train_stats=result,
            )
            self.logger.info(
                "async_timeline stage=train epoch=%d step=%d batch=%d started_at_s=%.6f finished_at_s=%.6f "
                "duration_s=%.6f samples=%d tokens=%d samples_per_s=%.6f tokens_per_s=%.6f "
                "reward_mean=%.6f rollout_version=%d train_version=%s queue_depth=%s queue_put_wait_s=%.6f "
                "queue_get_wait_s=%.6f stale_batches=%d dropped_batches=%d discarded=%s train_stats=%s",
                batch.epoch,
                step,
                batch.batch_id,
                train_started_at_s,
                train_finished_at_s,
                duration_s,
                batch_samples,
                batch_tokens,
                batch_samples / max(duration_s, 1e-12),
                batch_tokens / max(duration_s, 1e-12),
                reward_mean,
                batch.rollout_policy_version,
                train_policy_version,
                queue_stats["depth"],
                queue_stats["put_wait_s"],
                queue_stats["get_wait_s"],
                staleness_stats["stale_batches"],
                staleness_stats["dropped_batches"],
                queue_stats["discarded"],
                result,
            )
            self.logger.info(
                "epoch=%d step=%d batch=%d metric=train_reward_mean value=%.6f",
                batch.epoch,
                step,
                batch.batch_id,
                reward_mean,
            )
            self._maybe_save(batch.epoch, step)
            step += 1
            if self.config.max_steps is not None and step >= self.config.max_steps:
                stop_reason = "max_steps"
                stop.set()
                queue.close(discard=True)
                break

        pipeline_finished_at_s = time.time()
        duration_s = pipeline_finished_at_s - pipeline_started_at_s
        queue_stats = queue.stats()
        staleness_stats = guard.stats()
        summary = {
            "reason": stop_reason,
            "started_at_s": pipeline_started_at_s,
            "finished_at_s": pipeline_finished_at_s,
            "wall_time_s": duration_s,
            "trained_batches": step,
            "trained_samples": trained_samples,
            "trained_tokens": trained_tokens,
            "samples_per_s": trained_samples / max(duration_s, 1e-12),
            "tokens_per_s": trained_tokens / max(duration_s, 1e-12),
            "queue": queue_stats,
            "staleness": staleness_stats,
        }
        self.areno.record_agent_event("async_summary", step=step, **summary)
        self.logger.info("async_summary %s", summary)


__all__ = ["AsyncPolicyTrainer"]

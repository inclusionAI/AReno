"""Actor training manager for `ArenoWorker`."""

from __future__ import annotations

import logging
import math
import warnings
from contextlib import nullcontext

import torch
import torch.distributed as dist

from areno.engine.data import to_device
from areno.engine.modeling import param_grad, unwrap_model
from areno.engine.parallel.context import get_tp_context
from areno.engine.protocol import TrainPayload
from areno.engine.runtime.activation_compression import calibrate_plan, measure_plan_error
from areno.engine.runtime.device import accelerator_module
from areno.engine.runtime.logprobs import (
    packed_mtp_token_logprobs,
    packed_next_token_logprobs,
    packed_next_token_logprobs_from_hidden,
)
from areno.engine.runtime.mst import mst_training_progress, training_chunk_size
from areno.engine.runtime.observability import capture_training_events, event_reporter, report_training_event
from areno.engine.runtime.routing_replay import routing_replay_context
from areno.engine.runtime.train_step import (
    _clip_grad_norm,
    _grad_norms,
    _grad_norms_from_shards,
    _merge_metrics,
    _pack_train_data,
    _train_meta,
)

logger = logging.getLogger(__name__)


class _CompressionTrial:
    """Marker for one saved-activation compression calibration forward/backward."""

    __slots__ = ("override",)

    def __init__(self, override=None):
        self.override = override


class TrainingManager:
    """Own actor forward/backward, gradient sync, and optimizer stepping."""

    def __init__(self, worker):
        self.worker = worker
        self._recompute_plan_written = False
        self._rlcd_reference = None

    def train(self, payload: TrainPayload) -> list[dict | None]:
        """Run all microbatches for one actor optimizer step."""

        worker = self.worker
        packs = payload.data_packs_by_dp
        if not isinstance(packs, list):
            raise TypeError("TRAIN payload must contain a list data_packs_by_dp")
        accumulation_steps = payload.gradient_accumulation_steps
        accumulation_steps = len(packs) if accumulation_steps is None else max(int(accumulation_steps), 1)
        offload_mode = getattr(worker.config.runtime, "optimizer_state_offload", "none")
        if isinstance(offload_mode, bool):
            offload_mode = "cpu" if offload_mode else "none"
        if offload_mode == "none" and not worker.config.runtime.keep_rollout_state:
            # Preserve --drop-rollout-state's historical CPU optimizer offload.
            offload_mode = "cpu"
        offload_directory = getattr(worker.config.runtime, "optimizer_state_offload_dir", None)
        offload_batch_size = getattr(worker.config.runtime, "optimizer_state_offload_batch_size", 1)
        if not worker._train_state_ready:
            # onload_state() clears residency policy, so prepare the actor
            # before configuring first-step disk streaming.
            worker._prepare_for_train()
        if offload_mode == "none" and worker.device.type == "cuda":
            # Restore moments only after rollout memory has been released.
            worker.optimizer.onload_state(worker.device)
        if offload_mode != "none":
            # Disk streaming must be active before the first optimizer step;
            # otherwise step zero materializes every bucket on the GPU first.
            worker.optimizer.configure_state_offload(
                mode=offload_mode,
                directory=offload_directory,
                batch_size=offload_batch_size,
            )
            if offload_mode == "disk":
                prefetch_state = getattr(worker.optimizer, "prefetch_state", None)
                if callable(prefetch_state):
                    # Prime a two-bucket window while forward/backward runs;
                    # step() keeps that bounded lookahead moving.
                    prefetch_state()
        worker.optimizer.zero_grad(set_to_none=True)
        self._prepare_activation_compression(packs)
        results = []
        try:
            for index, data_pack_shards in enumerate(packs):
                metadata = data_pack_shards[get_tp_context().dp_rank]
                directory = metadata.get("_dashboard_events_dir")
                self._event_reporter = None
                if directory:
                    from areno.api.agent_events import AgentEvents

                    if not hasattr(self, "_event_writer"):
                        self._event_writer = AgentEvents(
                            directory, owner_pid=metadata["_dashboard_owner_pid"], device=worker.device
                        )
                        if __import__("os").environ.get("ARENO_AGENT_EVENT_STDOUT") == "1":
                            import json

                            self._event_writer.callback = lambda e: print(
                                "ARENOFLOW_EVENT "
                                + json.dumps(
                                    dict(
                                        type="agent_event",
                                        event=e,
                                        index=int(__import__("os").environ.get("ARENO_AGENT_EVENT_STAGE", "0")),
                                    )
                                ),
                                flush=True,
                            )
                    self._event_reporter = event_reporter(self._event_writer, metadata["_dashboard_step"])
                group_start = (index // accumulation_steps) * accumulation_steps
                group_size = min(accumulation_steps, len(packs) - group_start)
                allow_step = (index + 1) % accumulation_steps == 0 or index == len(packs) - 1
                results.append(
                    self._train_step(
                        data_pack_shards,
                        allow_step=allow_step,
                        grad_scale=group_size,
                    )
                )
            return results
        except BaseException:
            worker.optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            # CPU or disk owns the optimizer between CUDA phases. The configured
            # policy above still controls whether buckets stream during the step.
            idle_mode = "cpu" if offload_mode == "none" and worker.device.type == "cuda" else offload_mode
            if idle_mode != "none":
                worker.optimizer.offload_state(
                    mode=idle_mode,
                    directory=offload_directory,
                    batch_size=offload_batch_size,
                )
                if worker.device.type == "cuda":
                    worker._park_cuda_phase_buffers()
                else:
                    accelerator = accelerator_module(worker.device)
                    if accelerator is not None:
                        accelerator.empty_cache()

    @capture_training_events
    @mst_training_progress()
    def _train_step(
        self,
        data_pack_shards: list[dict],
        *,
        allow_step: bool,
        grad_scale: int,
        compression_trial: _CompressionTrial | None = None,
    ) -> dict | None:
        """Run a single actor forward + backward microbatch."""

        worker = self.worker
        ctx = get_tp_context()
        if not worker._train_state_ready:
            worker._prepare_for_train()
        train_model = _actor_train_model(worker)
        train_model.train()
        data_pack = dict(data_pack_shards[ctx.dp_rank])
        compressor = getattr(worker, "activation_compressor", None)
        capture_state = None
        if "_jev_groups" in data_pack:
            if compressor is not None:
                raise RuntimeError("activation compression does not support the JEV decision training path")
            from types import SimpleNamespace

            from areno.api.backend.cuda.decision import backward_questions

            auto_tune_probe = False
            accelerator = accelerator_module(worker.device)
            model_kwargs = {"train_meta": SimpleNamespace(sequence_parallel=worker.config.effective_sequence_parallel)}
            loss, metrics = backward_questions(worker, data_pack, grad_scale=grad_scale, model=train_model)
        else:
            data_pack = _pack_train_data(data_pack)
            pack_loss_fn = data_pack.get("_loss_fn")
            auto_tune_probe = callable(pack_loss_fn) and getattr(pack_loss_fn, "__name__", "") == "_dummy_policy_loss"
            accelerator = accelerator_module(worker.device)
            if (auto_tune_probe or "_label_questions" in data_pack) and accelerator is not None:
                accelerator.synchronize(worker.device)
                accelerator.reset_peak_memory_stats(worker.device)
            data_pack = to_device(data_pack, worker.device)
            data_pack["_activation_checkpointing_enabled"] = worker.config.runtime.activation_checkpointing
            data_pack["_recompute_policy"] = getattr(worker.config, "recompute_policy", None)
            data_pack["_mst_chunk_size"] = training_chunk_size(worker.device.type, ctx.world_size)
            tokens = data_pack["input_ids"].long()
            position_ids = data_pack.get("position_ids")
            mtp_loss_scale = self._resolved_mtp_loss_scale()
            train_meta = _train_meta(
                data_pack,
                tokens,
                sequence_parallel=worker.config.effective_sequence_parallel,
                mtp_enabled=mtp_loss_scale > 0.0,
            )
            model_kwargs = {
                "input_ids": tokens,
                "position_ids": position_ids,
                "train_meta": train_meta,
            }
            if data_pack.get("features") is not None:
                model_kwargs["features"] = data_pack["features"]
            existing_chunked_head = (
                worker.config.model.model_type == "gemma4" and ctx.world_size == 1 and "train_cu_seqlens" in data_pack
            )
            output_recompute = getattr(worker.config.runtime, "sft_output_recompute", None)
            defer_lm_head = (
                existing_chunked_head
                or bool(getattr(train_meta, "mst_chunk_size", 0))
                or output_recompute is not None
                or "_label_questions" in data_pack
            )
            output_chunk_size = 256 if existing_chunked_head else (getattr(train_meta, "mst_chunk_size", 0) or 256)
            if not self._recompute_plan_written:
                from areno.engine.runtime.training_plan import record_training_recompute_plan

                record_training_recompute_plan(
                    worker,
                    train_model,
                    train_meta,
                    data_pack,
                    defer_lm_head=defer_lm_head,
                    output_chunk_size=output_chunk_size,
                    output_recompute=output_recompute is not False,
                )
                self._recompute_plan_written = True
            if defer_lm_head:
                model_kwargs["defer_lm_head"] = True
            reinforce = data_pack.get("_label_questions", [{}])[0].get("rlcd_stage") == 2
            if reinforce:
                # Snapshot once, before the first stage-2 update. Frozen QLoRA
                # base tensors are shared. functional_call restores the actor.
                if self._rlcd_reference is None:
                    self._rlcd_reference = {
                        name: param.detach().clone()
                        for name, param in train_model.named_parameters()
                        if param.requires_grad
                    }
                with torch.no_grad(), routing_replay_context(train_meta):
                    data_pack["_rlcd_reference"] = torch.func.functional_call(
                        _RationaleScorer(train_model),
                        {f"model.{name}": value for name, value in self._rlcd_reference.items()},
                        (model_kwargs, data_pack),
                    )
            report_training_event(
                "forward_start", tokens=tokens.numel(), sequences=data_pack["train_cu_seqlens"].numel() - 1
            )
            # While active, the compressor encodes (or keeps) every tensor the
            # actor forward saves for backward; backward unpacks transparently.
            capture_ctx = nullcontext()
            if compressor is not None:
                capture_ctx = compressor.capture(
                    model=train_model,
                    override=None if compression_trial is None else compression_trial.override,
                )
            with routing_replay_context(train_meta), capture_ctx as captured_state:
                capture_state = captured_state
                out = train_model(**model_kwargs)
            if "_label_questions" in data_pack:
                from areno.api.jev.labels.cuda import answer_logits
                from areno.engine.runtime.heads import gather_packed_hidden

                hidden = gather_packed_hidden(out.hidden_states, train_meta)
                hidden = hidden.reshape(-1, hidden.shape[-1])
                if reinforce:
                    data_pack["_rlcd_actions"] = _rationale_logprobs(out, train_model, data_pack)
                count = len(data_pack["_label_questions"])
                positions = data_pack["train_cu_seqlens"][1 : count + 1].long() - 1
                logprobs = answer_logits(
                    hidden,
                    positions,
                    train_model.lm_head,
                    logit_softcap=getattr(train_model, "final_logit_softcapping", None),
                )
            elif defer_lm_head:
                logprobs = packed_next_token_logprobs_from_hidden(
                    out.hidden_states,
                    tokens,
                    data_pack["train_cu_seqlens"],
                    train_model.lm_head,
                    logit_softcap=getattr(train_model, "final_logit_softcapping", None),
                    # Retain the pre-existing head bound independently of the
                    # tokenwise block schedule; widening it would regress memory.
                    chunk_size=output_chunk_size,
                    recompute=output_recompute is not False,
                    response_mask=data_pack["packed_response_mask"] if data_pack.get("_score_only_response") else None,
                )
            else:
                logprobs = packed_next_token_logprobs(out.logits_shard, tokens, data_pack["train_cu_seqlens"])
            report_training_event("loss")
            loss_out = worker.loss_fn(data_pack, logprobs)
            metrics = None
            if isinstance(loss_out, tuple):
                loss, metrics = loss_out
            else:
                loss = loss_out
            if not isinstance(loss, torch.Tensor):
                raise TypeError("train_loss_fn must return a torch.Tensor")
            mtp_logits_shard = getattr(out, "mtp_logits_shard", None)
            if mtp_logits_shard is not None:
                mtp_loss = self._mtp_loss(mtp_logits_shard, tokens, data_pack)
                loss = loss + mtp_loss_scale * mtp_loss
                # Keep the tensor; the returned metrics are converted to floats
                # after backward, avoiding a GPU sync on the hot path here.
                metrics = dict(metrics or {})
                metrics["mtp_loss"] = mtp_loss.detach()
            elif mtp_loss_scale > 0.0:
                # E.g. bailing v2 checkpoints declare MTP layers in their config
                # but the model family implements none; without this the opt-in
                # would no-op with nothing distinguishing it from a working run.
                warnings.warn(
                    "runtime.mtp_loss_scale is set but the model produced no MTP logits; "
                    "the MTP loss is inactive for this model family.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            report_training_event("backward_start")
            (loss / max(grad_scale, 1)).backward()
            report_training_event("backward_end")
            if compression_trial is not None:
                # Calibration only reads gradients: snapshot them and clear the
                # parameter slots so no accumulation or optimizer step follows.
                # Keep snapshots on host memory: a full FP32 gradient map of a
                # 0.6B model is ~2.4 GB, and holding the reference plus the
                # current trial on an 8 GB card pushes calibration into CUDA
                # host-memory fallback (orders of magnitude slower). Calibration
                # error is a scalar ratio, so CPU copies are numerically
                # equivalent and keep the GPU peak to one gradient map.
                grads = {
                    name: parameter.grad.detach().to("cpu", copy=True)
                    for name, parameter in train_model.named_parameters()
                    if parameter.grad is not None
                }
                for parameter in train_model.parameters():
                    parameter.grad = None
                return {"compression_grads": grads, "compression_capture": capture_state}
        stream_gradient_shards = bool(getattr(worker.optimizer, "stream_gradient_shards", False))
        if stream_gradient_shards:
            # AdamW4bit consumes each microbatch directly into compact BF16 DP
            # shards. This avoids materializing the full-model FP32 main_grad
            # copy that otherwise dominates optimizer-step peak memory.
            self._sync_tensor_parallel_replicated_gradients()
            worker.optimizer.reduce_scatter_gradients()
        else:
            # Preserve the established FP32 accumulation path for every other
            # optimizer, including AdamW8bit.
            self._accumulate_main_gradients()
        stepped = allow_step
        grad_norm = None
        multimodal_grad_metrics = None
        clipped_grad_norm = None
        optimizer_state_metrics = None
        if stepped:
            if not stream_gradient_shards:
                self._sync_data_parallel_gradients()
                self._sync_tensor_parallel_replicated_gradients()
            self._finalize_router_expert_bias()
            multimodal_groups = tuple(
                group
                for group in worker.multimodal_lr_schedules
                if any(getattr(param, "_areno_lr_group", None) == group for param in worker.model.parameters())
            )
            if "_jev_groups" in data_pack:
                multimodal_groups = (*multimodal_groups, "head")
            if stream_gradient_shards:
                grad_norms = _grad_norms_from_shards(worker.optimizer.grad_shards(), multimodal_groups)
            else:
                grad_norms = _grad_norms(worker.model.parameters(), multimodal_groups)
            grad_norm = grad_norms.pop("global")
            if "_jev_groups" in data_pack:
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("nonfinite JEV gradient; update was not applied")
                group = "lora" if worker.adapter_registry is not None else "backbone"
                metrics[group + "_grad_norm"] = math.sqrt(max(grad_norm**2 - grad_norms["head"] ** 2, 0))
            multimodal_grad_metrics = (
                {f"{group}_grad_norm": grad_norms[group] for group in multimodal_groups} if multimodal_groups else None
            )
            clipped_grad_norm = grad_norm
            if worker.grad_clip_norm is not None:
                if stream_gradient_shards:
                    clip_coefficient = float(worker.grad_clip_norm) / (grad_norm + 1.0e-6) if grad_norm > 0.0 else 1.0
                    if clip_coefficient < 1.0:
                        worker.optimizer.scale_gradients(clip_coefficient)
                else:
                    _clip_grad_norm(worker.model.parameters(), grad_norm, worker.grad_clip_norm)
                clipped_grad_norm = min(grad_norm, float(worker.grad_clip_norm))
            current_lr = self._lr_for_step(worker._global_step + 1)
            worker.optimizer.lr = current_lr
            multimodal_lrs = self._set_multimodal_lrs(worker._global_step + 1)
            report_training_event("optimizer_start")
            worker.optimizer.step()
            report_training_event("optimizer_end")
            state_memory_metrics = getattr(worker.optimizer, "state_memory_metrics", None)
            state_quantizer = getattr(worker.optimizer, "state_quantizer", None)
            if callable(state_memory_metrics) and state_quantizer == "dynamic-tree-v1":
                optimizer_state_metrics = {f"adam8_{name}": value for name, value in state_memory_metrics().items()}
            elif callable(state_memory_metrics) and str(state_quantizer).startswith("signed-de4/"):
                optimizer_state_metrics = {f"adam4_{name}": value for name, value in state_memory_metrics().items()}
            worker.optimizer.zero_grad(set_to_none=True)
            worker._global_step += 1
            if worker.adapter_registry is not None:
                worker.adapter_registry.increment_version()
            if accelerator is not None:
                accelerator.empty_cache()
        else:
            current_lr = worker.optimizer.lr
            multimodal_lrs = self._current_multimodal_lrs()
        if ctx.is_rank0:
            if "_label_questions" in data_pack and accelerator is not None:
                metrics = dict(metrics or {})
                metrics["label_peak_allocated_bytes"] = accelerator.max_memory_allocated(worker.device)
                metrics["label_peak_reserved_bytes"] = accelerator.max_memory_reserved(worker.device)
            if auto_tune_probe and accelerator is not None:
                accelerator.synchronize(worker.device)
                total = accelerator.get_device_properties(worker.device).total_memory
                peak = accelerator.max_memory_allocated(worker.device)
                if metrics is None:
                    metrics = {}
                metrics["auto_tune_worker_peak_mem_frac"] = float(peak) / float(total)
            return {
                "loss": float(loss.detach().cpu()),
                "stepped": stepped,
                "global_step": worker._global_step,
                "adapter_version": (worker.adapter_registry.version if worker.adapter_registry is not None else None),
                "metrics": _merge_metrics(
                    metrics,
                    None,
                    {"lr": current_lr},
                    multimodal_lrs,
                    {"sequence_parallel": float(model_kwargs["train_meta"].sequence_parallel)},
                    {"grad_norm": grad_norm} if grad_norm is not None else None,
                    multimodal_grad_metrics,
                    {"clipped_grad_norm": clipped_grad_norm} if clipped_grad_norm is not None else None,
                    optimizer_state_metrics,
                    compressor.last_stats if compressor is not None and capture_state is not None else None,
                ),
            }
        return None

    # -- adaptive saved-activation compression -----------------------------
    def _prepare_activation_compression(self, packs: list) -> None:
        """Calibrate on the first step and periodically re-check the saved plan."""

        compressor = getattr(self.worker, "activation_compressor", None)
        if compressor is None or not packs:
            return
        step = int(self.worker._global_step)
        if compressor.plan is None:
            self._calibrate_activation_compression(packs, step)
            return
        interval = compressor.check_interval
        if interval <= 0 or step - int(compressor.plan.step) < interval:
            return
        calibration_error, validation_error = self._measure_activation_compression(packs)
        worst = max(calibration_error, validation_error if validation_error is not None else 0.0)
        if worst <= compressor.error_budget:
            compressor.plan.step = step
            compressor.plan.calibration_error = calibration_error
            compressor.plan.validation_error = validation_error
            logger.info(
                "actc recheck passed step=%d calibration_error=%.4f%% validation_error=%s",
                step,
                calibration_error * 100.0,
                "n/a" if validation_error is None else f"{validation_error * 100.0:.4f}%",
            )
            return
        logger.info(
            "actc recheck exceeded budget step=%d error=%.4f%% budget=%.4f%%; recalibrating",
            step,
            worst * 100.0,
            compressor.error_budget * 100.0,
        )
        self._calibrate_activation_compression(packs, step)

    def _calibrate_activation_compression(self, packs: list, step: int) -> None:
        if get_tp_context().world_size != 1:
            raise RuntimeError("activation compression calibration requires a single GPU")
        compressor = self.worker.activation_compressor
        rng = self._compression_rng_snapshot()
        try:
            outcome = calibrate_plan(
                compressor,
                self._compression_trial_runner(packs[0], rng),
                step=step,
                run_holdout=self._compression_trial_runner(packs[1], rng) if len(packs) > 1 else None,
                logger=logger.info,
            )
        finally:
            self._compression_rng_restore(rng)
        if outcome.skipped:
            compressor.skipped_calibrations += 1
            if compressor.skipped_calibrations <= 1:
                # Keep the plan unset so the next step retries calibration on a
                # fresh batch; training this step stays uncompressed.
                compressor.plan = None
                logger.info(
                    "actc calibration skipped step=%d reason=zero_reference_gradients; retrying next step",
                    step,
                )
            else:
                # Two consecutive zero-gradient batches: stay uncompressed for
                # now rather than paying for another calibration trial per step.
                logger.info(
                    "actc calibration skipped step=%d reason=zero_reference_gradients; staying uncompressed",
                    step,
                )
            return
        compressor.skipped_calibrations = 0
        bits = outcome.plan.bits
        logger.info(
            "actc calibrated step=%d slots=%d compressed=%d rounds=%d calibration_error=%.4f%% validation_error=%s bits=%s outlier_divisors=%s",
            step,
            len(bits),
            sum(1 for value in bits if value != 16),
            outcome.rounds,
            outcome.calibration_error * 100.0,
            "n/a" if outcome.validation_error is None else f"{outcome.validation_error * 100.0:.4f}%",
            bits,
            outcome.plan.outlier_divisors,
        )

    def _measure_activation_compression(self, packs: list) -> tuple[float, float | None]:
        compressor = self.worker.activation_compressor
        rng = self._compression_rng_snapshot()
        try:
            return measure_plan_error(
                compressor,
                self._compression_trial_runner(packs[0], rng),
                run_holdout=self._compression_trial_runner(packs[1], rng) if len(packs) > 1 else None,
            )
        finally:
            self._compression_rng_restore(rng)

    def _compression_trial_runner(self, data_pack_shards, rng):
        """Return a callable running one identical-RNG trial through `_train_step`."""

        def run(override):
            self._compression_rng_restore(rng)
            result = self._train_step(
                data_pack_shards,
                allow_step=False,
                grad_scale=1,
                compression_trial=_CompressionTrial(override),
            )
            return result["compression_grads"], result["compression_capture"]

        return run

    def _compression_rng_snapshot(self) -> dict:
        state = {"cpu": torch.random.get_rng_state()}
        if self.worker.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _compression_rng_restore(self, state: dict) -> None:
        torch.random.set_rng_state(state["cpu"])
        if "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])

    def _lr_for_step(self, step: int) -> float:
        """Compute the actor learning rate for a given optimizer step."""

        worker = self.worker
        return self._scheduled_lr(
            step,
            base_lr=worker.base_lr,
            min_lr=worker.min_lr,
            decay_steps=worker.lr_decay_steps,
            decay_style=worker.lr_decay_style,
            warmup_steps=worker.lr_warmup_steps,
        )

    @staticmethod
    def _scheduled_lr(
        step: int, *, base_lr: float, min_lr: float, decay_steps: int, decay_style: str, warmup_steps: int = 0
    ) -> float:
        if warmup_steps > 0 and step <= warmup_steps:
            return base_lr * step / warmup_steps
        if decay_style == "constant" or decay_steps <= 0:
            return base_lr
        decay_step = step - warmup_steps
        decay_steps = max(decay_steps - warmup_steps, 1)
        progress = min(max(decay_step / decay_steps, 0.0), 1.0)
        if decay_style == "linear":
            coeff = 1.0 - progress
        elif decay_style == "cosine":
            coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"unsupported lr_decay_style: {decay_style}")
        return min_lr + coeff * (base_lr - min_lr)

    def _set_multimodal_lrs(self, step: int) -> dict[str, float]:
        values = {}
        for group, schedule in self.worker.multimodal_lr_schedules.items():
            lr = self._scheduled_lr(
                step,
                base_lr=schedule["lr"],
                min_lr=schedule["min_lr"],
                decay_steps=schedule["decay_steps"],
                decay_style=schedule["decay_style"],
            )
            found = False
            for param in self.worker.optimizer.model_params:
                if getattr(param, "_areno_lr_group", None) == group:
                    param._areno_lr = lr
                    found = True
            if found:
                values[f"{group}_lr"] = lr
        return values

    def _current_multimodal_lrs(self) -> dict[str, float]:
        values = {}
        for param in self.worker.optimizer.model_params:
            group = getattr(param, "_areno_lr_group", None)
            if group is not None:
                values[f"{group}_lr"] = float(getattr(param, "_areno_lr", self.worker.optimizer.lr))
        return values

    def _sync_tensor_parallel_replicated_gradients(self) -> None:
        """Sum TP-replicated actor gradients with shard-local contributions."""

        worker = self.worker
        ctx = get_tp_context()
        if ctx.world_size == 1:
            return
        ranged = []
        for param in worker.model.parameters():
            grad = param_grad(param)
            if grad is None:
                continue
            output_range = getattr(param, "tp_replicated_output_range", None)
            if output_range is not None:
                start, end, global_size = output_range
                canonical_numel = global_size * grad[0].numel()
                ranged.append((grad, start, end, global_size, canonical_numel))
            elif bool(getattr(param, "tp_grad_allreduce", False)):
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        if not ranged:
            return
        packed = ranged[0][0].new_zeros(sum(item[-1] for item in ranged))
        offset = 0
        for grad, start, end, global_size, canonical_numel in ranged:
            canonical = packed.narrow(0, offset, canonical_numel).view(global_size, *grad.shape[1:])
            canonical[start:end].copy_(grad)
            offset += canonical_numel
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=ctx.group)
        offset = 0
        for grad, start, end, global_size, canonical_numel in ranged:
            canonical = packed.narrow(0, offset, canonical_numel).view(global_size, *grad.shape[1:])
            grad.copy_(canonical[start:end])
            offset += canonical_numel

    def _sync_data_parallel_gradients(self) -> None:
        """Average resident full gradients across data-parallel replicas."""

        worker = self.worker
        ctx = get_tp_context()
        if ctx.dp_size == 1:
            return
        for param in worker.model.parameters():
            grad = param_grad(param)
            if grad is None:
                continue
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.dp_group)
            grad.div_(ctx.dp_size)

    def _resolved_mtp_loss_scale(self) -> float:
        """Explicit runtime opt-in for the auxiliary MTP loss; 0 disables.

        The checkpoint's `mtp_loss_scaling_factor` is deliberately not
        inherited: it is a pretraining artifact, and the auxiliary NLL trains
        toward every response token — silently inheriting it would corrupt
        objectives like DPO where half the packed rows are rejected samples.
        """

        config = self.worker.config
        if getattr(config.model, "num_nextn_predict_layers", 0) <= 0:
            return 0.0
        return float(getattr(config.runtime, "mtp_loss_scale", None) or 0.0)

    def _mtp_loss(self, mtp_logits_shard: torch.Tensor, tokens: torch.Tensor, data_pack: dict) -> torch.Tensor:
        """Mean negative logprob of each response token t+2 under the MTP head."""

        mtp_logprobs, mtp_valid = packed_mtp_token_logprobs(mtp_logits_shard, tokens, data_pack["train_cu_seqlens"])
        response_mask = data_pack["packed_response_mask"]
        seq_ids = data_pack["packed_seq_ids"]
        # The t+2 target at action site k is trainable iff the next action
        # site of the same row targets a response token.
        mtp_mask = torch.zeros_like(response_mask)
        if response_mask.numel() > 1:
            mtp_mask[:-1] = response_mask[1:] & (seq_ids[:-1] == seq_ids[1:])
        mtp_mask &= mtp_valid
        return -(mtp_logprobs * mtp_mask).sum() / mtp_mask.sum().clamp(min=1)

    def _accumulate_main_gradients(self) -> None:
        """Fold one microbatch into resident FP32 parameter gradients."""

        for param in self.worker.model.parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            main_grad = getattr(param, "main_grad", None)
            if isinstance(main_grad, torch.Tensor):
                main_grad.add_(grad.to(dtype=main_grad.dtype))
            else:
                param.main_grad = grad.to(dtype=torch.float32)
            param.grad = None

    def _finalize_router_expert_bias(self) -> None:
        """Apply MoE router/expert bias corrections after gradient sync."""

        ctx = get_tp_context()
        self.worker.model.finalize_router_expert_bias(ctx.group, ctx.dp_group)


def _actor_train_model(worker):
    """Use eager Gemma4 backward while preserving compiled rollout forward."""

    if worker.config.model.model_type == "gemma4":
        return unwrap_model(worker.model)
    return worker.model


class _RationaleScorer(torch.nn.Module):
    """Run the model and score its rationale in one module, so functional_call swaps the LM head too."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, model_kwargs, pack):
        return _rationale_logprobs(self.model(**model_kwargs), self.model, pack)


def _rationale_logprobs(output, model, pack):
    return packed_next_token_logprobs_from_hidden(
        output.hidden_states,
        pack["input_ids"].long(),
        pack["train_cu_seqlens"],
        model.lm_head,
        logit_softcap=getattr(model, "final_logit_softcapping", None),
        response_mask=pack["packed_response_mask"],
    )

"""Actor training manager for `ArenoWorker`."""

from __future__ import annotations

import math
import time
import warnings
from contextlib import nullcontext

import torch
import torch.distributed as dist

from areno.engine.data import to_device
from areno.engine.layers.attention_backend.train import deterministic_flash_backward
from areno.engine.modeling import param_grad, unwrap_model
from areno.engine.parallel.context import get_tp_context
from areno.engine.protocol import TrainPayload
from areno.engine.runtime.activation_compression import ActivationCompressor, relative_error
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


class TrainingManager:
    """Own actor forward/backward, gradient sync, and optimizer stepping."""

    def __init__(self, worker):
        self.worker = worker
        self._recompute_plan_written = False
        self._rlcd_reference = None
        runtime = getattr(getattr(worker, "config", None), "runtime", None)
        self.activation_compression = None
        if getattr(runtime, "activation_compression", "none") != "none":
            self.activation_compression = ActivationCompressor(
                unwrap_model(worker.model),
                error_budget=runtime.activation_compression_error_budget,
                bits=runtime.activation_compression_bits,
            )
            # A checkpoint saved by a compressed run carries its plan.
            self.activation_compression.load(worker.config.model_path)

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
        accelerator = accelerator_module(worker.device)
        results = []
        try:
            # Inside the try, so a failed calibration restores the idle state like a failed step.
            calibration_metrics = self._maybe_calibrate_activation_compression(packs)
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
                if index == group_start and accelerator is not None:
                    # Peak memory metrics cover one optimizer step's microbatches.
                    accelerator.reset_peak_memory_stats(worker.device)
                results.append(
                    self._train_step(
                        data_pack_shards,
                        allow_step=allow_step,
                        grad_scale=group_size,
                    )
                )
            if calibration_metrics and results and results[0] is not None:
                results[0]["metrics"] = {**(results[0]["metrics"] or {}), **calibration_metrics}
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
    ) -> dict | None:
        """Run a single actor forward + backward microbatch."""

        worker = self.worker
        ctx = get_tp_context()
        if not worker._train_state_ready:
            worker._prepare_for_train()
        train_model = _actor_train_model(worker)
        train_model.train()
        data_pack = dict(data_pack_shards[ctx.dp_rank])
        accelerator = accelerator_module(worker.device)
        if "_jev_groups" in data_pack:
            from types import SimpleNamespace

            from areno.api.backend.cuda.decision import backward_questions

            auto_tune_probe = False
            model_kwargs = {"train_meta": SimpleNamespace(sequence_parallel=worker.config.effective_sequence_parallel)}
            loss, metrics = backward_questions(worker, data_pack, grad_scale=grad_scale, model=train_model)
        else:
            data_pack, model_kwargs, auto_tune_probe, loss, metrics = self._backward_microbatch(
                train_model, data_pack, grad_scale=grad_scale
            )
        compression_metrics = None
        if self.activation_compression is not None and self.activation_compression.last_capture is not None:
            compression_metrics = self.activation_compression.last_capture.stats.metrics()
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
        step_memory_metrics = None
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
            step_memory_metrics = self._optimizer_step(accelerator)
            report_training_event("optimizer_end")
            state_memory_metrics = getattr(worker.optimizer, "state_memory_metrics", None)
            state_quantizer = getattr(worker.optimizer, "state_quantizer", None)
            if callable(state_memory_metrics) and state_quantizer == "dynamic-tree-v1":
                optimizer_state_metrics = {f"adam8_{name}": value for name, value in state_memory_metrics().items()}
            elif callable(state_memory_metrics) and str(state_quantizer).startswith("signed-de4/"):
                optimizer_state_metrics = {f"adam4_{name}": value for name, value in state_memory_metrics().items()}
            worker.optimizer.zero_grad(set_to_none=True)
            if step_memory_metrics is not None:
                # Weights plus persistent optimizer state once gradients are released.
                step_memory_metrics["allocated_bytes"] = float(accelerator.memory_allocated(worker.device))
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
                metrics["label_peak_allocated_bytes"] = _microbatch_peak(
                    accelerator, worker.device, step_memory_metrics, "allocated"
                )
                metrics["label_peak_reserved_bytes"] = _microbatch_peak(
                    accelerator, worker.device, step_memory_metrics, "reserved"
                )
            if auto_tune_probe and accelerator is not None:
                accelerator.synchronize(worker.device)
                total = accelerator.get_device_properties(worker.device).total_memory
                peak = _microbatch_peak(accelerator, worker.device, step_memory_metrics, "allocated")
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
                    step_memory_metrics,
                    compression_metrics,
                ),
            }
        return None

    def _backward_microbatch(self, train_model, data_pack: dict, *, grad_scale: int, plan="current"):
        """Pack one microbatch, run the model and loss, and backpropagate.

        ``plan`` is the activation compression plan for the model forward (see
        ``ActivationCompressor.capture``); it is ignored when compression is off.
        """

        worker = self.worker
        ctx = get_tp_context()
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
                reference = torch.func.functional_call(train_model, self._rlcd_reference, (), model_kwargs)
                data_pack["_rlcd_reference"] = _rationale_logprobs(reference, train_model, data_pack)
                del reference
        report_training_event(
            "forward_start", tokens=tokens.numel(), sequences=data_pack["train_cu_seqlens"].numel() - 1
        )
        compression = (
            self.activation_compression.capture(plan) if self.activation_compression is not None else nullcontext()
        )
        with routing_replay_context(train_meta), compression:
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
        return data_pack, model_kwargs, auto_tune_probe, loss, metrics

    def _maybe_calibrate_activation_compression(self, packs: list) -> dict[str, float] | None:
        """Calibrate, or check, the compression plan on this step's first two microbatches.

        Without a plan the first microbatch calibrates and the second, when
        present, is the held-out validation batch. Every
        ``activation_compression_check_interval`` steps the plan's error is
        measured on the first microbatch, and a plan over budget is
        recalibrated. Gradients are discarded afterwards, so the step itself
        trains exactly as without calibration.
        """

        compressor = self.activation_compression
        if compressor is None:
            return None
        worker = self.worker
        interval = worker.config.runtime.activation_compression_check_interval
        check = compressor.plan is not None and interval > 0 and worker._global_step > 0
        check = check and worker._global_step % interval == 0
        if compressor.plan is not None and not check:
            return None
        ctx = get_tp_context()
        train_model = _actor_train_model(worker)
        train_model.train()
        parameters = [parameter for parameter in worker.model.parameters() if parameter.requires_grad]

        def runner(data_pack_shards):
            def run(plan):
                for parameter in parameters:
                    parameter.grad = None
                self._backward_microbatch(train_model, dict(data_pack_shards[ctx.dp_rank]), grad_scale=1, plan=plan)
                return [parameter.grad for parameter in parameters]

            return run

        if len(packs) < 2:
            warnings.warn(
                "activation compression calibration has no held-out microbatch; "
                "use at least two microbatches per step to validate the plan",
                RuntimeWarning,
                stacklevel=2,
            )
        accelerator = accelerator_module(worker.device)
        if accelerator is not None:
            accelerator.reset_peak_memory_stats(worker.device)
        run = runner(packs[0])
        held_out = runner(packs[1]) if len(packs) > 1 else None
        if check:
            with deterministic_flash_backward():
                metrics = compressor.check(run, held_out)
        else:
            # FlashAttention's default backward is nondeterministic (dQ
            # atomics); report the configured backward's run-to-run gradient
            # difference, then calibrate against a deterministic backward so
            # that noise is not charged to compression.
            reference = [None if grad is None else grad.detach().clone() for grad in run(None)]
            nondeterminism = relative_error(run(None), reference)
            del reference
            with deterministic_flash_backward():
                metrics = compressor.calibrate(run, held_out)
            metrics["actc_baseline_nondeterminism"] = nondeterminism
        for parameter in parameters:
            parameter.grad = None
        if accelerator is not None and "actc_calibration_error" in metrics:
            metrics["actc_calibration_peak_allocated_bytes"] = float(accelerator.max_memory_allocated(worker.device))
        return metrics

    def _optimizer_step(self, accelerator) -> dict[str, float] | None:
        """Step the optimizer, reporting time and allocator peaks around the update.

        ``train_peak_*`` covers this step's forward/backward microbatches and
        ``optimizer_peak_*`` the update alone.
        """

        worker = self.worker
        if accelerator is None:
            worker.optimizer.step()
            return None
        device = worker.device
        accelerator.synchronize(device)
        metrics = {
            "train_peak_allocated_bytes": float(accelerator.max_memory_allocated(device)),
            "train_peak_reserved_bytes": float(accelerator.max_memory_reserved(device)),
        }
        accelerator.reset_peak_memory_stats(device)
        start = time.perf_counter()
        worker.optimizer.step()
        accelerator.synchronize(device)
        metrics["optimizer_step_time_s"] = time.perf_counter() - start
        metrics["optimizer_peak_allocated_bytes"] = float(accelerator.max_memory_allocated(device))
        metrics["optimizer_peak_reserved_bytes"] = float(accelerator.max_memory_reserved(device))
        return metrics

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


def _microbatch_peak(accelerator, device, step_memory_metrics: dict | None, kind: str) -> int:
    """Allocator peak since the microbatch reset it, across the reset in ``_optimizer_step``.

    ``_optimizer_step`` records the forward/backward peak and then resets the
    counters to measure the update alone; fold that recorded peak back in.
    """

    read = accelerator.max_memory_allocated if kind == "allocated" else accelerator.max_memory_reserved
    before = (step_memory_metrics or {}).get(f"train_peak_{kind}_bytes", 0)
    return max(int(read(device)), int(before))


def _actor_train_model(worker):
    """Use eager Gemma4 backward while preserving compiled rollout forward."""

    if worker.config.model.model_type == "gemma4":
        return unwrap_model(worker.model)
    return worker.model


def _rationale_logprobs(output, model, pack):
    return packed_next_token_logprobs_from_hidden(
        output.hidden_states,
        pack["input_ids"].long(),
        pack["train_cu_seqlens"],
        model.lm_head,
        logit_softcap=getattr(model, "final_logit_softcapping", None),
        response_mask=pack["packed_response_mask"],
    )

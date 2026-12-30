"""CUDA adapter from the public `Trainer` API onto `ArenoEngine`.

areno can run colocated or independent train and rollout engines. This file is
the thin glue that:

- starts the engine with the dataclass-validated `CudaConfig`,
- forwards rollout requests through `generate_rollout` while translating
  SDK `SamplingParams` into the engine's own type,
- packs `TrainSequence` objects with the CUDA training adapter, and
- routes the caller's loss function into the engine's training step via the
  small `_external_loss_dispatcher` hook so the engine itself stays
  algorithm-agnostic.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

from areno import _configure_torch_runtime
from areno.api.algorithms import grpo_loss_fn
from areno.api.backend.base import Backend, BackendCapabilities, register_backend
from areno.api.backend.common import (
    expand_prompt_features,
    expand_prompts,
    group_rollout_sequences,
    reduce_microbatch_metrics,
    train_microbatches,
)
from areno.api.backend.cuda.checkpoint import save_checkpoint
from areno.api.backend.cuda.generation import rollout_options
from areno.api.backend.cuda.losses import dispatch_loss
from areno.api.backend.cuda.training import (
    annotate_opd_token_mean_packs,
    annotate_sft_token_mean_packs,
    is_opd_loss_fn,
    is_sft_loss_fn,
    make_train_pack,
    pad_token_id,
    sft_target_token_count,
)
from areno.api.config import CudaConfig
from areno.api.context import Context
from areno.api.models import BackendType, RolloutResult, RolloutSequence, SamplingParams, TrainSequence
from areno.api.roles import ModelRole

_configure_torch_runtime()

logger = logging.getLogger(__name__)
_SYS_PATH_LOCK = Lock()
_SYS_PATH_PREFERRED = False


def _prefer_repo_areno() -> None:
    """Prefer this repository's engine packages over installed wheels.

    Promote the repository root so local code wins over stale installed
    packages for `areno`, `areno.models`, and `areno.accel`.
    """

    global _SYS_PATH_PREFERRED
    with _SYS_PATH_LOCK:
        if _SYS_PATH_PREFERRED:
            return
        repo_root = Path(__file__).resolve().parents[4]
        if not (repo_root / "areno").is_dir():
            _SYS_PATH_PREFERRED = True
            return
        repo_root_str = str(repo_root)
        try:
            sys.path.remove(repo_root_str)
        except ValueError:
            pass
        sys.path.insert(0, repo_root_str)
        _SYS_PATH_PREFERRED = True


@register_backend(BackendType.CUDA)
class CudaBackend(Backend):
    """Backend adapter that maps `Trainer` calls onto `areno.ArenoEngine`."""

    def __init__(self):
        """Create an adapter; workers are started by `initialize`."""

        super().__init__()
        self._train_engine = None
        self._rollout_engine = None
        self._separate_rollout = False
        self._train_policy_version = 0
        self._rollout_policy_version = 0
        self._policy_sync_lock = Lock()
        self._rollout_session_active = False
        self._async_overlap = False
        self._policy_sync_bucket_bytes = 64 * 1024 * 1024
        self._policy_sync_timeout_s: float | None = None
        self._pending_policy_sync_metrics: dict[str, float] = {}
        # Per-step wall-time accumulators used to print the
        # rollout/train/end-to-end breakdown after `train` completes.
        self._step_e2e_start: float | None = None
        self._step_rollout_time_s = 0.0

    @classmethod
    def capabilities(cls) -> BackendCapabilities:
        return BackendCapabilities(
            algorithms=frozenset(
                {"sft", "dpo", "gspo", "grpo", "ppo", "jev", "label_jev", "sgl-jev-dense", "rlcd", "opd"}
            ),
            model_roles=frozenset({"actor", "ref", "reward", "critic", "teacher"}),
            multimodal=True,
            distributed=True,
            custom_loss=True,
        )

    def _require_train_engine(self):
        """Return the initialized training engine."""

        if self._train_engine is None:
            raise RuntimeError("CudaBackend is not initialized")
        return self._train_engine

    def _require_rollout_engine(self):
        """Return the independent rollout engine or the colocated engine."""

        return self._rollout_engine or self._require_train_engine()

    def close(self) -> None:
        """Stop backend worker processes and release engine resources."""

        engines = tuple(engine for engine in (self._rollout_engine, self._train_engine) if engine is not None)
        self._train_engine = None
        self._rollout_engine = None
        self._separate_rollout = False
        self._rollout_session_active = False
        self._async_overlap = False
        self._policy_sync_timeout_s = None
        self._pending_policy_sync_metrics = {}
        for engine in engines:
            engine.close()

    def initialize(self, ctx: Context):
        _prefer_repo_areno()
        from areno import ArenoEngine, OptimizerConfig, RuntimeConfig

        cfg = ctx.custom_config
        if cfg is None:
            cfg = CudaConfig()
        if not isinstance(cfg, CudaConfig):
            raise TypeError(f"CudaBackend requires CudaConfig, got {type(cfg)!r}")
        # Derive the DP/TP layout: world = dp * tp must hold exactly. When the
        # caller omits `dp_size` we infer it from `world_size / tp_size`.
        world_size = int(ctx.world_size)
        tp_size = int(cfg.tp_size)
        if world_size % tp_size != 0:
            raise ValueError(f"world_size={world_size} must be divisible by tp_size={tp_size}")
        dp_size = cfg.dp_size
        dp_size = world_size // tp_size if dp_size is None else int(dp_size)
        if dp_size * tp_size != world_size:
            raise ValueError(f"dp_size * tp_size must equal world_size, got {dp_size} * {tp_size} != {world_size}")
        devices = cfg.devices
        if devices is None and ctx.world_size:
            devices = list(range(world_size))
        if devices is None or len(devices) != world_size:
            raise ValueError(f"training device count must equal world_size={world_size}")
        if cfg.rollout_tp_size is not None and cfg.rollout_devices is None:
            raise ValueError("rollout_tp_size requires rollout_devices")
        if not cfg.uses_separate_rollout_engine():
            self._train_engine = ArenoEngine.from_pretrained(
                cfg.model_path or ctx.model_path,
                tp_size=tp_size,
                sequence_parallel=cfg.sequence_parallel,
                dp_size=dp_size,
                devices=devices,
                dummy_load=cfg.dummy_load,
                optimizer_config=OptimizerConfig(**cfg.optimizer),
                runtime_config=RuntimeConfig(**cfg.runtime),
                loss_fn=dispatch_loss,
                role="rollout" if getattr(cfg, "inference_only", False) else "train",
                policy_sync_bucket_mb=cfg.policy_sync_bucket_mb,
                lora_config=cfg.lora,
                reference_mode=cfg.reference_mode,
                base_model_name_or_path=cfg.base_model_name_or_path,
            )
            return
        self._policy_sync_bucket_bytes = cfg.policy_sync_bucket_mb * 1024 * 1024

        from areno.engine.protocol import (
            ClusterPartition,
            DistributedWorldSpec,
            start_partitioned_clusters,
        )

        rollout_devices = list(cfg.rollout_devices or ())
        rollout_tp_size = cfg.resolved_rollout_tp_size()
        if not rollout_devices:
            raise ValueError("rollout_devices must be non-empty")
        if len(rollout_devices) % rollout_tp_size != 0:
            raise ValueError("len(rollout_devices) must be divisible by rollout_tp_size")
        train_partition = ClusterPartition(
            role="train",
            global_rank_offset=0,
            local_world_size=world_size,
            tp_size=tp_size,
            devices=tuple(devices or ()),
        )
        rollout_partition = ClusterPartition(
            role="rollout",
            global_rank_offset=world_size,
            local_world_size=len(rollout_devices),
            tp_size=rollout_tp_size,
            devices=tuple(rollout_devices),
        )
        world_spec = DistributedWorldSpec(
            master_addr="127.0.0.1",
            # Placeholder: start_partitioned_clusters creates a coordinator-held
            # TCPStore with port=0 and fills in the resolved port before spawn.
            master_port=0,
            global_world_size=world_size + len(rollout_devices),
            train=train_partition,
            rollout=rollout_partition,
        )
        common = {
            "dummy_load": cfg.dummy_load,
            "runtime_config": RuntimeConfig(**cfg.runtime),
            "sequence_parallel": cfg.sequence_parallel,
            "start": False,
            "policy_sync_bucket_mb": cfg.policy_sync_bucket_mb,
        }
        self._train_engine = ArenoEngine.from_pretrained(
            cfg.model_path or ctx.model_path,
            tp_size=tp_size,
            dp_size=dp_size,
            devices=devices,
            optimizer_config=OptimizerConfig(**cfg.optimizer),
            loss_fn=dispatch_loss,
            role="train",
            lora_config=cfg.lora,
            reference_mode=cfg.reference_mode,
            base_model_name_or_path=cfg.base_model_name_or_path,
            cluster_kwargs={"world_spec": world_spec, "partition": train_partition},
            **common,
        )
        rollout_runtime = RuntimeConfig(**cfg.runtime)
        self._rollout_engine = ArenoEngine.from_pretrained(
            cfg.model_path or ctx.model_path,
            tp_size=rollout_tp_size,
            dp_size=len(rollout_devices) // rollout_tp_size,
            devices=rollout_devices,
            dummy_load=cfg.dummy_load,
            runtime_config=rollout_runtime,
            loss_fn=None,
            role="rollout",
            lora_config=cfg.lora,
            base_model_name_or_path=cfg.base_model_name_or_path,
            policy_sync_bucket_mb=cfg.policy_sync_bucket_mb,
            start=False,
            cluster_kwargs={"world_spec": world_spec, "partition": rollout_partition},
        )
        try:
            start_partitioned_clusters(
                self._train_engine.cluster,
                self._rollout_engine.cluster,
                world_spec,
            )
        except BaseException:
            self.close()
            raise
        self._separate_rollout = True

    def _validate_policy_plans(self) -> None:
        """Refresh live tensor views and reject any cross-rank layout mismatch."""

        # Model onload/offload replaces Parameter storage. Rebuild the plan for
        # every version so tasks always reference the currently-live tensors;
        # the metadata comparison is cheap and also guards adapter drift.
        from areno.engine.protocol import Op

        # Preparation is local to each partition; only publication needs both plans.
        train_call = self._require_train_engine().cluster.submit(Op.POLICY_SYNC_PLAN)
        rollout_call = self._require_rollout_engine().cluster.submit(Op.POLICY_SYNC_PLAN)
        train_results = train_call.result(timeout=self._policy_sync_timeout_s)
        rollout_results = rollout_call.result(timeout=self._policy_sync_timeout_s)
        train_plan = train_results[0]
        rollout_plan = rollout_results[0]
        if any(result != train_plan for result in train_results):
            raise RuntimeError("training ranks produced inconsistent policy synchronization plans")
        if any(result != rollout_plan for result in rollout_results):
            raise RuntimeError("rollout ranks produced inconsistent policy synchronization plans")
        if train_plan != rollout_plan:
            raise RuntimeError("train and rollout policy synchronization layouts do not match")

    def _sync_policy_if_needed(self) -> None:
        """Synchronize one new optimizer version before rollout starts."""

        if not self._separate_rollout or self._train_policy_version == self._rollout_policy_version:
            return
        with self._policy_sync_lock:
            if self._train_policy_version == self._rollout_policy_version:
                return
            sync_started = time.perf_counter()
            sync_started_at_s = time.time()
            source_version = self._train_policy_version
            destination_version = self._rollout_policy_version
            try:
                self._validate_policy_plans()
                plan_time_s = time.perf_counter() - sync_started
                from areno.engine.protocol import Op, PolicySyncPayload

                payload = PolicySyncPayload(
                    version=source_version,
                    bucket_bytes=self._policy_sync_bucket_bytes,
                )
                train_call = self._require_train_engine().cluster.submit(Op.POLICY_SYNC_PUBLISH, payload)
                rollout_call = self._require_rollout_engine().cluster.submit(Op.POLICY_SYNC_RECEIVE, payload)
                train_results = train_call.result(timeout=self._policy_sync_timeout_s)
                rollout_results = rollout_call.result(timeout=self._policy_sync_timeout_s)
                results = train_results + rollout_results
                if not results or any(not isinstance(result, dict) for result in results):
                    raise RuntimeError("policy synchronization workers did not return transfer summaries")
                fields = ("version", "bytes", "tensors")
                expected = tuple(results[0][field] for field in fields)
                if expected[0] != source_version or any(
                    tuple(result[field] for field in fields) != expected for result in results[1:]
                ):
                    raise RuntimeError("policy synchronization workers returned inconsistent transfer summaries")
            except BaseException as error:
                sync_finished_at_s = time.time()
                logger.error(
                    "policy_sync_failed source_version=%d destination_version=%d started_at_s=%.6f "
                    "finished_at_s=%.6f total_s=%.6f failure_reason=%s",
                    source_version,
                    destination_version,
                    sync_started_at_s,
                    sync_finished_at_s,
                    time.perf_counter() - sync_started,
                    f"{type(error).__name__}: {error}",
                )
                raise

            self._rollout_policy_version = source_version
            sync_finished_at_s = time.time()
            total_s = time.perf_counter() - sync_started
            transfer_s = max(float(result["elapsed_s"]) for result in results)
            transferred_bytes = int(results[0]["bytes"])
            tensors = int(results[0]["tensors"])
            throughput_gbps = transferred_bytes * 8 / max(transfer_s, 1e-12) / 1e9
            self._pending_policy_sync_metrics = {
                "policy_sync_time_s": total_s,
                "policy_sync_plan_time_s": plan_time_s,
                "policy_sync_transfer_time_s": transfer_s,
                "policy_sync_bytes": float(transferred_bytes),
                "policy_sync_tensors": float(tensors),
                "policy_sync_throughput_gbps": throughput_gbps,
                "policy_sync_source_version": float(source_version),
                "policy_sync_destination_version": float(self._rollout_policy_version),
                "policy_sync_started_at_s": sync_started_at_s,
                "policy_sync_finished_at_s": sync_finished_at_s,
            }
            logger.info(
                "policy_sync source_version=%d destination_version=%d started_at_s=%.6f finished_at_s=%.6f "
                "total_s=%.6f transfer_s=%.6f bytes=%d tensors=%d throughput_gbps=%.3f",
                source_version,
                self._rollout_policy_version,
                sync_started_at_s,
                sync_finished_at_s,
                total_s,
                transfer_s,
                transferred_bytes,
                tensors,
                throughput_gbps,
            )

    def enable_async_overlap(self, *, policy_sync_timeout_s: float | None = None) -> None:
        """Allow disjoint rollout and train engines to run concurrently."""

        if not self._separate_rollout:
            raise RuntimeError("async rollout/train overlap requires a separate rollout engine")
        if policy_sync_timeout_s is not None and policy_sync_timeout_s <= 0:
            raise ValueError("policy_sync_timeout_s must be positive")
        self._policy_sync_timeout_s = policy_sync_timeout_s
        self._async_overlap = True

    def rollout_policy_version(self, ctx: Context) -> int | None:
        del ctx
        return self._rollout_policy_version if self._separate_rollout else None

    def train_policy_version(self, ctx: Context) -> int | None:
        del ctx
        return self._train_policy_version if self._separate_rollout else None

    def rollout_batch(
        self,
        ctx: Context,
        prompt_tokens: list[list[int]],
        n_samples: int,
        sampling_params: SamplingParams,
        prompt_features: list[dict | None] | None = None,
    ) -> list[RolloutResult]:
        engine = self._require_rollout_engine()
        if not prompt_tokens:
            return []
        if prompt_features is not None and len(prompt_features) != len(prompt_tokens):
            raise ValueError("prompt_features must have the same length as prompt_tokens")
        if not self._rollout_session_active:
            self._sync_policy_if_needed()
        policy_version = self._rollout_policy_version if self._separate_rollout else None
        # Replicate each already-tokenized prompt `n_samples` times so the
        # engine treats each completion as independent while preserving the
        # `[prompt0_sample0, prompt0_sample1, ..., promptN_sampleK]` layout.
        flat_prompts = expand_prompts(prompt_tokens, n_samples)
        flat_features = expand_prompt_features(prompt_features, len(prompt_tokens), n_samples)
        options = rollout_options(ctx, sampling_params)

        if not self._async_overlap and self._step_e2e_start is None:
            self._step_e2e_start = time.perf_counter()
            self._step_rollout_time_s = 0.0
        # Translate the public SamplingParams into the engine's native type.
        # Greedy decoding is implemented by forcing temperature to zero.
        rollout_start = time.perf_counter()
        rollout = engine.generate_rollout(
            flat_prompts,
            prompt_features=flat_features,
            max_new_tokens=sampling_params.max_new_tokens,
            max_running_prompts=options["max_running_prompts"],
            max_prompt_len=options["max_prompt_len"],
            eos_token_id=options["eos_token_id"],
            decode_progress_interval_s=options["decode_progress_interval_s"],
            sampling_params=options["sampling_params"],
        )
        self._step_rollout_time_s += time.perf_counter() - rollout_start
        # Repack the flat result into per-prompt groups of `n_samples`
        # completions so downstream code can iterate `for item, result`.
        sequences = [
            RolloutSequence(
                resp_tokens=tokens,
                resp_logprobs=rollout.logprobs[index, : len(tokens)].tolist(),
                routed_experts=(rollout.routed_experts[index] if rollout.routed_experts is not None else None),
            )
            for index, tokens in enumerate(rollout.response_ids)
        ]
        return group_rollout_sequences(
            sequences,
            len(prompt_tokens),
            n_samples,
            adapter_version=rollout.adapter_version,
            policy_version=policy_version,
        )

    def begin_rollout_session(self, ctx: Context) -> None:
        """Prepare colocated actor state before rollout requests are issued."""

        del ctx
        self._sync_policy_if_needed()
        self._require_rollout_engine().begin_rollout_session()
        self._rollout_session_active = True

    async def begin_rollout_session_async(self, ctx: Context) -> None:
        """Async rollout-session begin hook for agentic callers."""

        del ctx
        await asyncio.to_thread(self._sync_policy_if_needed)
        await self._require_rollout_engine().begin_rollout_session_async()
        self._rollout_session_active = True

    async def sync_rollout_session_async(self, ctx: Context) -> None:
        """Synchronize worker TP groups before agentic request rollout."""

        del ctx
        await self._require_rollout_engine().sync_rollout_session_async()

    def dp_size(self, ctx: Context) -> int:
        """Return the engine's effective DP size after backend initialization."""

        del ctx
        return int(self._require_rollout_engine().config.dp_size)

    def model_context_len(self, ctx: Context) -> int | None:
        """Return the checkpoint's max position embeddings from the loaded engine config."""

        del ctx
        return int(self._require_rollout_engine().config.model.max_position_embeddings)

    def probe_rollout_cache(
        self,
        ctx: Context,
        *,
        max_new_tokens: int,
        max_running_prompts: int,
        max_prompt_len: int,
    ) -> float:
        """Allocate rollout cache and capture decode graphs without generating."""

        del ctx
        return self._require_rollout_engine().probe_rollout_cache(
            max_new_tokens=max_new_tokens,
            max_running_prompts=max_running_prompts,
            max_prompt_len=max_prompt_len,
        )

    def end_rollout_session(self, ctx: Context) -> None:
        """Finalize rollout-only state before scoring or training."""

        del ctx
        self._require_rollout_engine().end_rollout_session()
        self._rollout_session_active = False

    async def end_rollout_session_async(self, ctx: Context) -> None:
        """Async rollout-session end hook for agentic callers."""

        del ctx
        await self._require_rollout_engine().end_rollout_session_async()
        self._rollout_session_active = False

    async def rollout_batch_async(
        self,
        ctx: Context,
        prompt_tokens: list[list[int]],
        n_samples: int,
        sampling_params: SamplingParams,
        prompt_features: list[dict | None] | None = None,
    ) -> list[RolloutResult]:
        """Async rollout entry for serving/agentic callers."""

        engine = self._require_rollout_engine()
        if not prompt_tokens:
            return []
        if prompt_features is not None and len(prompt_features) != len(prompt_tokens):
            raise ValueError("prompt_features must have the same length as prompt_tokens")
        if not self._rollout_session_active:
            await asyncio.to_thread(self._sync_policy_if_needed)
        policy_version = self._rollout_policy_version if self._separate_rollout else None
        prompts = expand_prompts(prompt_tokens, n_samples)
        flat_features = expand_prompt_features(prompt_features, len(prompt_tokens), n_samples)
        options = rollout_options(ctx, sampling_params)
        if not self._async_overlap and self._step_e2e_start is None:
            self._step_e2e_start = time.perf_counter()
            self._step_rollout_time_s = 0.0
        rollout = await engine.generate_rollout_async(
            prompts,
            prompt_features=flat_features,
            max_new_tokens=sampling_params.max_new_tokens,
            max_running_prompts=options["max_running_prompts"],
            max_prompt_len=options["max_prompt_len"],
            eos_token_id=options["eos_token_id"],
            decode_progress_interval_s=options["decode_progress_interval_s"],
            sampling_params=options["sampling_params"],
        )
        sequences = [
            RolloutSequence(
                resp_tokens=tokens,
                resp_logprobs=rollout.logprobs[index, : len(tokens)].tolist(),
                routed_experts=(rollout.routed_experts[index] if rollout.routed_experts is not None else None),
            )
            for index, tokens in enumerate(rollout.response_ids)
        ]
        return group_rollout_sequences(
            sequences,
            len(prompt_tokens),
            n_samples,
            adapter_version=rollout.adapter_version,
            policy_version=policy_version,
        )

    def train(
        self,
        ctx: Context,
        batch_data: list[TrainSequence],
        loss_fn: Callable,
        mini_bs: int,
        gradient_accumulation_steps: int | None = None,
    ) -> dict[str, float]:
        engine = self._require_train_engine()
        if not callable(loss_fn):
            raise ValueError("CudaBackend requires a callable loss_fn")
        if self._separate_rollout and self._rollout_session_active and not self._async_overlap:
            raise RuntimeError("cannot update policy weights during an active rollout session")

        if engine.config.runtime.decision_head is not None:
            from areno.api.algorithms import describe_loss_fn
            from areno.api.backend.cuda.decision import train_questions

            if describe_loss_fn(loss_fn).name != "jev":
                raise ValueError("decision-head training requires the registered JEV loss")
            return train_questions(self, ctx, batch_data, loss_fn=loss_fn, mini_bs=mini_bs)

        train_start = time.perf_counter()
        if not self._async_overlap and self._step_e2e_start is None:
            self._step_e2e_start = train_start
            self._step_rollout_time_s = 0.0
        losses = []
        # Group complete trajectories into `mini_bs` chunks; each becomes a
        # pack and the loss function is stamped onto each pack so the engine's
        # forward worker can call it without having to know about the loss API.
        packs = []
        is_sft = is_sft_loss_fn(loss_fn)
        is_opd = is_opd_loss_fn(loss_fn)
        token_counts = [] if is_sft or is_opd else None
        for seqs in train_microbatches(batch_data, mini_bs):
            pack = make_train_pack(seqs)
            if engine.config.model.model_type == "phi4mm" and any(seq.logprobs for seq in seqs):
                # A real rollout may have used both sides of the LongRoPE cache boundary.
                pack["rollout_prompt_lengths"] = [
                    (
                        seq.prompt_len
                        if seq.prompt_len is not None
                        else next(
                            (i for i, flag in enumerate(pack["prompt_mask"][row].tolist()) if not flag), len(seq.tokens)
                        )
                    )
                    if seq.logprobs
                    else -1
                    for row, seq in enumerate(seqs)
                ]
            if getattr(self, "_dashboard_events_dir", None):
                pack["_dashboard_events_dir"] = self._dashboard_events_dir
                pack["_dashboard_owner_pid"] = os.getpid()
                pack["_dashboard_step"] = ctx.global_step
            pack["_loss_fn"] = loss_fn
            if getattr(loss_fn, "func", loss_fn) is grpo_loss_fn:
                pack["_score_only_response"] = True
            label_features = [seq.features.get("label_jev") if isinstance(seq.features, dict) else None for seq in seqs]
            if any(feature is not None for feature in label_features):
                if not all(feature is not None for feature in label_features):
                    raise ValueError("label questions cannot be mixed with other training rows")
                if engine.config.tp_size != 1:
                    raise ValueError("label JEV initially requires TP=1")
                pack.pop("features", None)
                pack["_label_questions"] = label_features
                modes = {bool(feature.get("bi_attn", False)) for feature in label_features}
                if len(modes) != 1:
                    raise ValueError("cannot mix causal and bidirectional label rows")
                pack["_bi_attn"] = modes.pop()
            packs.append(pack)
            if is_sft or is_opd:
                token_counts.append(sft_target_token_count(seqs))
        if is_sft:
            annotate_sft_token_mean_packs(
                packs,
                token_counts,
                gradient_accumulation_steps=gradient_accumulation_steps,
            )
        elif is_opd:
            annotate_opd_token_mean_packs(
                packs,
                token_counts,
                gradient_accumulation_steps=gradient_accumulation_steps,
            )
        if packs and "_label_questions" in packs[0]:
            group_size = len(packs) if gradient_accumulation_steps is None else max(1, int(gradient_accumulation_steps))
            for start in range(0, len(packs), group_size):
                group = packs[start : start + group_size]
                count = sum(len(pack["_label_questions"]) for pack in group)
                for pack in group:
                    pack["_label_weight"] = len(pack["_label_questions"]) * len(group) / count
        step_guard = self._policy_sync_lock if self._async_overlap else nullcontext()
        with step_guard:
            stats_list = engine.step(packs, gradient_accumulation_steps=gradient_accumulation_steps)
            if self._separate_rollout and any(bool(stats.stepped) for stats in stats_list):
                adapter_versions = [stats.adapter_version for stats in stats_list if stats.adapter_version is not None]
                self._train_policy_version = (
                    int(adapter_versions[-1]) if adapter_versions else self._train_policy_version + 1
                )
            policy_sync_metrics = self._pending_policy_sync_metrics
            self._pending_policy_sync_metrics = {}
        train_time_s = time.perf_counter() - train_start
        metric_rows: list[dict[str, float]] = []
        for stats in stats_list:
            losses.append(stats.loss)
            if stats.metrics:
                metric_rows.append({str(key): float(value) for key, value in stats.metrics.items()})
        metrics = reduce_microbatch_metrics(metric_rows)
        result = {"loss": sum(losses) / max(len(losses), 1)}
        if stats_list and stats_list[-1].adapter_version is not None:
            result["adapter_version"] = stats_list[-1].adapter_version
        result.update(metrics)
        for name in ("label_peak_allocated_bytes", "label_peak_reserved_bytes"):
            values = [row[name] for row in metric_rows if name in row]
            if values:
                result[name] = max(values)
        result.update(policy_sync_metrics)
        if self._step_e2e_start is not None:
            step_e2e_time_s = time.perf_counter() - self._step_e2e_start
            self._step_e2e_start = None
            logger.info(
                "time rollout=%.6f train=%.6f total=%.6f",
                self._step_rollout_time_s,
                train_time_s,
                step_e2e_time_s,
            )
            result["step_rollout_time_s"] = self._step_rollout_time_s
            result["step_train_time_s"] = train_time_s
            result["step_e2e_time_s"] = step_e2e_time_s
        return result

    def decision_parameters(self, ctx):
        from areno.engine.protocol import Op

        return self._require_train_engine().cluster.call(Op.DECISION_INFO)[0]

    def decision_scores(self, ctx, rows):
        from areno.engine.protocol import Op

        return self._require_train_engine().cluster.call(Op.SCORE_DECISIONS, rows)[0]

    def save_checkpoint(self, ctx: Context, path: str) -> str:
        engine = self._require_train_engine()
        return save_checkpoint(engine, path)

    def export_adapter(self, ctx: Context, path: str) -> str:
        del ctx
        return self._require_train_engine().export_adapter(path)

    def export_gguf(self, ctx: Context, output_dir: str, *, file_type: str = "f16") -> str:
        del ctx
        return self._require_train_engine().export_gguf(output_dir, file_type=file_type)

    def ensure_roles(self, ctx: Context, roles: dict[str, ModelRole]) -> None:
        engine = self._require_train_engine()
        engine.ensure_roles(roles)

    def score_logprobs(
        self,
        ctx: Context,
        role: str,
        token_rows: list[list[int]],
        *,
        features: list[dict | None] | None = None,
        routed_experts: list[object] | None = None,
        microbatch_size: int = 8,
    ) -> list[list[float]]:
        engine = self._require_train_engine()
        if features is not None and len(features) != len(token_rows):
            raise ValueError("features must have the same length as token_rows")
        if routed_experts is not None and len(routed_experts) != len(token_rows):
            raise ValueError("routed_experts must have the same length as token_rows")
        return engine.score_logprobs(
            role,
            token_rows,
            pad_token_id=pad_token_id(ctx),
            features=features,
            routed_experts=routed_experts,
            microbatch_size=microbatch_size,
        )

    def score_values(
        self, ctx: Context, role: str, token_rows: list[list[int]], *, features: list[dict | None] | None = None
    ) -> list[list[float]]:
        engine = self._require_train_engine()
        if features is not None and len(features) != len(token_rows):
            raise ValueError("features must have the same length as token_rows")
        return engine.score_values(role, token_rows, pad_token_id=pad_token_id(ctx), features=features)

    def score_rewards(
        self, ctx: Context, role: str, token_rows: list[list[int]], *, features: list[dict | None] | None = None
    ) -> list[float]:
        engine = self._require_train_engine()
        if features is not None and len(features) != len(token_rows):
            raise ValueError("features must have the same length as token_rows")
        return engine.score_rewards(role, token_rows, pad_token_id=pad_token_id(ctx), features=features)

    def train_values(
        self,
        ctx: Context,
        role: str,
        batch_data: list[TrainSequence],
        mini_bs: int,
        gradient_accumulation_steps: int | None = None,
        *,
        cliprange_value: float = 0.5,
        value_loss_coef: float = 0.5,
    ) -> dict[str, float]:
        engine = self._require_train_engine()
        # The critic shares the pack layout with the actor; we reuse the same
        # packer but drop the loss-function pointer (the engine has a dedicated
        # value loss path that takes (cliprange_value, value_loss_coef)).
        packs = []
        for start in range(0, len(batch_data), mini_bs):
            packs.append(make_train_pack(batch_data[start : start + mini_bs], include_routing_replay=False))
        return engine.train_values(
            role,
            packs,
            gradient_accumulation_steps=gradient_accumulation_steps,
            cliprange_value=cliprange_value,
            value_loss_coef=value_loss_coef,
        )

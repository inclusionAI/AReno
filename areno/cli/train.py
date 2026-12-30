"""Command-line entrypoint for SFT/DPO/GSPO/GRPO/PPO training.

The flow is:
    1. `train_command` collects Click options and builds either a
       `TrainerConfig` (sft/gspo/grpo), `DPOTrainerConfig`, or
       `PPOTrainerConfig`.
    2. The algorithm registry selects the default loss function and concrete
       trainer implementation for the requested algorithm.
    3. `run` constructs an `areno.api.Trainer` with the areno backend,
       loads the dataset (optionally through an explicit dataset loader
       function), and runs the trainer to completion.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import logging
import math
import os
import shutil
import textwrap
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import click

from areno.api.algorithms import get_algorithm
from areno.api.defaults import DEFAULT_METRICS_LOG_DIR, DEFAULT_MODEL_HUB
from areno.api.trainer_config import (
    DPOTrainerConfig,
    OPDTrainerConfig,
    PolicyTrainerConfig,
    PPOTrainerConfig,
    RolloutTrainerConfig,
    SFTTrainerConfig,
    TrainerConfig,
)
from areno.cli.model_refs import resolve_model_refs_for_config

if TYPE_CHECKING:
    from areno.engine.config import ModelConfig


def config_from_hf(model_path: str):
    """Load CUDA model config lazily while preserving the injectable CLI seam."""

    from areno.models.registry import config_from_hf as load_config

    return load_config(model_path)


def flash_attention_unsupported_gpu_reason(devices):
    """Resolve CUDA capability lazily so MLX-only imports do not require Torch."""

    from areno.engine.config import flash_attention_unsupported_gpu_reason as resolve_reason

    return resolve_reason(devices)


def flash_attention_unsupported_model_reason(model_config):
    """Resolve model attention support lazily so tests can replace the probe."""

    from areno.engine.config import flash_attention_unsupported_model_reason as resolve_reason

    return resolve_reason(model_config)


# Group `areno train --help` flags by user intent rather than as one flat wall.
# Each entry is (section title, option param names in display order). Every
# declared option must appear in exactly one group; the help renderer keeps any
# unlisted option (e.g. auto-added --help) under a trailing catch-all so the
# help output stays complete. Keep these titles in sync with the section
# headings in docs/cli/training.rst.
TRAIN_OPTION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Grouped by RL-loop phase: Basic (what to run + devices), Rollout
    # (generate + score completions), Train (consume rollouts + update
    # weights), then the produced artifacts (Checkpoint) and logs
    # (Observability). Flags within Train are ordered by sub-area
    # (batching/memory -> optimizer -> reference/critic models -> loss).
    (
        "Basic",
        (
            "algo",
            "sgl_jev",
            "dense_reward_weight",
            "bi_attn",
            "backend",
            "ckpt",
            "base_model_name_or_path",
            "dataset_path",
            "model_hub",
            "dataset_loader_fn",
            "validation_dataset_path",
            "validation_dataset_loader_fn",
            "eval_interval",
            "eval_batches",
            "eval_before_step",
            "shuffle",
            "seed",
            "tune_params",
            "mem_frac",
            "tune_max_samples",
            "smoke_infer",
            "smoke_train",
            "epochs",
            "max_steps",
            "world_size",
            "tp_size",
            "sequence_parallel",
            "train_devices",
        ),
    ),
    (
        "Rollout",
        (
            "batch_size",
            "rollout_tp_size",
            "rollout_devices",
            "policy_sync_bucket_mb",
            "n_samples",
            "max_running_prompts",
            "max_prompt_tokens",
            "max_new_tokens",
            "max_context_len",
            "temperature",
            "top_k",
            "top_p",
            "greedy",
            "eager_decode",
            "rollout_routing_replay",
            "speculative_draft_tokens",
            "drop_rollout_state",
            "attn_backend",
            "disable_thinking",
            "agent_fn",
            "train_tool_results",
            "reward_fn_path",
            "reward_ckpt",
        ),
    ),
    (
        "Train",
        (
            "mini_bs",
            "score_micro_bs",
            "gradient_accumulation_steps",
            "activation_checkpointing",
            "recompute_modules",
            "recompute_layers",
            "sft_output_recompute",
            "mlx_compile_train_step",
            "mtp_loss_scale",
            "lora_rank",
            "q4",
            "qlora",
            "lora_alpha",
            "lora_dropout",
            "lora_target_modules",
            "lora_adapter_path",
            "lora_fa",
            "lora_fa_grad_correction",
            "reference_mode",
            "lr",
            "head_lr",
            "min_lr",
            "lr_decay_steps",
            "lr_decay_style",
            "adam_beta1",
            "adam_beta2",
            "adam_bias_correction",
            "adam_8bit",
            "adam_4bit",
            "galore_rank",
            "galore_update_proj_gap",
            "galore_scale",
            "optimizer_state_offload",
            "optimizer_state_offload_dir",
            "optimizer_state_offload_batch_size",
            "unfreeze_multimodal_tower",
            "unfreeze_multimodal_projector",
            "multimodal_tower_lr",
            "multimodal_tower_min_lr",
            "multimodal_tower_lr_decay_steps",
            "multimodal_tower_lr_decay_style",
            "multimodal_projector_lr",
            "multimodal_projector_min_lr",
            "multimodal_projector_lr_decay_steps",
            "multimodal_projector_lr_decay_style",
            "weight_decay",
            "grad_clip_norm",
            "clip_gradients",
            "ref_ckpt",
            "critic_ckpt",
            "critic_lr",
            "critic_warmup_steps",
            "gspo_clip_eps",
            "grpo_clip_eps",
            "dpo_beta",
            "use_kl_loss",
            "kl_loss_coef",
            "kl_loss_type",
            "clip_eps",
            "clip_ratio_c",
            "value_clip_eps",
            "value_loss_coef",
            "gamma",
            "lam",
            "teacher_ckpt",
            "opd_coef",
            "opd_loss_type",
            "opd_clip",
            "opd_teacher_micro_bs",
        ),
    ),
    ("Checkpoint", ("save_path", "save_interval", "export_gguf_path", "gguf_file_type")),
    ("Observability", ("metrics_log_dir",)),
)


class GroupedOptionsCommand(click.Command):
    """A Click command that renders --help options under intent-based sections."""

    def __init__(self, *args, option_groups: tuple[tuple[str, tuple[str, ...]], ...] = (), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.option_groups = option_groups

    def format_options(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        params = self.get_params(ctx)
        params_by_name = {param.name: param for param in params}
        grouped_names: set[str] = set()
        for title, names in self.option_groups:
            records = []
            for name in names:
                param = params_by_name.get(name)
                if param is None:
                    continue
                record = param.get_help_record(ctx)
                if record is not None:
                    records.append(record)
                    grouped_names.add(name)
            if records:
                with formatter.section(title):
                    formatter.write_dl(records)
        # Keep help complete: any option not placed in a group (notably the
        # auto-added --help) is still shown under a trailing catch-all.
        leftover = [
            record
            for param in params
            if param.name not in grouped_names and (record := param.get_help_record(ctx)) is not None
        ]
        if leftover:
            with formatter.section("Other options"):
                formatter.write_dl(leftover)


def _trainer_config_from_options(**options) -> TrainerConfig:
    """Build a typed trainer config from Click option values."""

    args = SimpleNamespace(**options)
    if getattr(args, "sgl_jev", False):
        if args.algo not in {"gspo", "jev", "label_jev"}:
            raise click.UsageError("--sgl-jev cannot be combined with another training algorithm")
        args.algo = "label_jev"
    if getattr(args, "bi_attn", None) is not None and args.algo not in {"label_jev", "sgl-jev-dense", "rlcd"}:
        raise click.UsageError("--bi-attn requires a label JEV algorithm (label_jev, sgl-jev-dense, or rlcd)")
    if getattr(args, "dense_reward_weight", None) is not None and args.algo != "sgl-jev-dense":
        raise click.UsageError("--dense-reward-weight requires --algo sgl-jev-dense")
    backend = getattr(args, "backend", None)
    if backend is None:
        from areno.api.config import default_backend_type

        backend = default_backend_type().value
    args.backend = backend.lower()
    if args.algo == "rlcd" and args.backend != "cuda":
        raise click.UsageError("--algo rlcd currently requires CUDA")
    args.max_steps = getattr(args, "max_steps", None)
    args.head_lr = getattr(args, "head_lr", None)
    args.export_gguf_path = getattr(args, "export_gguf_path", None)
    args.gguf_file_type = getattr(args, "gguf_file_type", "f16")
    args.score_micro_bs = getattr(args, "score_micro_bs", 8)
    args.model_hub = getattr(args, "model_hub", DEFAULT_MODEL_HUB)
    args.base_model_name_or_path = getattr(args, "base_model_name_or_path", None)
    args.train_devices = getattr(args, "train_devices", None)
    args.sequence_parallel = getattr(args, "sequence_parallel", None)
    args.rollout_tp_size = getattr(args, "rollout_tp_size", None)
    args.rollout_devices = getattr(args, "rollout_devices", None)
    args.policy_sync_bucket_mb = getattr(args, "policy_sync_bucket_mb", 64)
    args.adam_4bit = getattr(args, "adam_4bit", False)
    args.galore_rank = getattr(args, "galore_rank", None)
    args.galore_update_proj_gap = getattr(args, "galore_update_proj_gap", 200)
    args.galore_scale = getattr(args, "galore_scale", 1.0)
    args.optimizer_state_offload = getattr(args, "optimizer_state_offload", "none")
    args.optimizer_state_offload_dir = getattr(args, "optimizer_state_offload_dir", None)
    args.optimizer_state_offload_batch_size = getattr(args, "optimizer_state_offload_batch_size", 1)
    args.unfreeze_multimodal_tower = getattr(args, "unfreeze_multimodal_tower", False)
    args.unfreeze_multimodal_projector = getattr(args, "unfreeze_multimodal_projector", False)
    args.multimodal_tower_lr = getattr(args, "multimodal_tower_lr", None)
    args.multimodal_tower_min_lr = getattr(args, "multimodal_tower_min_lr", None)
    args.multimodal_tower_lr_decay_steps = getattr(args, "multimodal_tower_lr_decay_steps", None)
    args.multimodal_tower_lr_decay_style = getattr(args, "multimodal_tower_lr_decay_style", None)
    args.multimodal_projector_lr = getattr(args, "multimodal_projector_lr", None)
    args.multimodal_projector_min_lr = getattr(args, "multimodal_projector_min_lr", None)
    args.multimodal_projector_lr_decay_steps = getattr(args, "multimodal_projector_lr_decay_steps", None)
    args.multimodal_projector_lr_decay_style = getattr(args, "multimodal_projector_lr_decay_style", None)
    args.reference_mode = getattr(args, "reference_mode", "independent")
    args.teacher_ckpt = getattr(args, "teacher_ckpt", None)
    args.opd_coef = getattr(args, "opd_coef", 1.0)
    args.opd_loss_type = getattr(args, "opd_loss_type", "pg")
    args.opd_clip = getattr(args, "opd_clip", 5.0)
    args.opd_teacher_micro_bs = getattr(args, "opd_teacher_micro_bs", None)
    args.lora = _lora_config_from_options(args)
    if args.lora is not None and args.lora.dropout != 0.0 and args.backend != "mlx":
        raise click.UsageError("nonzero --lora-dropout currently requires --backend mlx")
    if not getattr(args, "adam_bias_correction", True) and args.backend != "mlx":
        raise click.UsageError("--no-adam-bias-correction currently requires --backend mlx")
    if not getattr(args, "mlx_compile_train_step", True) and args.backend != "mlx":
        raise click.UsageError("--no-mlx-compile-train-step requires --backend mlx")
    if not getattr(args, "clip_gradients", True) and args.backend != "mlx":
        raise click.UsageError("--no-grad-clip currently requires --backend mlx")
    seed = getattr(args, "seed", None)
    if seed is not None and not 0 <= seed < 2**32:
        raise click.UsageError("--seed must be in [0, 2**32)")
    if args.backend == "mlx":
        if args.train_devices is not None or args.rollout_devices is not None or args.rollout_tp_size is not None:
            raise click.UsageError("MLX does not use CUDA device or rollout TP options")
        if args.tp_size not in {1, 4} or args.world_size not in {1, 8}:
            raise click.UsageError("MLX currently supports only one process and one device")
        args.tp_size = 1
        args.world_size = 1
        args.train_devices = None
        args.rollout_devices = None
    else:
        args.train_devices = _parse_cuda_devices(getattr(args, "train_devices", None), "--train-devices")
        args.rollout_devices = _parse_cuda_devices(getattr(args, "rollout_devices", None), "--rollout-devices")
    if args.rollout_tp_size is not None and args.rollout_tp_size <= 0:
        raise click.UsageError("--rollout-tp-size must be positive")
    if args.backend != "mlx" and args.train_devices is not None:
        args.world_size = len(args.train_devices)
    elif args.backend != "mlx":
        args.train_devices = list(range(args.world_size))
    if args.rollout_devices is None and args.rollout_tp_size is not None:
        args.rollout_devices = list(args.train_devices)
    args.rollout_tp_size = getattr(args, "rollout_tp_size", None)
    args.policy_sync_bucket_mb = getattr(args, "policy_sync_bucket_mb", 64)
    smoke_infer = bool(getattr(args, "smoke_infer", False))
    smoke_train = bool(getattr(args, "smoke_train", False))
    if smoke_infer or smoke_train:
        args.dataset_path = args.dataset_path or "__smoke__"
    # Required-argument checks live here so offline trainers can omit reward
    # inputs while RL algorithms still require a reward function or model.
    if args.ckpt is None:
        raise click.UsageError("--ckpt is required")
    if args.dataset_path is None:
        raise click.UsageError("--dataset-path is required")
    if args.model_hub not in {"hf", "modelscope"}:
        raise click.UsageError("--model-hub must be one of: hf, modelscope")
    algorithm = _algorithm_for_cli(args.algo)
    validation_path = getattr(args, "validation_dataset_path", None)
    validation_loader = getattr(args, "validation_dataset_loader_fn", None)
    if algorithm.name != "sft" and (
        validation_path
        or validation_loader
        or getattr(args, "shuffle", False)
        or getattr(args, "eval_before_step", False)
        or getattr(args, "eval_interval", 50) != 50
        or getattr(args, "eval_batches", None) is not None
    ):
        raise click.UsageError("validation datasets and --shuffle currently require --algo sft")
    if validation_loader and not validation_path:
        raise click.UsageError("--validation-dataset-loader-fn requires --validation-dataset-path")
    if getattr(args, "eval_interval", 50) < 1:
        raise click.UsageError("--eval-interval must be positive")
    if getattr(args, "eval_batches", None) is not None and args.eval_batches < 1:
        raise click.UsageError("--eval-batches must be positive")
    if getattr(args, "eval_before_step", False) and not validation_path:
        raise click.UsageError("--eval-before-step requires --validation-dataset-path")
    if algorithm.name == "sft" and args.dataset_loader_fn is None:
        raise click.UsageError("--dataset-loader-fn is required for --algo sft")
    tune_params = bool(getattr(args, "tune_params", False))
    mem_frac = float(getattr(args, "mem_frac", 0.9))
    tune_max_samples = int(getattr(args, "tune_max_samples", 256))
    if smoke_infer and smoke_train:
        raise click.UsageError("--smoke-infer and --smoke-train are mutually exclusive")
    if tune_params and not algorithm.requires_rollout:
        raise click.UsageError("--tune-params currently supports rollout-based algorithms")
    if smoke_infer and not algorithm.requires_rollout:
        raise click.UsageError("--smoke-infer currently supports rollout-based algorithms")
    if mem_frac <= 0 or mem_frac > 1:
        raise click.UsageError("--mem-frac must be in (0, 1]")
    if tune_max_samples <= 0:
        raise click.UsageError("--tune-max-samples must be positive")
    if (
        algorithm.requires_rollout
        and algorithm.requires_reward
        and not (smoke_infer or smoke_train)
        and args.reward_fn_path is None
        and args.reward_ckpt is None
    ):
        raise click.UsageError("--reward-fn-path or --reward-ckpt is required")
    if args.save_interval <= 0:
        raise click.UsageError("--save-interval must be positive")
    if args.gguf_file_type not in {"f16", "q8_0"}:
        raise click.UsageError("--gguf-file-type must be one of: f16, q8_0")
    if args.export_gguf_path is not None:
        if args.backend != "cuda":
            raise click.UsageError("--export-gguf requires --backend cuda")
        if args.lora is not None and args.lora.qlora:
            raise click.UsageError("--export-gguf does not support packed QLoRA bases")
        if smoke_infer or smoke_train:
            raise click.UsageError("--export-gguf cannot be combined with --smoke-infer or --smoke-train")
        if Path(args.export_gguf_path).exists():
            raise click.UsageError("--export-gguf must point to a new output directory")
        if args.save_path is not None and Path(args.export_gguf_path).resolve() == Path(args.save_path).resolve():
            raise click.UsageError("--export-gguf must use a different directory from --save-path")
    if args.head_lr is not None:
        if algorithm.name != "jev":
            raise click.UsageError("--head-lr requires --algo jev")
        if not math.isfinite(args.head_lr) or args.head_lr <= 0:
            raise click.UsageError("--head-lr must be finite and positive")
    if args.epochs <= 0:
        raise click.UsageError("--epochs must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        raise click.UsageError("--max-steps must be positive")
    if args.tp_size <= 0:
        raise click.UsageError("--tp-size must be positive")
    if args.world_size <= 0:
        raise click.UsageError("--world-size must be positive")
    if args.world_size % args.tp_size != 0:
        raise click.UsageError("--world-size must be divisible by --tp-size")
    if getattr(args, "rollout_routing_replay", False) and (args.backend != "cuda" or not algorithm.requires_rollout):
        raise click.UsageError("--rollout-routing-replay requires a CUDA rollout-based algorithm")
    has_rollout_topology = args.rollout_devices is not None or args.rollout_tp_size is not None
    if has_rollout_topology and not algorithm.requires_rollout:
        raise click.UsageError("independent rollout devices are only valid for rollout-based algorithms")
    if args.rollout_devices is not None:
        rollout_tp_size = args.tp_size if args.rollout_tp_size is None else args.rollout_tp_size
        if len(args.rollout_devices) % rollout_tp_size != 0:
            raise click.UsageError("--rollout-devices count must be divisible by --rollout-tp-size")
    if args.policy_sync_bucket_mb <= 0:
        raise click.UsageError("--policy-sync-bucket-mb must be positive")
    if args.batch_size <= 0:
        raise click.UsageError("--batch-size must be positive")
    if algorithm.requires_rollout and args.n_samples <= 0:
        raise click.UsageError("--n-samples must be positive")
    if args.mini_bs <= 0:
        raise click.UsageError("--mini-bs must be positive")
    if args.score_micro_bs <= 0:
        raise click.UsageError("--score-micro-bs must be positive")
    if args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps <= 0:
        raise click.UsageError("--gradient-accumulation-steps must be positive")
    if args.max_prompt_tokens <= 0:
        raise click.UsageError("--max-prompt-tokens must be positive")
    if args.max_new_tokens <= 0:
        raise click.UsageError("--max-new-tokens must be positive")
    if args.max_context_len is not None and args.max_context_len <= 0:
        raise click.UsageError("--max-context-len must be positive")
    if algorithm.requires_rollout and args.max_running_prompts is not None and args.max_running_prompts <= 0:
        raise click.UsageError("--max-running-prompts must be positive")
    _require_positive_float(args.lr, "--lr")
    if args.multimodal_tower_lr is not None:
        _require_positive_float(args.multimodal_tower_lr, "--mm-tower-lr")
        if not args.unfreeze_multimodal_tower:
            raise click.UsageError("--mm-tower-lr requires --unfreeze-mm-tower")
    if args.multimodal_projector_lr is not None:
        _require_positive_float(args.multimodal_projector_lr, "--mm-projector-lr")
        if not args.unfreeze_multimodal_projector:
            raise click.UsageError("--mm-projector-lr requires --unfreeze-mm-projector")
    for group in ("tower", "projector"):
        enabled = getattr(args, f"unfreeze_multimodal_{group}")
        min_lr = getattr(args, f"multimodal_{group}_min_lr")
        decay_steps = getattr(args, f"multimodal_{group}_lr_decay_steps")
        decay_style = getattr(args, f"multimodal_{group}_lr_decay_style")
        if min_lr is not None and min_lr < 0:
            raise click.UsageError(f"--mm-{group}-min-lr must be non-negative")
        if decay_steps is not None and decay_steps <= 0:
            raise click.UsageError(f"--mm-{group}-lr-steps must be positive")
        if any(value is not None for value in (min_lr, decay_steps, decay_style)) and not enabled:
            raise click.UsageError(f"multimodal {group} LR options require --unfreeze-mm-{group}")
    if args.min_lr < 0:
        raise click.UsageError("--min-lr must be non-negative")
    if args.lr_decay_steps <= 0:
        raise click.UsageError("--lr-decay-steps must be positive")
    _require_positive_float(args.adam_beta1, "--adam-beta1")
    _require_positive_float(args.adam_beta2, "--adam-beta2")
    if args.weight_decay < 0:
        raise click.UsageError("--weight-decay must be non-negative")
    _require_positive_float(args.grad_clip_norm, "--grad-clip-norm")
    if args.galore_rank is not None:
        _validate_galore_options(args)
    if algorithm.requires_rollout:
        _require_positive_float(args.temperature, "--temperature")
        _require_positive_float(args.top_p, "--top-p")
    if algorithm.name == "gspo":
        _require_positive_float(args.gspo_clip_eps, "--gspo-clip-eps")
    if algorithm.name == "grpo":
        _require_positive_float(args.grpo_clip_eps, "--grpo-clip-eps")
    if algorithm.name == "dpo":
        _require_positive_float(args.dpo_beta, "--dpo-beta")
    if algorithm.name == "ppo":
        _require_positive_float(args.critic_lr, "--critic-lr")
        _require_positive_float(args.kl_loss_coef, "--kl-loss-coef")
        _require_positive_float(args.clip_eps, "--clip-eps")
        _require_positive_float(args.clip_ratio_c, "--clip-ratio-c")
        _require_positive_float(args.value_clip_eps, "--value-clip-eps")
        _require_positive_float(args.value_loss_coef, "--value-loss-coef")
        _require_positive_float(args.gamma, "--gamma")
        _require_positive_float(args.lam, "--lam")
    if args.critic_warmup_steps < 0:
        raise click.UsageError("--critic-warmup-steps must be non-negative")
    if algorithm.name == "opd":
        if not getattr(args, "teacher_ckpt", None) or not str(args.teacher_ckpt).strip():
            raise click.UsageError("--teacher-ckpt is required for --algo opd")
        _require_positive_float(args.opd_coef, "--opd-coef")
        _require_positive_float(args.opd_clip, "--opd-clip")
        if args.opd_loss_type not in {"pg", "k3"}:
            raise click.UsageError("--opd-loss-type must be pg or k3")
        if getattr(args, "opd_teacher_micro_bs", None) is not None and args.opd_teacher_micro_bs < 1:
            raise click.UsageError("--opd-teacher-micro-bs must be positive")
    _preflight_task_hooks(args, algorithm)
    try:
        config = _trainer_config_from_args(args)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    bits = 4 if getattr(args, "q4", False) else None
    if bits is not None:
        from areno.api.backend.mlx.quantization import validate_quantization

        if args.backend != "mlx":
            raise click.UsageError("--q4 requires --backend mlx")
        validate_quantization(bits, 64)
    config.mlx_quantize_bits = bits
    config.mlx_quantize_group_size = 64
    return config


def _validate_galore_options(args) -> None:
    """Reject GaLore settings outside its single-GPU full-parameter scope."""

    if args.galore_rank <= 0:
        raise click.UsageError("--galore-rank must be positive")
    if args.galore_update_proj_gap <= 0:
        raise click.UsageError("--galore-update-proj-gap must be positive")
    _require_positive_float(args.galore_scale, "--galore-scale")
    if args.adam_8bit or args.adam_4bit:
        raise click.UsageError("--galore-rank cannot be combined with --adam-8bit or --adam-4bit")
    if args.backend != "cuda":
        raise click.UsageError("--galore-rank requires --backend cuda")
    if args.lora is not None:
        raise click.UsageError("--galore-rank trains full parameters and cannot be combined with LoRA")
    if args.world_size != 1 or args.tp_size != 1:
        raise click.UsageError("--galore-rank supports single-GPU training only (--world-size 1 --tp-size 1)")
    if args.optimizer_state_offload == "disk":
        raise click.UsageError("--galore-rank supports --optimizer-state-offload none or cpu")


def _require_positive_float(value: float, option_name: str) -> None:
    if value <= 0:
        raise click.UsageError(f"{option_name} must be positive")


def _lora_config_from_options(args):
    rank = getattr(args, "lora_rank", None)
    adapter_path = getattr(args, "lora_adapter_path", None)
    if rank is None and adapter_path is None and not getattr(args, "qlora", False):
        return None
    from areno.adapters import LoraConfig

    targets = tuple(item.strip() for item in args.lora_target_modules.split(",") if item.strip())
    try:
        return LoraConfig(
            rank=8 if rank is None else rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=targets,
            adapter_path=adapter_path,
            qlora=getattr(args, "qlora", False),
            lora_fa=getattr(args, "lora_fa", False),
            lora_fa_grad_correction=getattr(args, "lora_fa_grad_correction", False),
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def _lora_fa_summary(lora) -> str:
    if lora is None:
        return "n/a"
    if not lora.lora_fa:
        return "no"
    return "yes (grad correction)" if lora.lora_fa_grad_correction else "yes"


def _parse_cuda_devices(value: str | None, option_name: str) -> list[int] | None:
    """Parse CUDA indices and inclusive ranges such as ``0..3,8``."""

    if value is None:
        return None
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise click.UsageError(f"{option_name} must be a comma-separated list of CUDA indices or ranges")
    devices = []
    try:
        for part in parts:
            if ".." not in part:
                devices.append(int(part))
                continue
            endpoints = part.split("..")
            if len(endpoints) != 2 or not all(endpoints):
                raise ValueError
            start, end = (int(endpoint) for endpoint in endpoints)
            if start > end:
                raise click.UsageError(f"{option_name} range start must not exceed range end: {part}")
            devices.extend(range(start, end + 1))
    except ValueError as exc:
        raise click.UsageError(f"{option_name} must contain only integer CUDA indices or ranges") from exc
    if any(device < 0 for device in devices):
        raise click.UsageError(f"{option_name} must not contain negative CUDA device indices")
    if len(devices) != len(set(devices)):
        raise click.UsageError(f"{option_name} must not contain duplicate CUDA device indices")
    return devices


def _format_training_config_summary(
    config: TrainerConfig,
    *,
    reward_ckpt: str | None = None,
    model_config: ModelConfig | None = None,
    color: bool = False,
) -> str:
    """Return a concise user-facing summary of the resolved train config."""

    algorithm = get_algorithm(config.algo)
    attn_backend, attn_warning = _resolved_attn_backend_for_summary(config, model_config=model_config)
    sections = [
        (
            "Algorithm",
            [
                ("name", algorithm.name),
                ("default_loss", _callable_name(algorithm.default_loss_fn)),
                ("requires_rollout", _format_bool(algorithm.requires_rollout)),
            ],
        ),
        (
            "Inputs",
            [
                ("ckpt", config.ckpt),
                ("dataset_path", config.dataset_path),
                ("model_hub", config.model_hub),
                ("dataset_loader", _format_optional(config.dataset_loader_fn)),
                (
                    "reward_fn",
                    _format_optional(config.reward_fn_path) if isinstance(config, PolicyTrainerConfig) else "n/a",
                ),
                ("reward_ckpt", _format_optional(_reward_ckpt_for_summary(config, reward_ckpt))),
                ("agent_fn", _format_optional(config.agent_fn)),
            ],
        ),
        (
            "Runtime",
            [
                ("world_size", str(config.world_size)),
                ("tp_size", str(config.tp_size)),
                ("dp_size", _resolved_dp_size_for_summary(config)),
                (
                    "devices",
                    (
                        "Apple Metal"
                        if config.backend == "mlx"
                        else (
                            ",".join(str(device) for device in config.train_devices)
                            if config.train_devices is not None
                            else f"0..{config.world_size - 1}"
                        )
                    ),
                ),
                ("attn_backend", attn_backend),
                (
                    "thinking",
                    _format_optional(config.chat_template_enable_thinking, default="tokenizer default"),
                ),
            ],
        ),
        ("Rollout", _rollout_summary_rows(config)),
        (
            "Training",
            [
                ("max_steps", _format_optional(config.max_steps)),
                ("sequence_parallel", _sequence_parallel_for_summary(config, model_config)),
                ("activation_checkpointing", _format_bool(config.activation_checkpointing)),
                ("recompute_modules", _format_optional(config.recompute_modules, default="all (legacy)")),
                ("recompute_layers", _format_optional(config.recompute_layers, default="all")),
                ("sft_output_recompute", _format_optional(config.sft_output_recompute, default="existing schedule")),
                ("mini_bs", str(config.mini_bs)),
                ("score_micro_bs", str(config.score_micro_bs)),
                ("seed", _format_optional(config.seed)),
                ("mlx_compile_train_step", _format_bool(config.mlx_compile_train_step)),
                ("gradient_accumulation_steps", _format_optional(config.gradient_accumulation_steps, default="auto")),
                ("qlora", "yes" if config.lora is not None and config.lora.qlora else "no"),
                ("lora_rank", str(config.lora.rank) if config.lora is not None else "disabled"),
                ("lora_alpha", str(config.lora.alpha) if config.lora is not None else "n/a"),
                ("lora_dropout", str(config.lora.dropout) if config.lora is not None else "n/a"),
                ("lora_fa", _lora_fa_summary(config.lora)),
                (
                    "lora_target_modules",
                    ",".join(config.lora.target_modules) if config.lora is not None else "n/a",
                ),
                (
                    "lora_adapter_path",
                    _format_optional(config.lora.adapter_path) if config.lora is not None else "n/a",
                ),
                (
                    "optimizer",
                    (
                        f"lr={config.optimizer_lr}, min_lr={config.optimizer_min_lr}, "
                        f"decay={config.lr_decay_style}/{config.lr_decay_steps}, "
                        f"betas=({config.optimizer_beta1}, {config.optimizer_beta2}), "
                        f"weight_decay={config.weight_decay}, adam_8bit={_format_bool(config.adam_8bit)}, "
                        f"adam_4bit={_format_bool(config.adam_4bit)}, "
                        f"bias_correction={_format_bool(config.adam_bias_correction)}"
                    ),
                ),
                *([("head_lr", str(config.head_lr))] if config.algo == "jev" else []),
                (
                    "galore",
                    (
                        "disabled"
                        if config.galore_rank is None
                        else (
                            f"rank={config.galore_rank}, update_proj_gap={config.galore_update_proj_gap}, "
                            f"scale={config.galore_scale}"
                        )
                    ),
                ),
                ("optimizer_state_offload", str(config.optimizer_state_offload)),
                ("optimizer_state_offload_dir", _format_optional(config.optimizer_state_offload_dir)),
                ("optimizer_state_offload_batch_size", str(config.optimizer_state_offload_batch_size)),
                ("grad_clip_norm", str(config.grad_clip_norm)),
                ("clip_gradients", _format_bool(config.clip_gradients)),
                ("validation_dataset", _format_optional(getattr(config, "validation_dataset_path", None))),
                ("eval_interval", str(getattr(config, "eval_interval", "disabled"))),
                ("eval_batches", _format_optional(getattr(config, "eval_batches", None), default="all")),
                ("eval_before_step", _format_bool(getattr(config, "eval_before_step", False))),
                ("shuffle", _format_bool(getattr(config, "shuffle", False))),
            ],
        ),
        (
            "Outputs",
            [
                ("save_path", _format_optional(config.save_path)),
                ("save_interval", str(config.save_interval)),
                ("export_gguf", _format_optional(config.export_gguf_path)),
                ("gguf_file_type", config.gguf_file_type if config.export_gguf_path is not None else "disabled"),
                ("metrics_log_dir", _format_optional(config.metrics_log_dir)),
            ],
        ),
    ]
    lines = [_style("AReno training config", fg="bright_white", bold=True, color=color)]
    if attn_warning is not None:
        lines.append(_style("WARNING", fg="yellow", bold=True, color=color) + f": {attn_warning}")
    for section, rows in sections:
        lines.extend(_format_summary_section(section, rows, color=color))
    if config.save_path is None:
        lines.append(
            _style("WARNING", fg="yellow", bold=True, color=color)
            + ": no checkpoint output path configured (--save-path); checkpoints will not be saved."
        )
    return "\n".join(lines)


def _print_training_config_summary(
    config: TrainerConfig, *, reward_ckpt: str | None = None, model_config: ModelConfig | None = None
) -> None:
    click.echo(
        _format_training_config_summary(config, reward_ckpt=reward_ckpt, model_config=model_config, color=True),
        color=True,
    )


def _print_auto_tune_summary(result) -> None:
    measurement = result.measurement
    if measurement is None:
        return
    candidate = measurement.candidate
    click.echo(
        _style("AReno parameter tune selected", fg="bright_green", bold=True, color=True)
        + (
            f": tp_size={candidate.tp_size}, batch_size={candidate.batch_size}, n_samples={candidate.n_samples}, "
            f"mini_bs={candidate.mini_bs}, max_running_prompts={candidate.max_running_prompts}, "
            f"adam_8bit={candidate.adam_8bit}, drop_rollout_state={not candidate.keep_rollout_state}, "
            f"peak_mem_frac={measurement.peak_mem_frac:.4f}"
        ),
        color=True,
    )


def _print_smoke_summary(stage: str, measurement) -> None:
    candidate = measurement.candidate
    status = "ok" if measurement.ok else "failed"
    message = _style(
        f"AReno smoke {stage} {status}", fg="bright_green" if measurement.ok else "red", bold=True, color=True
    ) + (
        f": tp_size={candidate.tp_size}, batch_size={candidate.batch_size}, n_samples={candidate.n_samples}, "
        f"mini_bs={candidate.mini_bs}, max_running_prompts={candidate.max_running_prompts}, "
        f"adam_8bit={candidate.adam_8bit}, drop_rollout_state={not candidate.keep_rollout_state}, "
        f"peak_mem_frac={measurement.peak_mem_frac:.4f}"
    )
    if measurement.error:
        message += f", error={measurement.error}"
    click.echo(message, color=True)


def _format_summary_section(section: str, rows: list[tuple[str, str]], *, color: bool) -> list[str]:
    field_width = max([len("Field"), *(len(field) for field, _ in rows)])
    terminal_width = shutil.get_terminal_size(fallback=(100, 24)).columns
    value_width = max(20, terminal_width - field_width - 4)
    label = _style(section, fg="bright_blue", bold=True, color=color)
    rule = _style("-" * len(section), fg="bright_black", color=color)
    lines = ["", label, rule]
    for field, value in rows:
        wrapped = textwrap.wrap(value, width=value_width, break_long_words=True, break_on_hyphens=False) or [""]
        lines.append("  " + _style(field.ljust(field_width), fg="bright_black", color=color) + "  " + wrapped[0])
        padding = "  " + " " * field_width + "  "
        lines.extend(padding + line for line in wrapped[1:])
    return lines


def _rollout_summary_rows(config: TrainerConfig) -> list[tuple[str, str]]:
    base = [
        ("batch_size", str(config.batch_size)),
        ("max_prompt_tokens", str(config.max_prompt_tokens)),
        ("max_new_tokens", str(config.max_new_tokens)),
        ("max_context_len", _format_optional(config.max_context_len, default="model limit")),
    ]
    if not isinstance(config, RolloutTrainerConfig):
        return [
            *base,
            ("n_samples", "n/a"),
            ("max_running_prompts", "n/a"),
            ("sampling", "n/a"),
        ]
    return [
        *base,
        (
            "topology",
            (
                "shared with train engine"
                if config.rollout_devices is None
                else (
                    f"world={len(config.rollout_devices)}, "
                    f"tp={config.rollout_tp_size or config.tp_size}, "
                    f"dp={len(config.rollout_devices) // (config.rollout_tp_size or config.tp_size)}, "
                    f"devices={','.join(str(device) for device in config.rollout_devices)}"
                )
            ),
        ),
        (
            "policy_sync",
            (
                "shared weights"
                if config.rollout_devices is None
                else f"NCCL direct, lazy, bucket={config.policy_sync_bucket_mb} MiB"
            ),
        ),
        ("n_samples", str(config.n_samples)),
        ("max_running_prompts", str(config.resolved_max_running_prompts())),
        (
            "sampling",
            (
                f"greedy={_format_bool(config.greedy)}, "
                f"temperature={config.temperature}, top_k={config.top_k}, top_p={config.top_p}"
            ),
        ),
    ]


def _reward_ckpt_for_summary(config: TrainerConfig, reward_ckpt: str | None) -> str | None:
    if isinstance(config, PPOTrainerConfig):
        return config.reward_ckpt
    return reward_ckpt


def _resolved_attn_backend_for_summary(
    config: TrainerConfig, *, model_config: ModelConfig | None = None
) -> tuple[str, str | None]:
    if config.backend == "npu":
        return "native", None
    if config.backend == "mlx":
        return "mlx", None
    if config.attn_backend != "flash":
        return config.attn_backend, None
    reasons = [
        reason
        for reason in (
            flash_attention_unsupported_gpu_reason(list(range(config.world_size))),
            flash_attention_unsupported_model_reason(model_config) if model_config is not None else None,
        )
        if reason is not None
    ]
    if not reasons:
        return config.attn_backend, None
    reason = "; ".join(reasons)
    backend = f"native (auto fallback from flash: {reason})"
    warning = (
        f"flash-attn does not support the detected runtime configuration ({reason}); "
        "AReno will use attn_backend='native'. Native attention is a compatibility path and may be slower."
    )
    return backend, warning


def _model_config_for_summary(config: TrainerConfig) -> ModelConfig | None:
    if config.backend == "mlx":
        return None
    if not Path(config.ckpt).exists():
        return None
    try:
        return config_from_hf(config.ckpt)
    except Exception:
        return None


def _callable_name(fn) -> str:
    return getattr(fn, "__name__", type(fn).__name__)


def _resolved_dp_size_for_summary(config: TrainerConfig) -> str:
    return str(config.world_size // config.tp_size) if config.tp_size else "n/a"


def _sequence_parallel_for_summary(config: TrainerConfig, model_config: ModelConfig | None) -> str:
    if config.sequence_parallel is not None:
        requested = bool(config.sequence_parallel)
        source = "CLI"
    elif model_config is not None:
        requested = bool(model_config.sequence_parallel)
        source = "model config"
    else:
        return "model config (resolved at load)"
    enabled = requested and config.tp_size > 1
    suffix = source if config.tp_size > 1 else f"{source}; disabled for TP1"
    return f"{_format_bool(enabled)} ({suffix})"


def _format_bool(value: bool) -> str:
    return "yes" if value else "no"


def _format_optional(value, *, default: str = "none") -> str:
    return str(value) if value is not None else default


def _style(text: str, *, color: bool, fg: str | None = None, bold: bool = False) -> str:
    return click.style(text, fg=fg, bold=bold) if color else text


def _preflight_task_hooks(args, algorithm) -> None:
    """Validate user task hook files before backend/model initialization."""

    for option, spec_text in (
        ("--dataset-loader-fn", args.dataset_loader_fn),
        ("--validation-dataset-loader-fn", getattr(args, "validation_dataset_loader_fn", None)),
    ):
        if spec_text is None:
            continue
        try:
            loader_path, fn_name = _split_loader_fn_spec(spec_text)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        _validate_python_callable(
            loader_path,
            fn_name,
            option_name=option,
            expected=f"{fn_name}(...)",
            positional_args=1,
        )
    if algorithm.requires_rollout and args.reward_fn_path is not None:
        _validate_python_callable(
            Path(args.reward_fn_path).expanduser().resolve(),
            "reward_fn",
            option_name="--reward-fn-path",
            expected="reward_fn(record)",
            positional_args=1,
        )
    if args.agent_fn is not None:
        _validate_python_callable(
            Path(args.agent_fn).expanduser().resolve(),
            "run_agent",
            option_name="--agent-fn",
            expected="run_agent(ctx, batch)",
            positional_args=2,
        )


def _validate_python_callable(
    path: Path,
    symbol_name: str,
    *,
    option_name: str,
    expected: str,
    positional_args: int | None = None,
) -> None:
    if not path.exists():
        raise click.UsageError(f"{option_name} file does not exist: {path}; expected callable {expected}")
    if not path.is_file():
        raise click.UsageError(f"{option_name} path is not a file: {path}; expected callable {expected}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        raise click.UsageError(
            f"{option_name} cannot parse Python file: {path}; expected callable {expected}; {type(exc).__name__}: {exc}"
        ) from exc
    function = _find_top_level_function(tree, symbol_name)
    if function is None:
        raise click.UsageError(f"{option_name} {path} must define callable {expected}")
    if positional_args is not None and not _function_accepts_positional_args(function, positional_args):
        raise click.UsageError(f"{option_name} {path} must define callable {expected}")


def _find_top_level_function(tree: ast.Module, symbol_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == symbol_name:
            return node
    return None


def _function_accepts_positional_args(function: ast.FunctionDef | ast.AsyncFunctionDef, count: int) -> bool:
    args = function.args
    positional_count = len(args.posonlyargs) + len(args.args)
    required_count = positional_count - len(args.defaults)
    if args.vararg is not None:
        return required_count <= count
    return required_count <= count <= positional_count


def _trainer_config_from_args(args) -> TrainerConfig:
    # Each algorithm gets the narrowest config dataclass it needs; offline
    # trainers do not receive rollout/reward/GSPO fields by construction.
    args.max_steps = getattr(args, "max_steps", None)
    args.backend = getattr(args, "backend", None)
    args.score_micro_bs = getattr(args, "score_micro_bs", 8)
    args.model_hub = getattr(args, "model_hub", DEFAULT_MODEL_HUB)
    args.base_model_name_or_path = getattr(args, "base_model_name_or_path", None)
    args.train_devices = getattr(args, "train_devices", None)
    args.sequence_parallel = getattr(args, "sequence_parallel", None)
    args.rollout_tp_size = getattr(args, "rollout_tp_size", None)
    args.rollout_devices = getattr(args, "rollout_devices", None)
    args.policy_sync_bucket_mb = getattr(args, "policy_sync_bucket_mb", 64)
    args.adam_4bit = getattr(args, "adam_4bit", False)
    args.galore_rank = getattr(args, "galore_rank", None)
    args.galore_update_proj_gap = getattr(args, "galore_update_proj_gap", 200)
    args.galore_scale = getattr(args, "galore_scale", 1.0)
    args.unfreeze_multimodal_tower = getattr(args, "unfreeze_multimodal_tower", False)
    args.unfreeze_multimodal_projector = getattr(args, "unfreeze_multimodal_projector", False)
    args.multimodal_tower_lr = getattr(args, "multimodal_tower_lr", None)
    args.multimodal_tower_min_lr = getattr(args, "multimodal_tower_min_lr", None)
    args.multimodal_tower_lr_decay_steps = getattr(args, "multimodal_tower_lr_decay_steps", None)
    args.multimodal_tower_lr_decay_style = getattr(args, "multimodal_tower_lr_decay_style", None)
    args.multimodal_projector_lr = getattr(args, "multimodal_projector_lr", None)
    args.multimodal_projector_min_lr = getattr(args, "multimodal_projector_min_lr", None)
    args.multimodal_projector_lr_decay_steps = getattr(args, "multimodal_projector_lr_decay_steps", None)
    args.multimodal_projector_lr_decay_style = getattr(args, "multimodal_projector_lr_decay_style", None)
    args.reference_mode = getattr(args, "reference_mode", "independent")
    runtime_options = {
        "recompute_modules": getattr(args, "recompute_modules", None),
        "recompute_layers": getattr(args, "recompute_layers", None),
        "sft_output_recompute": getattr(args, "sft_output_recompute", None),
        "clip_gradients": getattr(args, "clip_gradients", True),
        "adam_bias_correction": getattr(args, "adam_bias_correction", True),
        "seed": getattr(args, "seed", None),
        "mlx_compile_train_step": getattr(args, "mlx_compile_train_step", True),
    }
    lora = getattr(args, "lora", None)
    algorithm = get_algorithm(args.algo)
    args.rollout_routing_replay = getattr(args, "rollout_routing_replay", False)
    chat_template_enable_thinking = False if args.disable_thinking else None
    if algorithm.name == "dpo":
        return DPOTrainerConfig(
            algo=algorithm.name,
            ckpt=args.ckpt,
            dataset_path=args.dataset_path,
            backend=args.backend,
            base_model_name_or_path=args.base_model_name_or_path,
            model_hub=args.model_hub,
            dataset_loader_fn=args.dataset_loader_fn,
            save_path=args.save_path,
            save_interval=args.save_interval,
            export_gguf_path=getattr(args, "export_gguf_path", None),
            gguf_file_type=getattr(args, "gguf_file_type", "f16"),
            epochs=args.epochs,
            max_steps=args.max_steps,
            tp_size=args.tp_size,
            sequence_parallel=args.sequence_parallel,
            world_size=args.world_size,
            train_devices=args.train_devices,
            batch_size=args.batch_size,
            mini_bs=args.mini_bs,
            score_micro_bs=args.score_micro_bs,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_prompt_tokens=args.max_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            max_context_len=args.max_context_len,
            optimizer_lr=args.lr,
            optimizer_min_lr=args.min_lr,
            lr_decay_steps=args.lr_decay_steps,
            lr_decay_style=args.lr_decay_style,
            optimizer_beta1=args.adam_beta1,
            optimizer_beta2=args.adam_beta2,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            adam_8bit=args.adam_8bit,
            adam_4bit=args.adam_4bit,
            galore_rank=args.galore_rank,
            galore_update_proj_gap=args.galore_update_proj_gap,
            galore_scale=args.galore_scale,
            unfreeze_multimodal_tower=args.unfreeze_multimodal_tower,
            unfreeze_multimodal_projector=args.unfreeze_multimodal_projector,
            multimodal_tower_lr=args.multimodal_tower_lr,
            multimodal_tower_min_lr=args.multimodal_tower_min_lr,
            multimodal_tower_lr_decay_steps=args.multimodal_tower_lr_decay_steps,
            multimodal_tower_lr_decay_style=args.multimodal_tower_lr_decay_style,
            multimodal_projector_lr=args.multimodal_projector_lr,
            multimodal_projector_min_lr=args.multimodal_projector_min_lr,
            multimodal_projector_lr_decay_steps=args.multimodal_projector_lr_decay_steps,
            multimodal_projector_lr_decay_style=args.multimodal_projector_lr_decay_style,
            activation_checkpointing=args.activation_checkpointing,
            keep_rollout_state=not args.drop_rollout_state,
            optimizer_state_offload=args.optimizer_state_offload,
            optimizer_state_offload_dir=args.optimizer_state_offload_dir,
            optimizer_state_offload_batch_size=args.optimizer_state_offload_batch_size,
            eager_decode=args.eager_decode,
            attn_backend=args.attn_backend,
            mtp_loss_scale=args.mtp_loss_scale,
            metrics_log_dir=args.metrics_log_dir,
            agent_fn=args.agent_fn,
            train_tool_results=args.train_tool_results,
            chat_template_enable_thinking=chat_template_enable_thinking,
            ref_ckpt=args.ref_ckpt,
            dpo_beta=args.dpo_beta,
            lora=lora,
            reference_mode=args.reference_mode,
            **runtime_options,
        )
    if algorithm.name in {"sft", "jev", "label_jev", "sgl-jev-dense"}:
        config = TrainerConfig(
            algo=algorithm.name,
            ckpt=args.ckpt,
            dataset_path=args.dataset_path,
            backend=args.backend,
            base_model_name_or_path=args.base_model_name_or_path,
            model_hub=args.model_hub,
            dataset_loader_fn=args.dataset_loader_fn,
            save_path=args.save_path,
            save_interval=args.save_interval,
            export_gguf_path=getattr(args, "export_gguf_path", None),
            gguf_file_type=getattr(args, "gguf_file_type", "f16"),
            epochs=args.epochs,
            max_steps=args.max_steps,
            tp_size=args.tp_size,
            sequence_parallel=args.sequence_parallel,
            world_size=args.world_size,
            train_devices=args.train_devices,
            batch_size=args.batch_size,
            mini_bs=args.mini_bs,
            score_micro_bs=args.score_micro_bs,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_prompt_tokens=args.max_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            max_context_len=args.max_context_len,
            optimizer_lr=args.lr,
            optimizer_min_lr=args.min_lr,
            lr_decay_steps=args.lr_decay_steps,
            lr_decay_style=args.lr_decay_style,
            optimizer_beta1=args.adam_beta1,
            optimizer_beta2=args.adam_beta2,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            adam_8bit=args.adam_8bit,
            adam_4bit=args.adam_4bit,
            galore_rank=args.galore_rank,
            galore_update_proj_gap=args.galore_update_proj_gap,
            galore_scale=args.galore_scale,
            unfreeze_multimodal_tower=args.unfreeze_multimodal_tower,
            unfreeze_multimodal_projector=args.unfreeze_multimodal_projector,
            multimodal_tower_lr=args.multimodal_tower_lr,
            multimodal_tower_min_lr=args.multimodal_tower_min_lr,
            multimodal_tower_lr_decay_steps=args.multimodal_tower_lr_decay_steps,
            multimodal_tower_lr_decay_style=args.multimodal_tower_lr_decay_style,
            multimodal_projector_lr=args.multimodal_projector_lr,
            multimodal_projector_min_lr=args.multimodal_projector_min_lr,
            multimodal_projector_lr_decay_steps=args.multimodal_projector_lr_decay_steps,
            multimodal_projector_lr_decay_style=args.multimodal_projector_lr_decay_style,
            activation_checkpointing=args.activation_checkpointing,
            keep_rollout_state=not args.drop_rollout_state,
            optimizer_state_offload=args.optimizer_state_offload,
            optimizer_state_offload_dir=args.optimizer_state_offload_dir,
            optimizer_state_offload_batch_size=args.optimizer_state_offload_batch_size,
            eager_decode=args.eager_decode,
            attn_backend=args.attn_backend,
            mtp_loss_scale=args.mtp_loss_scale,
            metrics_log_dir=args.metrics_log_dir,
            agent_fn=args.agent_fn,
            train_tool_results=args.train_tool_results,
            chat_template_enable_thinking=chat_template_enable_thinking,
            lora=lora,
            reference_mode=args.reference_mode,
            **runtime_options,
        )
        if algorithm.name in {"label_jev", "sgl-jev-dense"}:
            from areno.api.jev.labels.config import DenseLabelJevTrainerConfig, LabelJevTrainerConfig

            dense_weight = getattr(args, "dense_reward_weight", None)
            label_config = DenseLabelJevTrainerConfig if algorithm.name == "sgl-jev-dense" else LabelJevTrainerConfig
            dense_options = {"dense_reward_weight": dense_weight} if dense_weight is not None else {}
            return label_config(
                **dense_options,
                **{field.name: getattr(config, field.name) for field in fields(config)},
                bi_attn=getattr(args, "bi_attn", None),
            )
        if algorithm.name == "jev":
            from areno.api.jev import JevTrainerConfig

            values = {field.name: getattr(config, field.name) for field in fields(config)}
            if args.head_lr is not None:
                values["head_lr"] = args.head_lr
            return JevTrainerConfig(**values)
        if not any(
            (
                getattr(args, "validation_dataset_path", None),
                getattr(args, "validation_dataset_loader_fn", None),
                getattr(args, "eval_interval", 50) != 50,
                getattr(args, "eval_batches", None) is not None,
                getattr(args, "eval_before_step", False),
                getattr(args, "shuffle", False),
            )
        ):
            return config
        return SFTTrainerConfig(
            **{field.name: getattr(config, field.name) for field in fields(config)},
            validation_dataset_path=getattr(args, "validation_dataset_path", None),
            validation_dataset_loader_fn=getattr(args, "validation_dataset_loader_fn", None),
            eval_interval=getattr(args, "eval_interval", 50),
            eval_batches=getattr(args, "eval_batches", None),
            eval_before_step=getattr(args, "eval_before_step", False),
            shuffle=getattr(args, "shuffle", False),
        )
    if algorithm.name != "ppo":
        # Keep this a static PolicyTrainerConfig(...) call: the
        # dashboard derives per-flag algorithm applicability by
        # parsing this function's AST.
        config = PolicyTrainerConfig(
            algo=algorithm.name,
            ckpt=args.ckpt,
            dataset_path=args.dataset_path,
            backend=args.backend,
            base_model_name_or_path=args.base_model_name_or_path,
            model_hub=args.model_hub,
            dataset_loader_fn=args.dataset_loader_fn,
            reward_fn_path=args.reward_fn_path,
            save_path=args.save_path,
            save_interval=args.save_interval,
            export_gguf_path=getattr(args, "export_gguf_path", None),
            gguf_file_type=getattr(args, "gguf_file_type", "f16"),
            epochs=args.epochs,
            max_steps=args.max_steps,
            tp_size=args.tp_size,
            sequence_parallel=args.sequence_parallel,
            world_size=args.world_size,
            train_devices=args.train_devices,
            rollout_tp_size=args.rollout_tp_size,
            rollout_devices=args.rollout_devices,
            policy_sync_bucket_mb=args.policy_sync_bucket_mb,
            batch_size=args.batch_size,
            n_samples=args.n_samples,
            mini_bs=args.mini_bs,
            score_micro_bs=args.score_micro_bs,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_prompt_tokens=args.max_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            max_context_len=args.max_context_len,
            greedy=args.greedy,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_running_prompts=args.max_running_prompts,
            optimizer_lr=args.lr,
            optimizer_min_lr=args.min_lr,
            lr_decay_steps=args.lr_decay_steps,
            lr_decay_style=args.lr_decay_style,
            optimizer_beta1=args.adam_beta1,
            optimizer_beta2=args.adam_beta2,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            adam_8bit=args.adam_8bit,
            adam_4bit=args.adam_4bit,
            galore_rank=args.galore_rank,
            galore_update_proj_gap=args.galore_update_proj_gap,
            galore_scale=args.galore_scale,
            unfreeze_multimodal_tower=args.unfreeze_multimodal_tower,
            unfreeze_multimodal_projector=args.unfreeze_multimodal_projector,
            multimodal_tower_lr=args.multimodal_tower_lr,
            multimodal_tower_min_lr=args.multimodal_tower_min_lr,
            multimodal_tower_lr_decay_steps=args.multimodal_tower_lr_decay_steps,
            multimodal_tower_lr_decay_style=args.multimodal_tower_lr_decay_style,
            multimodal_projector_lr=args.multimodal_projector_lr,
            multimodal_projector_min_lr=args.multimodal_projector_min_lr,
            multimodal_projector_lr_decay_steps=args.multimodal_projector_lr_decay_steps,
            multimodal_projector_lr_decay_style=args.multimodal_projector_lr_decay_style,
            activation_checkpointing=args.activation_checkpointing,
            keep_rollout_state=not args.drop_rollout_state,
            optimizer_state_offload=args.optimizer_state_offload,
            optimizer_state_offload_dir=args.optimizer_state_offload_dir,
            optimizer_state_offload_batch_size=args.optimizer_state_offload_batch_size,
            eager_decode=args.eager_decode,
            attn_backend=args.attn_backend,
            mtp_loss_scale=args.mtp_loss_scale,
            rollout_routing_replay=args.rollout_routing_replay,
            speculative_draft_tokens=args.speculative_draft_tokens,
            gspo_clip_eps=args.gspo_clip_eps,
            grpo_clip_eps=args.grpo_clip_eps,
            metrics_log_dir=args.metrics_log_dir,
            agent_fn=args.agent_fn,
            train_tool_results=args.train_tool_results,
            chat_template_enable_thinking=chat_template_enable_thinking,
            lora=lora,
            reference_mode=args.reference_mode,
            **runtime_options,
        )
        if algorithm.name == "rlcd":
            from areno.api.jev.labels.config import RLCDTrainerConfig

            return RLCDTrainerConfig(
                **{field.name: getattr(config, field.name) for field in fields(config)},
                bi_attn=getattr(args, "bi_attn", None),
            )
        if algorithm.name != "opd":
            return config
        return OPDTrainerConfig(
            **{field.name: getattr(config, field.name) for field in fields(config)},
            teacher_ckpt=args.teacher_ckpt,
            opd_coef=args.opd_coef,
            opd_loss_type=args.opd_loss_type,
            opd_clip=args.opd_clip,
            opd_teacher_micro_bs=args.opd_teacher_micro_bs,
        )
    return PPOTrainerConfig(
        algo=algorithm.name,
        ckpt=args.ckpt,
        dataset_path=args.dataset_path,
        backend=args.backend,
        base_model_name_or_path=args.base_model_name_or_path,
        model_hub=args.model_hub,
        dataset_loader_fn=args.dataset_loader_fn,
        reward_fn_path=args.reward_fn_path,
        save_path=args.save_path,
        save_interval=args.save_interval,
        export_gguf_path=getattr(args, "export_gguf_path", None),
        gguf_file_type=getattr(args, "gguf_file_type", "f16"),
        epochs=args.epochs,
        max_steps=args.max_steps,
        tp_size=args.tp_size,
        sequence_parallel=args.sequence_parallel,
        world_size=args.world_size,
        train_devices=args.train_devices,
        rollout_tp_size=args.rollout_tp_size,
        rollout_devices=args.rollout_devices,
        policy_sync_bucket_mb=args.policy_sync_bucket_mb,
        batch_size=args.batch_size,
        n_samples=args.n_samples,
        mini_bs=args.mini_bs,
        score_micro_bs=args.score_micro_bs,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        max_context_len=args.max_context_len,
        greedy=args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_running_prompts=args.max_running_prompts,
        optimizer_lr=args.lr,
        optimizer_min_lr=args.min_lr,
        lr_decay_steps=args.lr_decay_steps,
        lr_decay_style=args.lr_decay_style,
        optimizer_beta1=args.adam_beta1,
        optimizer_beta2=args.adam_beta2,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        adam_8bit=args.adam_8bit,
        adam_4bit=args.adam_4bit,
        galore_rank=args.galore_rank,
        galore_update_proj_gap=args.galore_update_proj_gap,
        galore_scale=args.galore_scale,
        unfreeze_multimodal_tower=args.unfreeze_multimodal_tower,
        unfreeze_multimodal_projector=args.unfreeze_multimodal_projector,
        multimodal_tower_lr=args.multimodal_tower_lr,
        multimodal_tower_min_lr=args.multimodal_tower_min_lr,
        multimodal_tower_lr_decay_steps=args.multimodal_tower_lr_decay_steps,
        multimodal_tower_lr_decay_style=args.multimodal_tower_lr_decay_style,
        multimodal_projector_lr=args.multimodal_projector_lr,
        multimodal_projector_min_lr=args.multimodal_projector_min_lr,
        multimodal_projector_lr_decay_steps=args.multimodal_projector_lr_decay_steps,
        multimodal_projector_lr_decay_style=args.multimodal_projector_lr_decay_style,
        activation_checkpointing=args.activation_checkpointing,
        keep_rollout_state=not args.drop_rollout_state,
        optimizer_state_offload=args.optimizer_state_offload,
        optimizer_state_offload_dir=args.optimizer_state_offload_dir,
        optimizer_state_offload_batch_size=args.optimizer_state_offload_batch_size,
        eager_decode=args.eager_decode,
        attn_backend=args.attn_backend,
        mtp_loss_scale=args.mtp_loss_scale,
        rollout_routing_replay=args.rollout_routing_replay,
        speculative_draft_tokens=args.speculative_draft_tokens,
        gspo_clip_eps=args.gspo_clip_eps,
        grpo_clip_eps=args.grpo_clip_eps,
        metrics_log_dir=args.metrics_log_dir,
        ref_ckpt=args.ref_ckpt,
        reward_ckpt=args.reward_ckpt,
        critic_ckpt=args.critic_ckpt,
        critic_lr=args.critic_lr,
        use_kl_loss=args.use_kl_loss,
        kl_loss_coef=args.kl_loss_coef,
        kl_loss_type=args.kl_loss_type,
        clip_eps=args.clip_eps,
        clip_ratio_c=args.clip_ratio_c,
        value_clip_eps=args.value_clip_eps,
        value_loss_coef=args.value_loss_coef,
        gamma=args.gamma,
        lam=args.lam,
        critic_warmup_steps=args.critic_warmup_steps,
        agent_fn=args.agent_fn,
        train_tool_results=args.train_tool_results,
        chat_template_enable_thinking=chat_template_enable_thinking,
        lora=lora,
        reference_mode=args.reference_mode,
        **runtime_options,
    )


def run(trainer_config: TrainerConfig):
    """Build the trainer chosen by `--algo` and run `.fit()` to completion."""

    # Heavy dependencies are imported lazily so `python train.py --help`
    # does not pay the cost of importing torch/areno.
    from datasets import load_dataset, load_from_disk

    import areno.api
    from areno.api.rewards import load_reward_fn
    from areno.api.trainer_factory import build_trainer

    trainer_config = resolve_model_refs_for_config(trainer_config)
    _write_dashboard_run_config(trainer_config)
    loss_fn = _loss_fn_for_config(trainer_config)
    reward_fn_path = _reward_fn_path_for_config(trainer_config)
    reward_fn = load_reward_fn(reward_fn_path) if reward_fn_path else None

    api_trainer = areno.api.Trainer(
        trainer_config.world_size,
        trainer_config.ckpt,
        backend_type=trainer_config.backend_type(),
        metrics_log_dir=trainer_config.metrics_log_dir,
        custom_config=trainer_config.backend_config(),
        score_micro_bs=trainer_config.score_micro_bs,
    )
    api_trainer._usage_stats_mode = "train"
    api_trainer._usage_stats_algorithm = trainer_config.algo
    rollout_limit = getattr(trainer_config, "resolved_max_running_prompts", None)
    usage_fields = {
        "batch_size": trainer_config.batch_size,
        "mini_batch_size": trainer_config.mini_bs,
        "samples_per_prompt": getattr(trainer_config, "n_samples", None),
        "max_running_prompts": rollout_limit() if rollout_limit is not None else None,
        "max_prompt_tokens": getattr(trainer_config, "max_prompt_tokens", None),
        "max_new_tokens": getattr(trainer_config, "max_new_tokens", None),
        "max_context_len": getattr(trainer_config, "max_context_len", None),
        "max_steps": trainer_config.max_steps,
        "learning_rate": trainer_config.optimizer_lr,
        "lora_rank": getattr(trainer_config.lora, "rank", None),
        "lora_alpha": getattr(trainer_config.lora, "alpha", None),
    }
    api_trainer._usage_stats_training_config = {key: value for key, value in usage_fields.items() if value is not None}
    algorithm_loader = getattr(
        _algorithm_for_cli(trainer_config.algo).resolve_trainer_cls(), "load_training_dataset", None
    )
    dataset_options = {"algorithm_loader": algorithm_loader} if algorithm_loader is not None else {}
    dataset = _load_dataset_for_training(
        trainer_config.dataset_path,
        dataset_loader_fn=trainer_config.dataset_loader_fn,
        model_path=trainer_config.ckpt,
        model_hub=trainer_config.model_hub,
        load_dataset=load_dataset,
        load_from_disk=load_from_disk,
        **dataset_options,
    )
    trainer = build_trainer(trainer_config, instance=api_trainer, dataset=dataset, reward_fn=reward_fn, loss_fn=loss_fn)
    if isinstance(trainer_config, SFTTrainerConfig) and trainer_config.validation_dataset_path:
        trainer.validation_dataset = _load_dataset_for_training(
            trainer_config.validation_dataset_path,
            dataset_loader_fn=trainer_config.validation_dataset_loader_fn or trainer_config.dataset_loader_fn,
            model_path=trainer_config.ckpt,
            model_hub=trainer_config.model_hub,
            load_dataset=load_dataset,
            load_from_disk=load_from_disk,
        )
    trainer.fit()


def _write_dashboard_run_config(config: TrainerConfig) -> None:
    """Persist the same train settings summary that the CLI prints."""

    if not config.metrics_log_dir:
        return
    import os

    path = Path(config.metrics_log_dir)
    path.mkdir(parents=True, exist_ok=True)
    summary = _format_training_config_summary(config, color=False)
    pid = os.getpid()
    payload = {
        "kind": "train",
        "pid": pid,
        "summary_text": summary,
        "settings": _training_config_settings(config),
    }
    (path / f"areno_run_config.{pid}.txt").write_text(summary + "\n", encoding="utf-8")
    (path / f"areno_run_config.{pid}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _training_config_settings(config: TrainerConfig) -> dict:
    used: set[str] = set()

    def value(name: str):
        item = getattr(config, name)
        return asdict(item) if is_dataclass(item) else item

    def section(title: str, names: list[str]) -> dict:
        items = []
        for name in names:
            if not hasattr(config, name):
                continue
            used.add(name)
            items.append({"key": name, "value": value(name)})
        return {"title": title, "items": items}

    sections = [
        section(
            "Basic",
            [
                "algo",
                "ckpt",
                "dataset_path",
                "model_hub",
                "dataset_loader_fn",
                "epochs",
                "max_steps",
            ],
        ),
        section(
            "Runtime",
            [
                "world_size",
                "tp_size",
                "sequence_parallel",
                "attn_backend",
                "eager_decode",
                "rollout_routing_replay",
                "speculative_draft_tokens",
                "mtp_loss_scale",
                "activation_checkpointing",
                "recompute_modules",
                "recompute_layers",
                "sft_output_recompute",
                "keep_rollout_state",
                "optimizer_state_offload",
                "optimizer_state_offload_dir",
                "optimizer_state_offload_batch_size",
                "chat_template_enable_thinking",
            ],
        ),
        section(
            "Rollout",
            [
                "batch_size",
                "n_samples",
                "max_running_prompts",
                "max_prompt_tokens",
                "max_new_tokens",
                "max_context_len",
                "greedy",
                "temperature",
                "top_k",
                "top_p",
                "agent_fn",
                "train_tool_results",
                "reward_fn_path",
                "reward_ckpt",
            ],
        ),
        section(
            "Train",
            [
                "mini_bs",
                "score_micro_bs",
                "gradient_accumulation_steps",
            ],
        ),
        section(
            "Optimizer",
            [
                "optimizer_lr",
                "optimizer_min_lr",
                "lr_decay_steps",
                "lr_decay_style",
                "optimizer_beta1",
                "optimizer_beta2",
                "weight_decay",
                "grad_clip_norm",
                "clip_gradients",
                "adam_8bit",
                "adam_4bit",
            ],
        ),
        section(
            "Roles and loss",
            [
                "ref_ckpt",
                "critic_ckpt",
                "critic_lr",
                "critic_warmup_steps",
                "gspo_clip_eps",
                "grpo_clip_eps",
                "dpo_beta",
                "kl_coef",
                "use_kl_loss",
                "kl_loss_coef",
                "kl_loss_type",
                "clip_eps",
                "clip_ratio_c",
                "value_clip_eps",
                "value_loss_coef",
                "gamma",
                "lam",
            ],
        ),
        section("Checkpoint", ["save_path", "save_interval", "export_gguf_path", "gguf_file_type"]),
        section("Observability", ["metrics_log_dir"]),
    ]
    extras = []
    for field in fields(config):
        if field.name not in used:
            extras.append({"key": field.name, "value": value(field.name)})
    if extras:
        sections.append({"title": "Other", "items": extras})
    if isinstance(config, RolloutTrainerConfig):
        for item in sections:
            if item["title"] == "Rollout":
                item["items"].append(
                    {"key": "resolved_max_running_prompts", "value": config.resolved_max_running_prompts()}
                )
                break
    return {"sections": [item for item in sections if item["items"]]}


def _loss_fn_for_config(config: TrainerConfig):
    """Return the registered default loss, with algorithm-specific knobs bound."""

    return get_algorithm(config.algo).make_loss_fn(config)


def _algorithm_for_cli(name: str):
    """Convert registry errors into Click usage errors for command-line users."""

    try:
        return get_algorithm(name)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def _reward_fn_path_for_config(config: TrainerConfig) -> str | None:
    if isinstance(config, PolicyTrainerConfig):
        return config.reward_fn_path
    return None


def _load_dataset_for_training(
    dataset_path: str,
    *,
    model_hub: str = DEFAULT_MODEL_HUB,
    dataset_loader_fn: str | None,
    load_dataset,
    load_from_disk,
    model_path: str | None = None,
    algorithm_loader=None,
):
    def default_loader(path):
        return _load_dataset_from_path(
            path,
            model_hub=model_hub,
            load_dataset=load_dataset,
            load_from_disk=load_from_disk,
        )

    if dataset_loader_fn is not None:
        loader_fn = _load_dataset_loader_fn(dataset_loader_fn)
        options = dict(default_loader=default_loader, load_dataset=load_dataset, load_from_disk=load_from_disk)
        model_parameter = inspect.signature(loader_fn).parameters.get("model_path")
        if (
            model_path is not None
            and model_parameter is not None
            and model_parameter.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ):
            options["model_path"] = model_path
        return loader_fn(dataset_path, **options)
    if algorithm_loader is not None:
        return algorithm_loader(dataset_path, default_loader=default_loader)
    return default_loader(dataset_path)


def _load_dataset_loader_fn(spec_text: str):
    loader_path, fn_name = _split_loader_fn_spec(spec_text)
    spec = importlib.util.spec_from_file_location(f"areno_example_dataset_loader_{abs(hash(loader_path))}", loader_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load dataset loader from {loader_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, fn_name):
        raise AttributeError(f"{loader_path} must define {fn_name}(...)")
    loader_fn = getattr(module, fn_name)
    if not callable(loader_fn):
        raise TypeError(f"{loader_path}:{fn_name} is not callable")
    return loader_fn


def _split_loader_fn_spec(spec_text: str) -> tuple[Path, str]:
    if ":" in spec_text:
        path_text, fn_name = spec_text.rsplit(":", 1)
        if not path_text or not fn_name:
            raise ValueError(f"Invalid --dataset-loader-fn value: {spec_text}")
        return Path(path_text).resolve(), fn_name
    return Path(spec_text).resolve(), "load_training_dataset"


def _load_dataset_from_path(dataset_path: str, *, model_hub: str = DEFAULT_MODEL_HUB, load_dataset, load_from_disk):
    # Existing local paths may be either HF `save_to_disk` outputs or raw
    # files. Non-existing values without a known suffix are treated as
    # Remote dataset IDs such as `gsm8k:main` or `AI-MO/NuminaMath-TIR`.
    path = Path(dataset_path)
    if path.is_dir():
        try:
            return _select_train_split(load_from_disk(str(path)))
        except Exception:
            data_files = _directory_data_files(path)
            if not data_files:
                raise
            builder = _dataset_builder_for_suffix(Path(data_files[0]).suffix)
            return _load_raw_dataset_files(builder, data_files, load_dataset=load_dataset)
    if path.exists() or path.suffix.lower() in _SUPPORTED_DATASET_SUFFIXES:
        builder = _dataset_builder_for_suffix(path.suffix)
        return _load_raw_dataset_files(builder, str(path), load_dataset=load_dataset)
    return _load_remote_dataset_ref(dataset_path, model_hub=model_hub, load_dataset=load_dataset)


_SUPPORTED_DATASET_SUFFIXES = {".json", ".jsonl", ".parquet", ".csv", ".tsv", ".arrow"}


def _load_remote_dataset_ref(dataset_ref: str, *, model_hub: str, load_dataset):
    # Keep one CLI arg while supporting common remote-dataset forms:
    #   repo/name
    #   repo/name:config
    #   repo/name:config:split
    parts = dataset_ref.split(":")
    if len(parts) > 3:
        raise ValueError(f"Invalid {model_hub} dataset reference for --dataset-path: {dataset_ref}")
    name = parts[0]
    config = parts[1] if len(parts) >= 2 and parts[1] else None
    split = parts[2] if len(parts) == 3 and parts[2] else "train"
    if not name:
        raise ValueError(f"Invalid {model_hub} dataset reference for --dataset-path: {dataset_ref}")
    if model_hub == "modelscope":
        return _load_modelscope_dataset_ref(name, config, split)
    if model_hub != "hf":
        raise ValueError("model_hub must be one of: hf, modelscope")
    if config is None:
        try:
            return load_dataset(name, split=split)
        except ValueError as exc:
            # Some HF datasets (notably `gsm8k`) require a config but expose
            # the common default as `main`; keep `--dataset-path gsm8k` usable.
            if "Config name is missing" not in str(exc) or "'main'" not in str(exc):
                raise
            return load_dataset(name, "main", split=split)
    return load_dataset(name, config, split=split)


def _load_modelscope_dataset_ref(name: str, config: str | None, split: str):
    try:
        from modelscope.msdatasets import MsDataset
    except ImportError as exc:
        raise RuntimeError(f"ModelScope dataset loading requires modelscope dataset dependencies: {exc}") from exc
    if config is None:
        return _modelscope_to_hf_dataset(MsDataset.load(name, split=split, trust_remote_code=True))
    return _modelscope_to_hf_dataset(MsDataset.load(name, subset_name=config, split=split, trust_remote_code=True))


def _modelscope_to_hf_dataset(dataset):
    to_hf_dataset = getattr(dataset, "to_hf_dataset", None)
    if callable(to_hf_dataset):
        return to_hf_dataset()
    return dataset


def _load_raw_dataset_files(builder: str, data_files, *, load_dataset):
    try:
        return load_dataset(builder, data_files=data_files, split="train")
    except TypeError:
        if builder != "parquet":
            raise
        return _load_parquet_without_hf_metadata(data_files)


def _load_parquet_without_hf_metadata(data_files):
    # Some HF parquet exports carry feature metadata that older/newer datasets
    # versions fail to deserialize. Reading through pandas ignores that metadata
    # and preserves the actual columns (prompt/chosen/rejected/etc.).
    import pandas as pd
    from datasets import Dataset

    files = data_files if isinstance(data_files, list) else [data_files]
    frames = [pd.read_parquet(path) for path in files]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return Dataset.from_pandas(df, preserve_index=False)


def _select_train_split(dataset):
    # `load_from_disk` may return a single split or a DatasetDict; we always
    # want the train shard for RL training loops.
    if hasattr(dataset, "keys") and "train" in dataset:
        return dataset["train"]
    return dataset


def _directory_data_files(path: Path) -> list[str]:
    return sorted(
        str(item) for item in path.iterdir() if item.is_file() and item.suffix.lower() in _SUPPORTED_DATASET_SUFFIXES
    )


def _dataset_builder_for_suffix(suffix: str) -> str:
    # Maps file extensions to the HF `datasets` builder strings.
    suffix = suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return "json"
    if suffix == ".parquet":
        return "parquet"
    if suffix in {".csv", ".tsv"}:
        return "csv"
    if suffix == ".arrow":
        return "arrow"
    raise ValueError(f"Unsupported dataset file suffix for --dataset-path: {suffix}")


@click.command(
    name="train",
    cls=GroupedOptionsCommand,
    option_groups=TRAIN_OPTION_GROUPS,
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Run a registered training algorithm with the areno backend.",
)
@click.option("--algo", type=str, default="gspo", show_default=True, help="Training algorithm registered in areno.api.")
@click.option(
    "--dense-reward-weight",
    default=None,
    type=click.FloatRange(min=0.0),
    help="Dense reward coefficient for sgl-jev-dense (defaults to 0.1).",
)
@click.option(
    "--bi-attn/--no-bi-attn",
    default=None,
    help="Use bidirectional full attention for LM-label JEV prompts; reload saved mode by default.",
)
@click.option(
    "--sgl-jev",
    is_flag=True,
    help="Train SGLang-compatible LM-label JEV (CUDA or MLX); equivalent to --algo label_jev.",
)
@click.option(
    "--seed",
    type=click.IntRange(0, 2**32 - 1),
    default=None,
    help="Seed SFT shuffling and MLX model/LoRA initialization.",
)
@click.option(
    "--shuffle/--no-shuffle", default=False, show_default=True, help="Shuffle SFT training and validation rows."
)
@click.option(
    "--validation-dataset-path", default=None, help="Optional held-out SFT dataset, loaded separately from training."
)
@click.option(
    "--validation-dataset-loader-fn", default=None, help="Validation loader; defaults to --dataset-loader-fn."
)
@click.option(
    "--eval-interval", type=int, default=50, show_default=True, help="SFT validation interval in optimizer steps."
)
@click.option(
    "--eval-batches", type=int, default=None, help="Maximum SFT validation batches per evaluation; default: all."
)
@click.option(
    "--eval-before-step",
    is_flag=True,
    help="Evaluate before scheduled SFT updates, including the initial and final updates.",
)
@click.option(
    "--adam-bias-correction/--no-adam-bias-correction",
    default=True,
    show_default=True,
    help="Adam bias correction; disabling currently requires MLX.",
)
@click.option(
    "--mlx-compile-train-step/--no-mlx-compile-train-step",
    default=True,
    show_default=True,
    help="Compile the MLX loss/gradient function.",
)
@click.option("--ckpt", default=None, help="Actor model/tokenizer checkpoint path or remote model repo ID.")
@click.option(
    "--base-model-name-or-path",
    default=None,
    help="Stable base model reference written to PEFT adapter metadata; defaults to the original --ckpt value.",
)
@click.option(
    "--dataset-path", default=None, help="Training dataset path, HF save_to_disk directory, or remote dataset ref."
)
@click.option(
    "--model-hub",
    type=click.Choice(["hf", "modelscope"], case_sensitive=False),
    default="hf",
    show_default=True,
    help="Remote hub for non-local model and dataset refs. Use 'hf' for Hugging Face or 'modelscope' for ModelScope.",
)
@click.option(
    "--dataset-loader-fn", default=None, help="Optional Python dataset loader function as file.py or file.py:function."
)
@click.option("--reward-fn-path", default=None, help="Python file defining reward_fn(record).")
@click.option(
    "--ref-ckpt", default=None, help="Optional PPO/DPO reference model checkpoint path or remote model repo ID."
)
@click.option("--teacher-ckpt", default=None, help="OPD frozen teacher checkpoint. Must share the student tokenizer.")
@click.option("--opd-coef", type=float, default=1.0, show_default=True, help="OPD distillation loss scale.")
@click.option(
    "--opd-loss-type",
    type=click.Choice(["pg", "k3"]),
    default="pg",
    show_default=True,
    help="OPD objective: clipped dense advantage (pg) or low-variance KL (k3).",
)
@click.option(
    "--opd-clip", type=float, default=5.0, show_default=True, help="OPD dense-advantage clipping range (pg only)."
)
@click.option(
    "--opd-teacher-micro-bs",
    type=int,
    default=None,
    help="OPD teacher scoring microbatch size; defaults to --score-micro-bs.",
)
@click.option("--reward-ckpt", default=None, help="Optional PPO reward model checkpoint path or remote model repo ID.")
@click.option("--critic-ckpt", default=None, help="Optional PPO critic model checkpoint path or remote model repo ID.")
@click.option("--save-path", default=None, help="Optional checkpoint output directory.")
@click.option("--save-interval", type=int, default=100, show_default=True, help="Save checkpoint every N train steps.")
@click.option(
    "--export-gguf",
    "export_gguf_path",
    type=click.Path(file_okay=False),
    default=None,
    help="Export supported live text-model weights to a new GGUF/Ollama directory after successful training (CUDA).",
)
@click.option(
    "--gguf-file-type",
    type=click.Choice(["f16", "q8_0"]),
    default="f16",
    show_default=True,
    help="GGUF weight encoding used with --export-gguf.",
)
@click.option(
    "--metrics-log-dir", default=DEFAULT_METRICS_LOG_DIR, show_default=True, help="TensorBoard metrics log directory."
)
@click.option("--epochs", type=int, default=10, show_default=True, help="Number of dataset epochs to train.")
@click.option("--max-steps", type=int, default=None, help="Stop after this many trainer steps.")
@click.option(
    "--tune-params",
    "tune_params",
    is_flag=True,
    help="Tune rollout/train memory parameters with dummy probes before training.",
)
@click.option(
    "--mem-frac",
    type=float,
    default=0.9,
    show_default=True,
    help="Target memory fraction for CUDA allocation and --tune-params probing.",
)
@click.option(
    "--tune-max-samples",
    "tune_max_samples",
    type=int,
    default=256,
    show_default=True,
    help="Maximum sampled rollout/train rows considered by --tune-params probing.",
)
@click.option(
    "--smoke-infer",
    is_flag=True,
    help="Dummy-load the model and allocate rollout KV cache/decode CUDA graphs, then exit.",
)
@click.option(
    "--smoke-train",
    is_flag=True,
    help="Dummy-load the model and run one minimal synthetic train step, then exit.",
)
@click.option(
    "--tp-size",
    "--train-tp-size",
    "tp_size",
    type=int,
    default=4,
    show_default=True,
    help="Tensor parallel size for training.",
)
@click.option(
    "--sequence-parallel/--no-sequence-parallel",
    default=None,
    help="Override checkpoint sequence_parallel; when omitted, use the model configuration.",
)
@click.option(
    "--backend",
    type=click.Choice(["cuda", "mlx", "npu"]),
    default=None,
    help="Execution backend; defaults to the host backend.",
)
@click.option("--world-size", type=int, default=8, show_default=True, help="Total device count for the backend.")
@click.option(
    "--train-devices",
    type=str,
    default=None,
    help="CUDA devices for training, with inclusive ranges such as 0..7,10; defaults to devices from --world-size.",
)
@click.option(
    "--rollout-tp-size",
    type=int,
    default=None,
    help="Tensor parallel size for an independent rollout engine using the training device set by default.",
)
@click.option(
    "--rollout-devices",
    type=str,
    default=None,
    help="CUDA devices for the independent rollout engine; defaults to the training device set when omitted.",
)
@click.option(
    "--policy-sync-bucket-mb",
    type=int,
    default=64,
    show_default=True,
    help="Maximum GPU buffer size used by direct NCCL policy synchronization.",
)
@click.option("--batch-size", type=int, default=32, show_default=True, help="Prompt/pair batch size.")
@click.option(
    "--n-samples", type=int, default=8, show_default=True, help="Rollout samples per prompt for RL algorithms."
)
@click.option("--mini-bs", type=int, default=16, show_default=True, help="Backend training microbatch size.")
@click.option("--score-micro-bs", type=int, default=8, show_default=True, help="Backend role scoring microbatch size.")
@click.option(
    "--gradient-accumulation-steps",
    type=int,
    default=None,
    help=(
        "Optimizer step interval in microbatches; defaults to accumulating all mini-batches in one train call. "
        "OPD pg expects one update per rollout."
    ),
)
@click.option("--max-prompt-tokens", type=int, default=1024, show_default=True, help="Maximum tokenized prompt length.")
@click.option(
    "--max-new-tokens",
    type=int,
    default=3071,
    show_default=True,
    help="Maximum generated or supervised response tokens.",
)
@click.option(
    "--max-context-len",
    type=int,
    default=None,
    help=(
        "Maximum total context tokens for agentic rollout trajectories. "
        "Counts prompt plus all generated turns concatenated; defaults to the model limit."
    ),
)
@click.option("--temperature", type=float, default=1.0, show_default=True, help="Rollout sampling temperature.")
@click.option("--top-k", type=int, default=-1, show_default=True, help="Rollout top-k; -1 disables top-k filtering.")
@click.option("--top-p", type=float, default=1.0, show_default=True, help="Rollout top-p.")
@click.option("--greedy", is_flag=True, help="Use greedy rollout decoding.")
@click.option(
    "--max-running-prompts",
    type=int,
    default=None,
    help="Override global concurrent rollout prompts; defaults to batch-size * n-samples.",
)
@click.option("--lr", type=float, default=1.0e-6, show_default=True, help="Policy optimizer learning rate.")
@click.option(
    "--qlora",
    is_flag=True,
    help="Enable QLoRA: NF4 with paging on CUDA; prequantized MLX 4-bit affine base on Apple Silicon.",
)
@click.option("--lora-rank", type=int, default=None, help="Enable native LoRA with this rank.")
@click.option("--q4", is_flag=True, help="Load with MLX 4-bit online quantization; source weights stay unchanged.")
@click.option("--lora-alpha", type=float, default=16.0, show_default=True, help="Native LoRA alpha.")
@click.option("--lora-dropout", type=float, default=0.0, show_default=True, help="LoRA dropout; nonzero requires MLX.")
@click.option(
    "--lora-target-modules",
    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    show_default=True,
    help=(
        "Comma-separated native projection targets (MoE MLP targets apply to each routed expert; "
        "selected Bailing V3 KDA q/k/v/f/g projections use independent canonical adapters)."
    ),
)
@click.option("--lora-adapter-path", default=None, help="Standard PEFT adapter used to initialize native LoRA.")
@click.option(
    "--lora-fa",
    is_flag=True,
    help=(
        "Freeze LoRA A and train only B (LoRA-FA); avoids saving full-width adapter inputs for backward. "
        "Memory savings are significant only with --no-activation-checkpointing."
    ),
)
@click.option(
    "--lora-fa-grad-correction",
    is_flag=True,
    help="With --lora-fa, rescale B gradients by (r/alpha)^2 (A A^T)^-1 (LoRA-FA Theorem 4.1).",
)
@click.option(
    "--reference-mode",
    type=click.Choice(["independent", "reuse_actor_base"]),
    default="independent",
    show_default=True,
    help="Use the frozen actor base as the PPO/DPO reference instead of loading a second reference model.",
)
@click.option("--head-lr", type=float, default=None, help="JEV decision-head learning rate; defaults to 2e-4.")
@click.option("--min-lr", type=float, default=1.0e-7, show_default=True, help="Policy optimizer minimum learning rate.")
@click.option("--lr-decay-steps", type=int, default=1000, show_default=True, help="Policy LR decay steps.")
@click.option("--lr-decay-style", default="cosine", show_default=True, help="Policy LR decay style.")
@click.option("--adam-beta1", type=float, default=0.9, show_default=True, help="Policy optimizer Adam beta1.")
@click.option("--adam-beta2", type=float, default=0.999, show_default=True, help="Policy optimizer Adam beta2.")
@click.option("--adam-8bit", is_flag=True, help="Use 8-bit Adam moment states instead of FP32 Adam states.")
@click.option("--adam-4bit", is_flag=True, help="Use packed block-wise 4-bit Adam moment states.")
@click.option(
    "--galore-rank",
    type=int,
    default=None,
    help="Enable GaLore: keep Adam moments of linear weights in a rank-N gradient subspace (single GPU).",
)
@click.option(
    "--galore-update-proj-gap",
    type=int,
    default=200,
    show_default=True,
    help="Optimizer steps between GaLore projection refreshes.",
)
@click.option(
    "--galore-scale",
    type=float,
    default=1.0,
    show_default=True,
    help="Scale applied to GaLore updates of projected weights.",
)
@click.option("--unfreeze-mm-tower", "unfreeze_multimodal_tower", is_flag=True, help="Train multimodal encoder towers.")
@click.option(
    "--unfreeze-mm-projector",
    "--unfreeze-mm-merger",
    "unfreeze_multimodal_projector",
    is_flag=True,
    help="Train multimodal projectors/mergers.",
)
@click.option(
    "--mm-tower-lr",
    "multimodal_tower_lr",
    type=float,
    default=None,
    help="Learning rate for unfrozen multimodal towers; defaults to --lr.",
)
@click.option("--mm-tower-min-lr", "multimodal_tower_min_lr", type=float, default=None, help="Tower minimum LR.")
@click.option(
    "--mm-tower-lr-steps", "multimodal_tower_lr_decay_steps", type=int, default=None, help="Tower LR decay steps."
)
@click.option(
    "--mm-tower-lr-style",
    "multimodal_tower_lr_decay_style",
    type=click.Choice(["constant", "linear", "cosine"]),
    default=None,
    help="Tower LR decay style.",
)
@click.option(
    "--mm-projector-lr",
    "--mm-merger-lr",
    "multimodal_projector_lr",
    type=float,
    default=None,
    help="Learning rate for unfrozen multimodal projectors/mergers; defaults to --lr.",
)
@click.option(
    "--mm-projector-min-lr",
    "--mm-merger-min-lr",
    "multimodal_projector_min_lr",
    type=float,
    default=None,
    help="Projector/merger minimum LR.",
)
@click.option(
    "--mm-projector-lr-steps",
    "--mm-merger-lr-steps",
    "multimodal_projector_lr_decay_steps",
    type=int,
    default=None,
    help="Projector/merger LR decay steps.",
)
@click.option(
    "--mm-projector-lr-style",
    "--mm-merger-lr-style",
    "multimodal_projector_lr_decay_style",
    type=click.Choice(["constant", "linear", "cosine"]),
    default=None,
    help="Projector/merger LR decay style.",
)
@click.option("--weight-decay", type=float, default=1.0e-2, show_default=True, help="Policy optimizer weight decay.")
@click.option("--grad-clip-norm", type=float, default=1.0, show_default=True, help="Policy gradient clipping norm.")
@click.option(
    "--grad-clip/--no-grad-clip",
    "clip_gradients",
    default=True,
    show_default=True,
    help="Apply gradient clipping; disabling currently requires MLX.",
)
@click.option(
    "--activation-checkpointing/--no-activation-checkpointing",
    default=True,
    show_default=True,
    help="Enable decoder-layer activation recompute during training.",
)
@click.option(
    "--recompute-modules",
    default=None,
    help="CUDA Ling v3 decoder modules: softmax_attention,kda_attention,dense_mlp,routed_experts,shared_experts; all/none supported.",
)
@click.option(
    "--recompute-layers",
    default=None,
    help="Zero-based decoder layer indices/inclusive ranges, e.g. 0,4..7; all/none supported.",
)
@click.option(
    "--sft-output-recompute/--no-sft-output-recompute",
    default=None,
    help="Independently checkpoint SFT LM-head/logprobs. Explicit off retains chunking; omitted preserves the existing schedule.",
)
@click.option(
    "--drop-rollout-state",
    is_flag=True,
    help="Release completed rollout KV/cache state after each step.",
)
@click.option(
    "--optimizer-state-offload",
    type=click.Choice(["none", "cpu", "disk"]),
    default="none",
    show_default=True,
    help="CUDA optimizer-state residency: device, CPU, or persistent raw mmap on local disk.",
)
@click.option(
    "--optimizer-state-offload-dir",
    type=click.Path(file_okay=False, path_type=str),
    help="Local NVMe directory used by --optimizer-state-offload disk (required for disk mode).",
)
@click.option(
    "--optimizer-state-offload-batch-size",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Number of optimizer buckets per persistent disk mmap and flush group.",
)
@click.option("--eager-decode", is_flag=True, help="Disable decode CUDA graph and run rollout decode eagerly.")
@click.option("--rollout-routing-replay", is_flag=True, help="Replay rollout MoE expert IDs in CUDA policy training.")
@click.option(
    "--speculative-draft-tokens",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Rollout speculative decoding: draft this many tokens per step with the checkpoint's MTP layer (0 = off).",
)
@click.option(
    "--mtp-loss-scale",
    type=float,
    default=None,
    help="Weight of the auxiliary MTP (t+2) loss for checkpoints with MTP layers; unset leaves the layers unbuilt.",
)
@click.option(
    "--attn-backend",
    type=click.Choice(["flash", "native"]),
    default="native",
    show_default=True,
    help="Attention backend for training and rollout. Select flash to use FlashAttention.",
)
@click.option(
    "--disable-thinking",
    is_flag=True,
    help="Pass enable_thinking=False to tokenizer chat templates when supported.",
)
@click.option("--agent-fn", default=None, help="Python file defining async run_agent(ctx, batch) for agentic rollout.")
@click.option("--train-tool-results", is_flag=True, help="Include tool-result spans in agentic policy loss.")
@click.option(
    "--gspo-clip-eps", type=float, default=3.0e-4, show_default=True, help="GSPO sequence-ratio clipping epsilon."
)
@click.option("--grpo-clip-eps", type=float, default=0.2, show_default=True, help="GRPO token-ratio clipping epsilon.")
@click.option("--dpo-beta", type=float, default=0.1, show_default=True, help="DPO preference margin temperature.")
@click.option(
    "--critic-warmup-steps",
    type=int,
    default=20,
    show_default=True,
    help="PPO critic-only warmup steps before actor updates.",
)
@click.option("--critic-lr", type=float, default=1.0e-5, show_default=True, help="PPO critic optimizer learning rate.")
@click.option("--use-kl-loss/--no-use-kl-loss", default=True, show_default=True, help="Enable PPO actor KL loss.")
@click.option("--kl-loss-coef", type=float, default=0.001, show_default=True, help="PPO actor KL loss coefficient.")
@click.option("--kl-loss-type", default="low_var_kl", show_default=True, help="PPO actor KL loss type.")
@click.option("--clip-eps", type=float, default=0.2, show_default=True, help="PPO policy clipping epsilon.")
@click.option(
    "--clip-ratio-c", type=float, default=3.0, show_default=True, help="PPO lower policy clipping bound multiplier."
)
@click.option("--value-clip-eps", type=float, default=0.5, show_default=True, help="PPO value clipping epsilon.")
@click.option("--value-loss-coef", type=float, default=0.5, show_default=True, help="PPO value loss coefficient.")
@click.option("--gamma", type=float, default=1.0, show_default=True, help="PPO GAE discount.")
@click.option("--lam", type=float, default=0.95, show_default=True, help="PPO GAE lambda.")
def train_command(**options) -> None:
    """Click entrypoint for training."""

    trainer_config = _trainer_config_from_options(**options)
    # Spawned workers inherit the CLI budget; restore it for repeated CLI
    # invocations in the same process, including smoke/tune failures.
    previous = os.environ.get("ARENO_MST_MEM_FRAC")
    os.environ["ARENO_MST_MEM_FRAC"] = str(options["mem_frac"])
    try:
        _run_train_command(trainer_config, options)
    finally:
        if previous is None:
            os.environ.pop("ARENO_MST_MEM_FRAC", None)
        else:
            os.environ["ARENO_MST_MEM_FRAC"] = previous


def _run_train_command(trainer_config, options) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if options.get("smoke_infer") or options.get("smoke_train"):
        from areno.cli.auto_tune import smoke_infer_config, smoke_train_config

        trainer_config = resolve_model_refs_for_config(trainer_config)
        stage = "infer" if options.get("smoke_infer") else "train"
        measurement = smoke_infer_config(trainer_config) if stage == "infer" else smoke_train_config(trainer_config)
        _print_smoke_summary(stage, measurement)
        if not measurement.ok:
            raise click.ClickException(measurement.error or f"smoke {stage} failed")
        return
    if options.get("tune_params"):
        from areno.cli.auto_tune import auto_tune_config

        trainer_config = resolve_model_refs_for_config(trainer_config)
        result = auto_tune_config(
            trainer_config,
            mem_frac=options["mem_frac"],
            auto_max_samples=options["tune_max_samples"],
        )
        trainer_config = result.config
        _print_auto_tune_summary(result)
    _print_training_config_summary(
        trainer_config,
        reward_ckpt=options.get("reward_ckpt"),
        model_config=_model_config_for_summary(trainer_config),
    )
    from areno.cli.dashboard_registry import register_dashboard_job

    register_dashboard_job(
        kind="train",
        name=f"train {trainer_config.algo} {trainer_config.ckpt}",
        config=_training_config_settings(trainer_config),
        metrics_dir=trainer_config.metrics_log_dir,
    )
    run(trainer_config)


def main() -> None:
    """Console-script entrypoint for `areno train`."""

    train_command.main(prog_name="areno train")


if __name__ == "__main__":
    main()

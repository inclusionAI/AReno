"""Dataclass trainer configurations consumed by `build_trainer`.

`TrainerConfig` captures fields common to every training algorithm.
`RolloutTrainerConfig` adds sampling/rollout fields. `PolicyTrainerConfig`
adds reward-function wiring and GSPO/GRPO clipping for policy-gradient RL.
`DPOTrainerConfig` adds the frozen reference policy and DPO temperature.
`PPOTrainerConfig` extends the policy config with the extra knobs PPO requires:
role checkpoints, KL/PPO clipping, value loss weighting, GAE constants, and a
critic warmup window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

from areno.adapters.config import LoraConfig
from areno.api.defaults import DEFAULT_METRICS_LOG_DIR, DEFAULT_MODEL_HUB


@dataclass(slots=True)
class TrainerConfig:
    """Common runtime settings shared by all trainers.

    The defaults match the defaults used by the project's `train.py` CLI so a
    bare ``TrainerConfig(...)`` can drive simple supervised trainers.
    """

    algo: str
    ckpt: str
    dataset_path: str
    backend: str | None = None
    base_model_name_or_path: str | None = field(default=None, kw_only=True)
    model_hub: str = DEFAULT_MODEL_HUB
    mlx_quantize_bits: int | None = field(default=None, kw_only=True)
    mlx_quantize_group_size: int = field(default=64, kw_only=True)
    dataset_loader_fn: str | None = None
    save_path: str | None = None
    save_interval: int = 100
    export_gguf_path: str | None = field(default=None, kw_only=True)
    gguf_file_type: Literal["f16", "q8_0"] = field(default="f16", kw_only=True)
    epochs: int = 10
    max_steps: int | None = None
    tp_size: int = 4
    sequence_parallel: bool | None = None
    world_size: int = 8
    train_devices: list[int] | None = None
    batch_size: int = 32
    mini_bs: int = 16
    score_micro_bs: int = 8
    gradient_accumulation_steps: int | None = None
    max_prompt_tokens: int = 1024
    max_new_tokens: int = 3071
    max_context_len: int | None = None
    optimizer_lr: float = 1.0e-6
    optimizer_min_lr: float = 1.0e-7
    lr_decay_steps: int = 1000
    lr_decay_style: str = "cosine"
    optimizer_beta1: float = 0.9
    optimizer_beta2: float = 0.999
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    clip_gradients: bool = field(default=True, kw_only=True)
    adam_bias_correction: bool = field(default=True, kw_only=True)
    seed: int | None = field(default=None, kw_only=True)
    mlx_compile_train_step: bool = field(default=True, kw_only=True)
    adam_8bit: bool = False
    adam_4bit: bool = False
    unfreeze_multimodal_tower: bool = False
    unfreeze_multimodal_projector: bool = False
    multimodal_tower_lr: float | None = None
    multimodal_tower_min_lr: float | None = None
    multimodal_tower_lr_decay_steps: int | None = None
    multimodal_tower_lr_decay_style: str | None = None
    multimodal_projector_lr: float | None = None
    multimodal_projector_min_lr: float | None = None
    multimodal_projector_lr_decay_steps: int | None = None
    multimodal_projector_lr_decay_style: str | None = None
    activation_checkpointing: bool = True
    recompute_modules: tuple[str, ...] | str | None = field(default=None, kw_only=True)
    recompute_layers: tuple[int, ...] | str | None = field(default=None, kw_only=True)
    # None retains the existing output schedule; explicit bools request the
    # bounded LM-head path and independently enable/disable its checkpoint.
    sft_output_recompute: bool | None = field(default=None, kw_only=True)
    keep_rollout_state: bool = True
    optimizer_state_offload: str | bool = "none"
    optimizer_state_offload_dir: str | None = None
    optimizer_state_offload_batch_size: int = 1
    eager_decode: bool = False
    attn_backend: str = "native"
    # Opt-in compression of floating activations saved for backward on the
    # CUDA backend's single-GPU, dense, full-parameter training path.
    activation_compression: Literal["none", "adaptive"] = field(default="none", kw_only=True)
    activation_compression_error_budget: float = field(default=0.01, kw_only=True)
    # Candidate reciprocal outlier fractions for the (bits, divisor) search:
    # 0 disables exact outlier-channel preservation, 64 keeps 1/64 exact
    # (legacy default), 32 keeps 1/32, and 1 is rejected.
    activation_compression_outlier_divisors: tuple[int, ...] = field(default=(64,), kw_only=True)
    # Opt-in auxiliary MTP loss for checkpoints that ship MTP layers; None keeps
    # the layers unbuilt unless speculative decoding needs them.
    mtp_loss_scale: float | None = None
    metrics_log_dir: str | None = DEFAULT_METRICS_LOG_DIR
    agent_fn: str | None = None
    train_tool_results: bool = False
    chat_template_enable_thinking: bool | None = None
    lora: LoraConfig | None = None
    reference_mode: Literal["independent", "reuse_actor_base"] = "independent"

    def __post_init__(self) -> None:
        if self.backend is None:
            from areno.api.config import default_backend_type

            self.backend = default_backend_type().value.lower()
        else:
            self.backend = self.backend.lower()
        if self.backend not in {"cuda", "mlx", "npu"}:
            raise ValueError("backend must be one of: cuda, mlx, npu")
        from areno.engine.runtime.recompute_policy import normalize_recompute_selection

        self.recompute_modules, self.recompute_layers = normalize_recompute_selection(
            self.recompute_modules, self.recompute_layers
        )
        if self.sft_output_recompute is not None and type(self.sft_output_recompute) is not bool:
            raise ValueError("sft_output_recompute must be bool or None")
        if self.sft_output_recompute is not None and self.algo != "sft":
            raise ValueError("sft_output_recompute requires algo=sft")
        if self.backend != "cuda" and any(
            value is not None for value in (self.recompute_modules, self.recompute_layers, self.sft_output_recompute)
        ):
            raise ValueError("selective recompute and SFT output recompute controls require backend=cuda")
        if not self.adam_bias_correction and self.backend != "mlx":
            raise ValueError("disabling Adam bias correction currently requires backend=mlx")
        if not self.mlx_compile_train_step and self.backend != "mlx":
            raise ValueError("mlx_compile_train_step=False requires backend=mlx")
        if not self.clip_gradients and self.backend != "mlx":
            raise ValueError("disabling gradient clipping currently requires backend=mlx")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if self.gguf_file_type not in {"f16", "q8_0"}:
            raise ValueError("gguf_file_type must be one of: f16, q8_0")
        if self.export_gguf_path is not None:
            if self.backend != "cuda":
                raise ValueError("GGUF export is only supported by the CUDA backend")
            if self.lora is not None and self.lora.qlora:
                raise ValueError("GGUF export of packed QLoRA bases is not supported")
        if self.mlx_quantize_bits is not None:
            from areno.api.backend.mlx.quantization import validate_quantization

            if self.backend != "mlx":
                raise ValueError("MLX online quantization requires backend=mlx")
            validate_quantization(self.mlx_quantize_bits, self.mlx_quantize_group_size)
        if self.adam_4bit and self.adam_8bit:
            raise ValueError("adam_4bit and adam_8bit are mutually exclusive")
        if self.adam_4bit and self.backend not in {"cuda", "npu"}:
            raise ValueError("adam_4bit is only supported by the CUDA and NPU backends")
        if self.attn_backend not in {"flash", "native"}:
            raise ValueError("attn_backend must be one of: flash, native")
        if self.activation_compression not in {"none", "adaptive"}:
            raise ValueError("activation_compression must be one of: none, adaptive")
        if not 0.0 < self.activation_compression_error_budget <= 1.0:
            raise ValueError("activation_compression_error_budget must be in (0, 1]")
        if not self.activation_compression_outlier_divisors or any(
            isinstance(divisor, bool) or not isinstance(divisor, int) or divisor < 0 or divisor == 1
            for divisor in self.activation_compression_outlier_divisors
        ):
            raise ValueError(
                "activation_compression_outlier_divisors must be a non-empty tuple of integers that are 0 or >= 2"
            )
        if self.activation_compression != "none":
            if self.backend != "cuda":
                raise ValueError("activation compression requires backend=cuda")
            if self.lora is not None:
                raise ValueError("activation compression currently supports full-parameter training only")
            if self.tp_size != 1:
                raise ValueError("activation compression currently supports a single GPU (tp_size=1)")
        if self.model_hub not in {"hf", "modelscope"}:
            raise ValueError("model_hub must be one of: hf, modelscope")
        if isinstance(self.optimizer_state_offload, bool):
            self.optimizer_state_offload = "cpu" if self.optimizer_state_offload else "none"
        if self.optimizer_state_offload not in {"none", "cpu", "disk"}:
            raise ValueError("optimizer_state_offload must be one of: none, cpu, disk")
        if self.optimizer_state_offload == "disk" and not self.optimizer_state_offload_dir:
            raise ValueError("optimizer_state_offload_dir is required for disk offload")
        if self.optimizer_state_offload_batch_size < 1:
            raise ValueError("optimizer_state_offload_batch_size must be positive")
        if self.optimizer_state_offload != "none" and self.backend != "cuda":
            raise ValueError("optimizer_state_offload is only supported by the CUDA backend")
        self._validate_multimodal_optimizer_group(
            "tower",
            self.unfreeze_multimodal_tower,
            self.multimodal_tower_lr,
            self.multimodal_tower_min_lr,
            self.multimodal_tower_lr_decay_steps,
            self.multimodal_tower_lr_decay_style,
        )
        self._validate_multimodal_optimizer_group(
            "projector",
            self.unfreeze_multimodal_projector,
            self.multimodal_projector_lr,
            self.multimodal_projector_min_lr,
            self.multimodal_projector_lr_decay_steps,
            self.multimodal_projector_lr_decay_style,
        )
        if self.backend == "mlx" and self.reference_mode != "independent":
            raise ValueError("MLX currently supports only reference_mode='independent'")

    @staticmethod
    def _validate_multimodal_optimizer_group(
        group: str,
        enabled: bool,
        lr: float | None,
        min_lr: float | None,
        decay_steps: int | None,
        decay_style: str | None,
    ) -> None:
        if lr is not None and lr <= 0:
            raise ValueError(f"multimodal_{group}_lr must be positive")
        if min_lr is not None and min_lr < 0:
            raise ValueError(f"multimodal_{group}_min_lr must be non-negative")
        if decay_steps is not None and decay_steps <= 0:
            raise ValueError(f"multimodal_{group}_lr_decay_steps must be positive")
        if decay_style is not None and decay_style not in {"constant", "linear", "cosine"}:
            raise ValueError(f"multimodal_{group}_lr_decay_style must be one of: constant, linear, cosine")
        if not enabled and any(value is not None for value in (lr, min_lr, decay_steps, decay_style)):
            raise ValueError(f"multimodal {group} LR options require unfreeze_multimodal_{group}=True")

    def optimizer_config(self) -> dict:
        """Build the optimizer dict consumed by the backend config."""

        optimizer = {
            "lr": self.optimizer_lr,
            "min_lr": self.optimizer_min_lr,
            "lr_decay_steps": self.lr_decay_steps,
            "lr_decay_style": self.lr_decay_style,
            "betas": (self.optimizer_beta1, self.optimizer_beta2),
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm if self.clip_gradients else None,
            "adam_8bit": self.adam_8bit,
            "adam_4bit": self.adam_4bit,
            "unfreeze_multimodal_tower": self.unfreeze_multimodal_tower,
            "unfreeze_multimodal_projector": self.unfreeze_multimodal_projector,
            "multimodal_tower_lr": self.multimodal_tower_lr,
            "multimodal_tower_min_lr": self.multimodal_tower_min_lr,
            "multimodal_tower_lr_decay_steps": self.multimodal_tower_lr_decay_steps,
            "multimodal_tower_lr_decay_style": self.multimodal_tower_lr_decay_style,
            "multimodal_projector_lr": self.multimodal_projector_lr,
            "multimodal_projector_min_lr": self.multimodal_projector_min_lr,
            "multimodal_projector_lr_decay_steps": self.multimodal_projector_lr_decay_steps,
            "multimodal_projector_lr_decay_style": self.multimodal_projector_lr_decay_style,
        }
        if self.backend == "mlx":
            optimizer["bias_correction"] = self.adam_bias_correction
        return optimizer

    def backend_type(self):
        """Return the selected execution backend without importing it eagerly."""

        from areno.api.models import BackendType

        return BackendType(self.backend.upper())

    def backend_config(self):
        """Build the typed configuration for the selected backend."""

        if self.backend.lower() == "mlx":
            return self.mlx_config()
        return self.cuda_config()

    def mlx_config(self):
        """Build the MLX backend config using common optimizer settings."""

        from areno.api.config import MlxConfig

        return MlxConfig(
            quantization_bits=self.mlx_quantize_bits,
            quantization_group_size=self.mlx_quantize_group_size,
            base_model_name_or_path=self.base_model_name_or_path,
            optimizer=self.optimizer_config(),
            keep_rollout_state=self.keep_rollout_state,
            compile_train_step=self.mlx_compile_train_step,
            seed=self.seed,
            gradient_checkpointing=self.activation_checkpointing,
            lora=self.lora,
            reference_mode=self.reference_mode,
        )

    def cuda_config(self):
        """Build the backend config exposed by this trainer config.

        Imported lazily so consumers that never touch areno (e.g. the verl
        wrapper) avoid pulling in its dependency tree.
        """

        from areno.api.config import CudaConfig

        return CudaConfig(
            base_model_name_or_path=self.base_model_name_or_path,
            tp_size=self.tp_size,
            sequence_parallel=self.sequence_parallel,
            devices=self.train_devices,
            optimizer=self.optimizer_config(),
            runtime={
                "activation_checkpointing": self.activation_checkpointing,
                "recompute_modules": self.recompute_modules,
                "recompute_layers": self.recompute_layers,
                "sft_output_recompute": self.sft_output_recompute,
                "recompute_plan_dir": self.metrics_log_dir,
                "keep_rollout_state": self.keep_rollout_state,
                "optimizer_state_offload": self.optimizer_state_offload,
                "optimizer_state_offload_dir": self.optimizer_state_offload_dir,
                "optimizer_state_offload_batch_size": self.optimizer_state_offload_batch_size,
                "eager_decode": self.eager_decode,
                "attn_backend": self.attn_backend,
                "mtp_loss_scale": self.mtp_loss_scale,
                "activation_compression": self.activation_compression,
                "activation_compression_error_budget": self.activation_compression_error_budget,
                "activation_compression_outlier_divisors": self.activation_compression_outlier_divisors,
            },
            lora=self.lora,
            reference_mode=self.reference_mode,
        )


@dataclass(slots=True)
class SFTTrainerConfig(TrainerConfig):
    """Optional deterministic shuffling and held-out validation for SFT."""

    validation_dataset_path: str | None = field(default=None, kw_only=True)
    validation_dataset_loader_fn: str | None = field(default=None, kw_only=True)
    eval_interval: int = field(default=50, kw_only=True)
    eval_batches: int | None = field(default=None, kw_only=True)
    eval_before_step: bool = field(default=False, kw_only=True)
    shuffle: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        TrainerConfig.__post_init__(self)
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be positive")
        if self.eval_batches is not None and self.eval_batches < 1:
            raise ValueError("eval_batches must be positive or None")
        if self.validation_dataset_loader_fn and not self.validation_dataset_path:
            raise ValueError("validation_dataset_loader_fn requires validation_dataset_path")


@dataclass(slots=True)
class RolloutTrainerConfig(TrainerConfig):
    """Sampling/rollout settings used by online RL trainers."""

    rollout_routing_replay: bool = field(default=False, kw_only=True)
    # Rollout speculative decoding with the checkpoint's MTP layer: draft this
    # many tokens per step and verify them in one target forward. 0 disables it.
    speculative_draft_tokens: int = 0
    n_samples: int = 8
    greedy: bool = False
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    max_running_prompts: int | None = None
    rollout_tp_size: int | None = None
    rollout_devices: list[int] | None = None
    policy_sync_bucket_mb: int = 64

    def resolved_max_running_prompts(self) -> int:
        """Return explicit or full-batch rollout concurrency."""

        if self.max_running_prompts is not None:
            return self.max_running_prompts
        return max(self.batch_size * self.n_samples, 1)

    def cuda_config(self):
        """Build backend config including rollout cache capacity."""

        from areno.api.config import CudaConfig

        return CudaConfig(
            base_model_name_or_path=self.base_model_name_or_path,
            tp_size=self.tp_size,
            sequence_parallel=self.sequence_parallel,
            devices=self.train_devices,
            rollout_tp_size=self.rollout_tp_size,
            rollout_devices=self.rollout_devices,
            policy_sync_bucket_mb=self.policy_sync_bucket_mb,
            max_running_prompts=self.resolved_max_running_prompts(),
            optimizer=self.optimizer_config(),
            runtime={
                "activation_checkpointing": self.activation_checkpointing,
                "recompute_modules": self.recompute_modules,
                "recompute_layers": self.recompute_layers,
                "sft_output_recompute": self.sft_output_recompute,
                "recompute_plan_dir": self.metrics_log_dir,
                "keep_rollout_state": self.keep_rollout_state,
                "optimizer_state_offload": self.optimizer_state_offload,
                "optimizer_state_offload_dir": self.optimizer_state_offload_dir,
                "optimizer_state_offload_batch_size": self.optimizer_state_offload_batch_size,
                "eager_decode": self.eager_decode,
                "attn_backend": self.attn_backend,
                "mtp_loss_scale": self.mtp_loss_scale,
                "speculative_draft_tokens": self.speculative_draft_tokens,
                "rollout_routing_replay": self.rollout_routing_replay,
                "activation_compression": self.activation_compression,
                "activation_compression_error_budget": self.activation_compression_error_budget,
                "activation_compression_outlier_divisors": self.activation_compression_outlier_divisors,
            },
            lora=self.lora,
            reference_mode=self.reference_mode,
        )

    def mlx_config(self):
        """Build MLX config with rollout concurrency from this trainer."""
        max_running = self.resolved_max_running_prompts()
        return replace(
            TrainerConfig.mlx_config(self),
            max_running_prompts=max_running,
            completion_batch_size=max_running,
            prefill_batch_size=min(max_running, 8),
        )


@dataclass(slots=True)
class PolicyTrainerConfig(RolloutTrainerConfig):
    """Reward-driven policy trainer configuration for GSPO/GRPO."""

    reward_fn_path: str | None = None
    gspo_clip_eps: float = 3.0e-4
    grpo_clip_eps: float = 0.2


@dataclass(slots=True)
class OPDTrainerConfig(PolicyTrainerConfig):
    """On-policy distillation configuration.

    OPD needs rollout but no reward function: the dense training signal comes
    from a frozen teacher scoring the tokens the student just sampled.
    """

    teacher_ckpt: str | None = None
    opd_coef: float = 1.0
    opd_loss_type: Literal["pg", "k3"] = "pg"
    opd_clip: float = 5.0
    opd_teacher_micro_bs: int | None = None

    def __post_init__(self) -> None:
        # Zero-arg super() breaks under @dataclass(slots=True); the intermediate
        # parents define no __post_init__, so call the base directly.
        TrainerConfig.__post_init__(self)
        if not self.teacher_ckpt or not self.teacher_ckpt.strip():
            raise ValueError("teacher_ckpt is required for --algo opd")
        if self.opd_loss_type not in {"pg", "k3"}:
            raise ValueError("opd_loss_type must be 'pg' or 'k3'")
        if not math.isfinite(self.opd_coef) or self.opd_coef <= 0:
            raise ValueError("opd_coef must be a finite positive number")
        if not math.isfinite(self.opd_clip) or self.opd_clip <= 0:
            raise ValueError("opd_clip must be a finite positive number")
        if self.opd_teacher_micro_bs is not None and self.opd_teacher_micro_bs < 1:
            raise ValueError("opd_teacher_micro_bs must be positive")


@dataclass(slots=True)
class DPOTrainerConfig(TrainerConfig):
    """DPO role configuration.

    DPO uses the trainable policy plus one frozen reference policy. Preference
    rows are materialized as consecutive chosen/rejected `TrainSequence` pairs,
    and `dpo_beta` controls the logistic margin temperature.
    """

    ref_ckpt: str | None = None
    dpo_beta: float = 0.1


@dataclass(slots=True)
class PPOTrainerConfig(PolicyTrainerConfig):
    """PPO role configuration.

    Actor is the trainable policy. Ref, reward, and critic are independent
    roles owned by the trainer. Their load/offload lifecycle must stay behind
    backend/trainer boundaries; algorithm code should not call memory movement
    APIs directly.
    """

    ref_ckpt: str | None = None
    reward_ckpt: str | None = None
    critic_ckpt: str | None = None
    role_device: str | None = None
    critic_lr: float = 1e-5
    kl_coef: float = 0.02
    use_kl_loss: bool = True
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    clip_eps: float = 0.2
    clip_ratio_c: float = 3.0
    value_clip_eps: float = 0.5
    value_loss_coef: float = 0.5
    gamma: float = 1.0
    lam: float = 0.95
    # The first `critic_warmup_steps` steps train only the critic so the value
    # baseline is calibrated before the actor starts using its advantages.
    critic_warmup_steps: int = 20

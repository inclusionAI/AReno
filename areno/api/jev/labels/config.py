"""Explicit opt-in to label-token JEV and full-parameter MLX QAT."""

from dataclasses import dataclass

from areno.api.config import MlxConfig
from areno.api.trainer_config import PolicyTrainerConfig, TrainerConfig

DEFAULT_DENSE_REWARD_WEIGHT = 0.1


@dataclass
class LabelJevMlxConfig(MlxConfig):
    label_jev: bool = True


@dataclass
class LabelJevTrainerConfig(TrainerConfig):
    """Offline LM-label training, without a scalar decision-head configuration."""

    max_seq_len: int = 4096
    label_temperature: float = 1.0
    seed: int = 17
    data_start_index: int = 0
    bi_attn: bool | None = None

    def __post_init__(self):
        import math

        TrainerConfig.__post_init__(self)
        from areno.api.jev.labels.attention import resolve_bi_attn

        metadata_root = self.lora.adapter_path if self.lora is not None and self.lora.adapter_path else self.ckpt
        self.bi_attn = resolve_bi_attn(metadata_root, self.bi_attn)
        if self.seed is None:
            self.seed = 17
        if self.data_start_index < 0:
            raise ValueError("data_start_index must be nonnegative")
        if self.backend not in {"cuda", "mlx"} or self.world_size != 1 or self.tp_size != 1:
            raise ValueError("label JEV currently requires CUDA/MLX with world_size=tp_size=1")
        if self.max_context_len is not None:
            self.max_seq_len = self.max_context_len
        if self.save_path is None or self.max_seq_len < 2:
            raise ValueError("label JEV requires --save-path and max_seq_len>=2")
        if not math.isfinite(self.label_temperature) or self.label_temperature <= 0:
            raise ValueError("label_temperature must be finite and positive")

    def mlx_config(self):
        from dataclasses import fields

        base = TrainerConfig.mlx_config(self)
        return LabelJevMlxConfig(**{field.name: getattr(base, field.name) for field in fields(base)})


@dataclass
class DenseLabelJevTrainerConfig(LabelJevTrainerConfig):
    """CUDA label training with teacher supervision and a dense reward."""

    dense_reward_weight: float = DEFAULT_DENSE_REWARD_WEIGHT

    def __post_init__(self):
        import math

        super().__post_init__()
        if self.backend != "cuda":
            raise ValueError("sgl-jev-dense currently requires CUDA")
        if not math.isfinite(self.dense_reward_weight) or self.dense_reward_weight < 0:
            raise ValueError("dense_reward_weight must be finite and nonnegative")
        accumulation = self.gradient_accumulation_steps
        if accumulation is not None and accumulation * self.mini_bs < self.batch_size:
            raise ValueError("sgl-jev-dense requires one optimizer update per batch")


@dataclass
class RLCDTrainerConfig(PolicyTrainerConfig):
    """On-policy JEV training with a causal rationale and a label readout."""

    data_start_index: int = 0
    bi_attn: bool | None = None
    label_temperature: float = 1.0

    @property
    def max_seq_len(self):
        return self.max_context_len or self.max_prompt_tokens + self.max_new_tokens + 1

    def __post_init__(self):
        from areno.api.jev.labels.attention import resolve_bi_attn

        TrainerConfig.__post_init__(self)
        root = self.lora.adapter_path if self.lora and self.lora.adapter_path else self.ckpt
        self.bi_attn = resolve_bi_attn(root, self.bi_attn)
        if self.bi_attn or self.backend != "cuda" or self.world_size != 1 or self.tp_size != 1:
            raise ValueError("RLCD requires causal CUDA training with world_size=tp_size=1")
        if not self.save_path or self.data_start_index != 0:
            raise ValueError("RLCD needs a save path and a fresh two-stage schedule")
        if self.n_samples < 2 or self.mini_bs % self.n_samples:
            raise ValueError("RLCD needs at least two samples and --mini-bs divisible by --n-samples")
        if self.greedy or self.temperature != 1 or self.top_p != 1 or self.top_k > 0:
            raise ValueError("RLCD requires unfiltered on-policy sampling at temperature 1")
        if self.seed is None:
            self.seed = 17
        if self.gradient_accumulation_steps is not None:
            if self.gradient_accumulation_steps * self.mini_bs < self.batch_size * self.n_samples:
                raise ValueError("RLCD requires one optimizer update for the entire rollout batch")

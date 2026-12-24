"""Algorithm registry for trainer and loss-function dispatch."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from areno.api.trainer_config import TrainerConfig


class TrainerFactory(Protocol):
    """Callable returning a concrete trainer class without importing it early."""

    def __call__(self) -> type:
        """Return the trainer implementation class."""


LossFnFactory = Callable[[TrainerConfig, Callable], Callable]


@dataclass(frozen=True, slots=True)
class BackendLossSpec:
    """Framework-neutral identity and bound parameters for a registered loss."""

    name: str
    kwargs: dict[str, object]


@dataclass(frozen=True, slots=True)
class AlgorithmSpec:
    """Declarative metadata for an algorithm implementation."""

    name: str
    trainer_cls: type | TrainerFactory
    default_loss_fn: Callable
    requires_rollout: bool
    loss_fn_factory: LossFnFactory | None = None
    experimental: bool = False
    # Whether training needs an external reward function. Independent of
    # requires_rollout: a rollout algorithm may score tokens without rewards.
    requires_reward: bool = True

    def resolve_trainer_cls(self) -> type:
        """Resolve a lazy trainer loader to the concrete trainer class."""

        if isinstance(self.trainer_cls, type):
            return self.trainer_cls
        return self.trainer_cls()

    def make_loss_fn(self, config: TrainerConfig) -> Callable:
        """Build the callable loss used by the selected trainer."""

        if self.loss_fn_factory is not None:
            return self.loss_fn_factory(config, self.default_loss_fn)
        return self.default_loss_fn


_ALGORITHMS: dict[str, AlgorithmSpec] = {}
_EXPERIMENTAL_LOADED = False


def sft_loss_fn(data_pack, logprobs):
    """Run the built-in SFT objective on the selected tensor runtime."""

    from areno.api.backend.cuda.losses import sft_loss_fn as cuda_loss

    return cuda_loss(data_pack, logprobs)


def dpo_loss_fn(data_pack, logprobs, *, beta: float = 0.1, label_smoothing: float = 0.0):
    """Run the built-in DPO objective on the selected tensor runtime."""

    from areno.api.backend.cuda.losses import dpo_loss_fn as cuda_loss

    return cuda_loss(data_pack, logprobs, beta=beta, label_smoothing=label_smoothing)


def grpo_loss_fn(data_pack, logprobs, *, clip_eps: float = 0.2):
    """Run the built-in GRPO objective on the selected tensor runtime."""

    from areno.api.backend.cuda.losses import grpo_loss_fn as cuda_loss

    return cuda_loss(data_pack, logprobs, clip_eps=clip_eps)


def gspo_loss_fn(data_pack, logprobs, *, clip_eps: float = 3e-4):
    """Run the built-in GSPO objective on the selected tensor runtime."""

    from areno.api.backend.cuda.losses import gspo_loss_fn as cuda_loss

    return cuda_loss(data_pack, logprobs, clip_eps=clip_eps)


def ppo_loss_fn(
    data_pack,
    logprobs,
    *,
    clip_eps: float = 0.2,
    clip_ratio_c: float = 3.0,
    use_kl_loss: bool = False,
    kl_loss_coef: float = 0.001,
    kl_loss_type: str = "low_var_kl",
):
    """Run the built-in PPO actor objective on the selected tensor runtime."""

    from areno.api.backend.cuda.losses import ppo_loss_fn as cuda_loss

    return cuda_loss(
        data_pack,
        logprobs,
        clip_eps=clip_eps,
        clip_ratio_c=clip_ratio_c,
        use_kl_loss=use_kl_loss,
        kl_loss_coef=kl_loss_coef,
        kl_loss_type=kl_loss_type,
    )


def opd_loss_fn(
    data_pack,
    logprobs,
    *,
    opd_coef: float = 1.0,
    opd_loss_type: str = "pg",
    opd_clip: float = 5.0,
):
    """Run the built-in OPD objective on the selected tensor runtime."""

    from areno.api.backend.cuda.losses import opd_loss_fn as cuda_loss

    return cuda_loss(
        data_pack,
        logprobs,
        opd_coef=opd_coef,
        opd_loss_type=opd_loss_type,
        opd_clip=opd_clip,
    )


def register_algorithm(spec: AlgorithmSpec, *, replace: bool = False) -> None:
    """Register an algorithm spec by name.

    Duplicate registration is rejected by default so plugin import-order bugs
    fail loudly instead of silently changing the trainer used by a run.
    """

    name = spec.name.strip().lower()
    if not name:
        raise ValueError("algorithm name must be non-empty")
    if name in _ALGORITHMS and not replace:
        raise ValueError(f"algorithm {name!r} is already registered")
    if name != spec.name:
        spec = AlgorithmSpec(
            name=name,
            trainer_cls=spec.trainer_cls,
            default_loss_fn=spec.default_loss_fn,
            requires_rollout=spec.requires_rollout,
            loss_fn_factory=spec.loss_fn_factory,
            experimental=spec.experimental,
            requires_reward=spec.requires_reward,
        )
    _ALGORITHMS[name] = spec


def get_algorithm(name: str) -> AlgorithmSpec:
    """Return a registered algorithm, loading experimental plugins on demand."""

    key = name.strip().lower()
    if key not in _ALGORITHMS:
        load_experimental_algorithms()
    if key not in _ALGORITHMS:
        known = ", ".join(sorted(_ALGORITHMS))
        raise ValueError(f"unknown algorithm {name!r}; registered: {known}")
    return _ALGORITHMS[key]


def list_algorithms(*, include_experimental: bool = True) -> dict[str, AlgorithmSpec]:
    """Return the registered algorithm specs keyed by algorithm name.

    Experimental plugins are only loaded (and only listed) when
    ``include_experimental`` is true; already-imported experimental specs are
    filtered out otherwise.
    """

    if include_experimental:
        load_experimental_algorithms()
    return {name: spec for name, spec in _ALGORITHMS.items() if include_experimental or not spec.experimental}


def describe_loss_fn(loss_fn: Callable) -> BackendLossSpec:
    """Resolve a possibly nested partial to its registered algorithm loss."""

    kwargs: dict[str, object] = {}
    base = loss_fn
    while isinstance(base, partial):
        if base.args:
            raise ValueError("backend loss partials may only bind keyword arguments")
        kwargs = {**(base.keywords or {}), **kwargs}
        base = base.func
    for spec in list_algorithms().values():
        if spec.default_loss_fn is base:
            return BackendLossSpec(spec.name, kwargs)
    name = getattr(base, "__qualname__", getattr(base, "__name__", type(base).__name__))
    raise ValueError(f"loss {name!r} has no backend-neutral algorithm registration")


def load_experimental_algorithms() -> None:
    """Import packages under ``areno.experimental`` once."""

    global _EXPERIMENTAL_LOADED
    if _EXPERIMENTAL_LOADED:
        return
    _EXPERIMENTAL_LOADED = True
    try:
        package = importlib.import_module("areno.experimental")
    except ModuleNotFoundError:
        return
    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return
    for module in pkgutil.iter_modules(package_path):
        if module.ispkg:
            importlib.import_module(f"{package.__name__}.{module.name}")


def _load_policy_trainer() -> type:
    from areno.api.trainers.policy_only import PolicyOnlyTrainer

    return PolicyOnlyTrainer


def _load_sft_trainer() -> type:
    from areno.api.trainers.sft import SFTTrainer

    return SFTTrainer


def _load_jev_trainer() -> type:
    from areno.api.trainers.jev import JevTrainer

    return JevTrainer


def jev_loss_fn(target, logits, *, brier_weight: float = 0.5):
    from areno.api.jev.loss import jev_loss_fn as decision_loss

    return decision_loss(target, logits, brier_weight=brier_weight)


def _bind_jev_loss(config: TrainerConfig, loss_fn: Callable) -> Callable:
    return partial(loss_fn, brier_weight=getattr(config, "brier_weight", 0.5))


def _load_dpo_trainer() -> type:
    from areno.api.trainers.dpo import DPOTrainer

    return DPOTrainer


def _load_ppo_trainer() -> type:
    from areno.api.trainers.ppo import PPOTrainer

    return PPOTrainer


def _bind_gspo_loss(config: TrainerConfig, loss_fn: Callable) -> Callable:
    from functools import partial

    return partial(loss_fn, clip_eps=getattr(config, "gspo_clip_eps"))


def _bind_grpo_loss(config: TrainerConfig, loss_fn: Callable) -> Callable:
    from functools import partial

    return partial(loss_fn, clip_eps=getattr(config, "grpo_clip_eps"))


def label_jev_loss_fn(data_pack, logits):
    from areno.api.jev.labels.loss import label_jev_loss_fn as label_loss

    return label_loss(data_pack, logits)


def rlcd_loss_fn(data_pack, logits):
    from areno.api.jev.labels.loss import rlcd_loss_fn as label_loss

    return label_loss(data_pack, logits)


def _load_rlcd_trainer():
    from areno.api.jev.labels.rlcd import RLCDTrainer

    return RLCDTrainer


def _load_label_jev_trainer() -> type:
    from areno.api.jev.labels.trainer import LabelJevTrainer

    return LabelJevTrainer


def _load_dense_label_jev_trainer():
    from areno.api.jev.labels.dense import DenseLabelJevTrainer

    return DenseLabelJevTrainer


def sgl_jev_dense_loss_fn(data_pack, logits):
    from areno.api.jev.labels.dense import dense_label_jev_loss

    return dense_label_jev_loss(data_pack, logits)


def _bind_opd_loss(config: TrainerConfig, loss_fn: Callable) -> Callable:
    return partial(
        loss_fn,
        opd_coef=float(getattr(config, "opd_coef", 1.0)),
        opd_loss_type=str(getattr(config, "opd_loss_type", "pg")),
        opd_clip=float(getattr(config, "opd_clip", 5.0)),
    )


def _load_opd_trainer() -> type:
    from areno.api.trainers.opd import OPDTrainer

    return OPDTrainer


def _register_builtin_algorithms() -> None:
    register_algorithm(
        AlgorithmSpec(
            name="rlcd",
            trainer_cls=_load_rlcd_trainer,
            default_loss_fn=rlcd_loss_fn,
            requires_rollout=True,
            requires_reward=False,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="sgl-jev-dense",
            trainer_cls=_load_dense_label_jev_trainer,
            default_loss_fn=sgl_jev_dense_loss_fn,
            requires_rollout=False,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="label_jev",
            trainer_cls=_load_label_jev_trainer,
            default_loss_fn=label_jev_loss_fn,
            requires_rollout=False,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="jev",
            trainer_cls=_load_jev_trainer,
            default_loss_fn=jev_loss_fn,
            requires_rollout=False,
            loss_fn_factory=_bind_jev_loss,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="sft",
            trainer_cls=_load_sft_trainer,
            default_loss_fn=sft_loss_fn,
            requires_rollout=False,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="dpo",
            trainer_cls=_load_dpo_trainer,
            default_loss_fn=dpo_loss_fn,
            requires_rollout=False,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="gspo",
            trainer_cls=_load_policy_trainer,
            default_loss_fn=gspo_loss_fn,
            requires_rollout=True,
            loss_fn_factory=_bind_gspo_loss,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="grpo",
            trainer_cls=_load_policy_trainer,
            default_loss_fn=grpo_loss_fn,
            requires_rollout=True,
            loss_fn_factory=_bind_grpo_loss,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="ppo",
            trainer_cls=_load_ppo_trainer,
            default_loss_fn=ppo_loss_fn,
            requires_rollout=True,
        )
    )
    register_algorithm(
        AlgorithmSpec(
            name="opd",
            trainer_cls=_load_opd_trainer,
            default_loss_fn=opd_loss_fn,
            requires_rollout=True,
            requires_reward=False,
            loss_fn_factory=_bind_opd_loss,
        )
    )


_register_builtin_algorithms()


__all__ = [
    "AlgorithmSpec",
    "BackendLossSpec",
    "describe_loss_fn",
    "get_algorithm",
    "list_algorithms",
    "load_experimental_algorithms",
    "register_algorithm",
    "dpo_loss_fn",
    "grpo_loss_fn",
    "gspo_loss_fn",
    "ppo_loss_fn",
    "sft_loss_fn",
    "opd_loss_fn",
]

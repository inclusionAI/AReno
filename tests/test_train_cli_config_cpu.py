from __future__ import annotations

import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
from click import UsageError, unstyle
from click.testing import CliRunner

from areno.api.trainer_config import DPOTrainerConfig, PolicyTrainerConfig, PPOTrainerConfig, TrainerConfig
from areno.cli import train as train_cli
from areno.cli.train import (
    TRAIN_OPTION_GROUPS,
    _callable_name,
    _format_summary_section,
    _format_training_config_summary,
    _trainer_config_from_options,
)


def test_training_attention_defaults_agree():
    from areno.engine.config import RuntimeConfig

    with train_cli.train_command.make_context("train", [], resilient_parsing=True) as ctx:
        assert ctx.params["attn_backend"] == "native"
    cfg = TrainerConfig(algo="sft", ckpt="actor", dataset_path="dataset")
    assert cfg.cuda_config().runtime["attn_backend"] == "native"
    assert RuntimeConfig().attn_backend == "native"
    assert replace(cfg, attn_backend="flash").cuda_config().runtime["attn_backend"] == "flash"


def test_train_config_requires_ckpt():
    with pytest.raises(UsageError, match="--ckpt is required"):
        _trainer_config_from_options(**_options(ckpt=None, algo="sft"))


def test_qlora_cli_enables_default_rank_without_explicit_lora():
    cfg = _trainer_config_from_options(**_options(qlora=True, lora_rank=None, lora_adapter_path=None))
    assert cfg.lora.qlora and cfg.lora.rank == 8
    assert cfg.cuda_config().lora.qlora
    assert cfg.mlx_config().lora.qlora


def test_mlx_gspo_q4_reaches_backend_config_cpu():
    cfg = _trainer_config_from_options(
        **_options(algo="gspo", backend="mlx", world_size=1, tp_size=1, q4=True, max_running_prompts=3)
    )
    backend = cfg.mlx_config()
    assert backend.quantization_bits == 4
    assert backend.quantization_group_size == 64
    assert backend.max_running_prompts == backend.completion_batch_size == backend.prefill_batch_size == 3


def test_train_config_requires_dataset_path():
    with pytest.raises(UsageError, match="--dataset-path is required"):
        _trainer_config_from_options(**_options(dataset_path=None, algo="sft"))


def test_train_model_hub_defaults_to_hf():
    with train_cli.train_command.make_context("train", [], resilient_parsing=True) as ctx:
        assert ctx.params["model_hub"] == "hf"
    assert TrainerConfig(algo="sft", ckpt="actor", dataset_path="dataset").model_hub == "hf"


def test_train_config_validates_model_hub():
    with pytest.raises(UsageError, match="--model-hub must be one of: hf, modelscope"):
        _trainer_config_from_options(**_options(algo="sft", reward_fn_path=None, reward_ckpt=None, model_hub="bogus"))


def test_train_config_requires_dataset_loader_for_sft():
    with pytest.raises(UsageError, match="--dataset-loader-fn is required for --algo sft"):
        _trainer_config_from_options(**_options(algo="sft", dataset_loader_fn=None))


def test_train_config_requires_reward_source_for_rollout_algorithms():
    with pytest.raises(UsageError, match="--reward-fn-path or --reward-ckpt is required"):
        _trainer_config_from_options(**_options(algo="gspo", reward_fn_path=None, reward_ckpt=None))


def test_train_config_unknown_algorithm_message_lists_registered_algorithms():
    with pytest.raises(UsageError, match=r"unknown algorithm 'bogus'; registered: .*dpo.*gspo.*ppo.*sft"):
        _trainer_config_from_options(**_options(algo="bogus"))


def test_train_config_requires_world_size_divisible_by_tp_size():
    with pytest.raises(UsageError, match="--world-size must be divisible by --tp-size"):
        _trainer_config_from_options(**_options(algo="sft", world_size=3, tp_size=2))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("save_interval", 0, "--save-interval must be positive"),
        ("epochs", 0, "--epochs must be positive"),
        ("max_steps", 0, "--max-steps must be positive"),
        ("tp_size", 0, "--tp-size must be positive"),
        ("world_size", 0, "--world-size must be positive"),
        ("batch_size", 0, "--batch-size must be positive"),
        ("n_samples", 0, "--n-samples must be positive"),
        ("mini_bs", 0, "--mini-bs must be positive"),
        ("score_micro_bs", 0, "--score-micro-bs must be positive"),
        ("gradient_accumulation_steps", 0, "--gradient-accumulation-steps must be positive"),
        ("max_prompt_tokens", 0, "--max-prompt-tokens must be positive"),
        ("max_new_tokens", 0, "--max-new-tokens must be positive"),
        ("max_context_len", 0, "--max-context-len must be positive"),
        ("max_running_prompts", 0, "--max-running-prompts must be positive"),
        ("lr", 0.0, "--lr must be positive"),
        ("min_lr", -0.1, "--min-lr must be non-negative"),
        ("lr_decay_steps", 0, "--lr-decay-steps must be positive"),
        ("adam_beta1", 0.0, "--adam-beta1 must be positive"),
        ("adam_beta2", 0.0, "--adam-beta2 must be positive"),
        ("weight_decay", -0.1, "--weight-decay must be non-negative"),
        ("grad_clip_norm", 0.0, "--grad-clip-norm must be positive"),
        ("temperature", 0.0, "--temperature must be positive"),
        ("top_p", 0.0, "--top-p must be positive"),
        ("gspo_clip_eps", 0.0, "--gspo-clip-eps must be positive"),
    ],
)
def test_train_config_validates_common_positive_fields(field, value, message):
    with pytest.raises(UsageError, match=message):
        _trainer_config_from_options(**_options(algo="gspo", **{field: value}))


def test_train_config_supports_independent_multimodal_lr_schedules():
    config = _trainer_config_from_options(
        **_options(
            algo="sft",
            unfreeze_multimodal_tower=True,
            multimodal_tower_lr=2e-6,
            multimodal_tower_min_lr=2e-7,
            multimodal_tower_lr_decay_steps=200,
            multimodal_tower_lr_decay_style="linear",
            unfreeze_multimodal_projector=True,
            multimodal_projector_lr=3e-6,
            multimodal_projector_min_lr=3e-7,
            multimodal_projector_lr_decay_steps=300,
            multimodal_projector_lr_decay_style="constant",
        )
    )

    optimizer = config.optimizer_config()
    assert optimizer["multimodal_tower_lr"] == 2e-6
    assert optimizer["multimodal_tower_lr_decay_style"] == "linear"
    assert optimizer["multimodal_projector_lr"] == 3e-6
    assert optimizer["multimodal_projector_lr_decay_steps"] == 300


def test_train_config_rejects_multimodal_lr_for_frozen_group():
    with pytest.raises(UsageError, match="--mm-tower-lr requires --unfreeze-mm-tower"):
        _trainer_config_from_options(**_options(multimodal_tower_lr=2e-6))


def test_train_config_validates_tune_params_for_rollout_algorithms():
    with pytest.raises(UsageError, match="--tune-params currently supports rollout-based algorithms"):
        _trainer_config_from_options(**_options(algo="sft", reward_fn_path=None, reward_ckpt=None, tune_params=True))


def test_train_config_validates_mem_frac():
    with pytest.raises(UsageError, match=r"--mem-frac must be in \(0, 1\]"):
        _trainer_config_from_options(**_options(algo="gspo", mem_frac=1.2))


def test_train_config_validates_tune_max_samples():
    with pytest.raises(UsageError, match="--tune-max-samples must be positive"):
        _trainer_config_from_options(**_options(algo="gspo", tune_max_samples=0))


def test_train_config_validates_grpo_clip_eps_only_for_grpo():
    with pytest.raises(UsageError, match="--grpo-clip-eps must be positive"):
        _trainer_config_from_options(**_options(algo="grpo", grpo_clip_eps=0.0))


def test_train_config_does_not_validate_unused_rollout_clip_eps():
    gspo = _trainer_config_from_options(**_options(algo="gspo", grpo_clip_eps=0.0))
    ppo = _trainer_config_from_options(**_options(algo="ppo", gspo_clip_eps=0.0, grpo_clip_eps=0.0))

    assert isinstance(gspo, PolicyTrainerConfig)
    assert isinstance(ppo, PPOTrainerConfig)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dpo_beta", 0.0, "--dpo-beta must be positive"),
    ],
)
def test_train_config_validates_dpo_positive_fields(field, value, message):
    with pytest.raises(UsageError, match=message):
        _trainer_config_from_options(**_options(algo="dpo", **{field: value}))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("critic_lr", 0.0, "--critic-lr must be positive"),
        ("kl_loss_coef", 0.0, "--kl-loss-coef must be positive"),
        ("clip_eps", 0.0, "--clip-eps must be positive"),
        ("clip_ratio_c", 0.0, "--clip-ratio-c must be positive"),
        ("value_clip_eps", 0.0, "--value-clip-eps must be positive"),
        ("value_loss_coef", 0.0, "--value-loss-coef must be positive"),
        ("gamma", 0.0, "--gamma must be positive"),
        ("lam", 0.0, "--lam must be positive"),
    ],
)
def test_train_config_validates_ppo_positive_fields(field, value, message):
    with pytest.raises(UsageError, match=message):
        _trainer_config_from_options(**_options(algo="ppo", **{field: value}))


def test_cuda_policy_routing_replay_is_opt_in():
    for enabled in (False, True):
        opts = _options(algo="gspo", backend="cuda")
        if enabled:
            opts["rollout_routing_replay"] = True
        cfg = _trainer_config_from_options(**opts)
        assert cfg.cuda_config().runtime["rollout_routing_replay"] is enabled


def test_mtp_options_reach_the_engine_runtime():
    policy = _trainer_config_from_options(**_options(algo="gspo", mtp_loss_scale=0.1, speculative_draft_tokens=2))
    runtime = policy.cuda_config().runtime
    assert runtime["mtp_loss_scale"] == 0.1
    assert runtime["speculative_draft_tokens"] == 2

    sft = _trainer_config_from_options(
        **_options(algo="sft", reward_fn_path=None, reward_ckpt=None, min_lr=0.0, mtp_loss_scale=0.5)
    )
    assert sft.cuda_config().runtime["mtp_loss_scale"] == 0.5
    assert "speculative_draft_tokens" not in sft.cuda_config().runtime


@pytest.mark.parametrize("flag,expected", [("--sft-output-recompute", True), ("--no-sft-output-recompute", False)])
def test_sft_recompute_options_reach_the_engine_runtime(monkeypatch, flag, expected):
    captured = []
    monkeypatch.setattr(train_cli, "_run_train_command", lambda config, options: captured.append(config))
    result = CliRunner().invoke(
        train_cli.train_command,
        [
            "--algo",
            "sft",
            "--backend",
            "cuda",
            "--ckpt",
            "model",
            "--dataset-path",
            "data",
            "--dataset-loader-fn",
            "examples/math/dataset_loader.py",
            "--recompute-modules",
            "routed_experts",
            "--recompute-layers",
            "0,1..2",
            "--no-activation-checkpointing",
            flag,
        ],
    )
    assert result.exit_code == 0, result.output + str(result.exception)
    runtime = captured[0].cuda_config().runtime
    assert runtime["recompute_modules"] == ("routed_experts",)
    assert runtime["recompute_layers"] == (0, 1, 2)
    assert runtime["activation_checkpointing"] is False
    assert runtime["sft_output_recompute"] is expected


def test_train_config_builds_sft_shape_without_rollout_or_role_fields():
    cfg = _trainer_config_from_options(
        **_options(algo="sft", reward_fn_path=None, reward_ckpt=None, min_lr=0.0, attn_backend="native")
    )

    assert type(cfg) is TrainerConfig
    assert cfg.algo == "sft"
    assert cfg.ckpt == "actor"
    assert cfg.dataset_path == "dataset"
    assert cfg.model_hub == "hf"
    assert cfg.optimizer_min_lr == 0.0
    assert cfg.attn_backend == "native"
    runtime = cfg.cuda_config().runtime
    assert runtime["attn_backend"] == "native"
    assert runtime["recompute_modules"] is None
    assert runtime["recompute_layers"] is None
    assert runtime["sft_output_recompute"] is None
    assert cfg.batch_size == 2
    assert cfg.mini_bs == 1
    assert not hasattr(cfg, "n_samples")
    assert not hasattr(cfg, "reward_fn_path")
    assert not hasattr(cfg, "ref_ckpt")


def test_train_config_disable_thinking_sets_chat_template_option():
    default_cfg = _trainer_config_from_options(**_options(algo="sft", reward_fn_path=None, reward_ckpt=None))
    disabled_cfg = _trainer_config_from_options(
        **_options(algo="sft", reward_fn_path=None, reward_ckpt=None, disable_thinking=True)
    )

    assert default_cfg.chat_template_enable_thinking is None
    assert disabled_cfg.chat_template_enable_thinking is False


def test_train_config_preserves_model_hub():
    cfg = _trainer_config_from_options(
        **_options(algo="sft", reward_fn_path=None, reward_ckpt=None, model_hub="modelscope")
    )

    assert cfg.model_hub == "modelscope"


def test_train_config_builds_dpo_shape_and_ref_ckpt():
    cfg = _trainer_config_from_options(
        **_options(algo="dpo", reward_fn_path=None, reward_ckpt=None, ref_ckpt="reference", dpo_beta=0.25)
    )

    assert isinstance(cfg, DPOTrainerConfig)
    assert cfg.algo == "dpo"
    assert cfg.ref_ckpt == "reference"
    assert cfg.dpo_beta == 0.25
    assert not hasattr(cfg, "n_samples")
    assert not hasattr(cfg, "reward_fn_path")


@pytest.mark.parametrize(
    ("algo", "clip_attr", "clip_value"), [("gspo", "gspo_clip_eps", 0.123), ("grpo", "grpo_clip_eps", 0.456)]
)
def test_train_config_builds_policy_shape_for_gspo_and_grpo(algo, clip_attr, clip_value):
    cfg = _trainer_config_from_options(
        **_options(
            algo=algo,
            n_samples=3,
            max_running_prompts=12,
            max_steps=7,
            score_micro_bs=3,
            max_context_len=512,
            temperature=0.7,
            top_k=10,
            top_p=0.9,
            **{clip_attr: clip_value},
        )
    )

    assert isinstance(cfg, PolicyTrainerConfig)
    assert type(cfg) is PolicyTrainerConfig
    assert cfg.algo == algo
    assert cfg.reward_fn_path is None
    assert cfg.n_samples == 3
    assert cfg.resolved_max_running_prompts() == 12
    assert cfg.max_steps == 7
    assert cfg.score_micro_bs == 3
    assert cfg.max_context_len == 512
    assert cfg.temperature == 0.7
    assert cfg.top_k == 10
    assert cfg.top_p == 0.9
    assert getattr(cfg, clip_attr) == clip_value
    assert not hasattr(cfg, "ref_ckpt")


def test_train_config_builds_ppo_shape_and_role_checkpoints():
    cfg = _trainer_config_from_options(
        **_options(
            algo="ppo",
            ref_ckpt="reference",
            reward_ckpt="reward-model",
            critic_ckpt="critic",
            critic_lr=2e-5,
            use_kl_loss=False,
            kl_loss_coef=0.02,
            kl_loss_type="mse",
            clip_eps=0.3,
            clip_ratio_c=4.0,
            value_clip_eps=0.6,
            value_loss_coef=0.7,
            gamma=0.99,
            lam=0.9,
            critic_warmup_steps=5,
        )
    )

    assert isinstance(cfg, PPOTrainerConfig)
    assert cfg.algo == "ppo"
    assert cfg.ref_ckpt == "reference"
    assert cfg.reward_ckpt == "reward-model"
    assert cfg.critic_ckpt == "critic"
    assert cfg.critic_lr == 2e-5
    assert cfg.use_kl_loss is False
    assert cfg.kl_loss_coef == 0.02
    assert cfg.kl_loss_type == "mse"
    assert cfg.clip_eps == 0.3
    assert cfg.clip_ratio_c == 4.0
    assert cfg.value_clip_eps == 0.6
    assert cfg.value_loss_coef == 0.7
    assert cfg.gamma == 0.99
    assert cfg.lam == 0.9
    assert cfg.critic_warmup_steps == 5


def test_train_config_reward_ckpt_satisfies_rollout_preflight_without_local_reward_fn():
    cfg = _trainer_config_from_options(**_options(algo="gspo", reward_fn_path=None, reward_ckpt="reward-model"))

    assert isinstance(cfg, PolicyTrainerConfig)
    assert cfg.reward_fn_path is None
    assert not hasattr(cfg, "reward_ckpt")


def test_train_config_ppo_preserves_reward_ckpt_as_role_checkpoint():
    cfg = _trainer_config_from_options(**_options(algo="ppo", reward_fn_path=None, reward_ckpt="reward-model"))

    assert isinstance(cfg, PPOTrainerConfig)
    assert cfg.reward_fn_path is None
    assert cfg.reward_ckpt == "reward-model"


def test_training_config_summary_shows_resolved_values_and_warning():
    cfg = _trainer_config_from_options(
        **_options(
            algo="gspo",
            reward_fn_path=None,
            reward_ckpt="reward-model",
            save_path=None,
            world_size=8,
            tp_size=2,
            batch_size=4,
            max_steps=11,
            n_samples=3,
            max_running_prompts=None,
            temperature=0.7,
            top_k=20,
            top_p=0.9,
            lr=2e-6,
            min_lr=0.0,
            metrics_log_dir="/tmp/metrics",
        )
    )

    summary = _format_training_config_summary(cfg, reward_ckpt="reward-model")

    assert "AReno training config" in summary
    assert "Algorithm\n---------" in summary
    assert "name              gspo" in summary
    assert "default_loss      gspo_loss_fn" in summary
    assert "requires_rollout  yes" in summary
    assert "ckpt            actor" in summary
    assert "dataset_path    dataset" in summary
    assert "model_hub       hf" in summary
    assert "reward_fn       none" in summary
    assert "reward_ckpt     reward-model" in summary
    assert "dp_size       4" in summary
    assert "attn_backend  native" in summary
    assert "max_running_prompts  12" in summary
    assert "sampling             greedy=no, temperature=0.7, top_k=20, top_p=0.9" in summary
    assert re.search(r"(?m)^  max_steps\s+11$", summary)
    assert re.search(r"(?m)^  score_micro_bs\s+8$", summary)
    assert re.search(r"(?m)^  optimizer\s+lr=2e-06, min_lr=0.0, decay=cosine/100", summary)
    assert "metrics_log_dir  /tmp/metrics" in summary
    assert "WARNING: no checkpoint output path configured (--save-path)" in summary


def test_training_config_summary_warns_about_native_attention_fallback(monkeypatch):
    cfg = _trainer_config_from_options(
        **_options(algo="sft", reward_fn_path=None, reward_ckpt=None, world_size=1, attn_backend="flash")
    )
    monkeypatch.setattr(
        train_cli,
        "flash_attention_unsupported_gpu_reason",
        lambda devices: "Tesla T4 cc 7.5",
    )

    summary = _format_training_config_summary(cfg)

    assert summary.startswith("AReno training config\nWARNING: flash-attn does not support")
    assert "AReno will use attn_backend='native'" in summary
    assert "attn_backend  native (auto fallback from flash: Tesla T4 cc 7.5)" in summary


def test_training_config_summary_can_colorize_output():
    cfg = _trainer_config_from_options(**_options(algo="sft", reward_fn_path=None, reward_ckpt=None))

    summary = _format_training_config_summary(cfg, color=True)

    assert "\x1b[" in summary
    assert "AReno training config" in summary


def test_training_config_summary_shows_lora_parameters():
    cfg = _trainer_config_from_options(
        **_options(
            lora_rank=8,
            lora_alpha=16.0,
            lora_target_modules="q_proj,v_proj",
            lora_adapter_path=None,
        )
    )

    summary = _format_training_config_summary(cfg)

    assert re.search(r"(?m)^  lora_rank\s+8$", summary)
    assert re.search(r"(?m)^  lora_alpha\s+16\.0$", summary)
    assert re.search(r"(?m)^  lora_dropout\s+0\.0$", summary)
    assert re.search(r"(?m)^  lora_target_modules\s+q_proj,v_proj$", summary)
    assert re.search(r"(?m)^  lora_adapter_path\s+none$", summary)


def test_training_config_summary_marks_lora_disabled():
    cfg = _trainer_config_from_options(**_options(lora_rank=None, lora_adapter_path=None))

    summary = _format_training_config_summary(cfg)

    assert re.search(r"(?m)^  lora_rank\s+disabled$", summary)
    assert re.search(r"(?m)^  lora_alpha\s+n/a$", summary)
    assert re.search(r"(?m)^  lora_adapter_path\s+n/a$", summary)


def test_dashboard_run_config_serializes_lora(tmp_path):
    cfg = _trainer_config_from_options(**_options(lora_rank=8, lora_alpha=16.0, metrics_log_dir=str(tmp_path)))

    train_cli._write_dashboard_run_config(cfg)

    payload = json.loads(next(tmp_path.glob("areno_run_config.*.json")).read_text())
    settings = payload["settings"]["sections"]
    other = next(section for section in settings if section["title"] == "Other")
    lora = next(item["value"] for item in other["items"] if item["key"] == "lora")
    assert lora["rank"] == 8
    assert lora["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def test_train_config_propagates_reference_view():
    config = _trainer_config_from_options(
        **_options(algo="dpo", lora_rank=8, reference_mode="reuse_actor_base", reward_ckpt=None)
    )

    assert config.reference_mode == "reuse_actor_base"
    assert config.cuda_config().reference_mode == "reuse_actor_base"


def test_training_config_summary_wraps_for_narrow_terminals(monkeypatch):
    monkeypatch.setattr(
        train_cli.shutil, "get_terminal_size", lambda fallback: train_cli.shutil.os.terminal_size((48, 24))
    )
    cfg = _trainer_config_from_options(
        **_options(
            algo="sft",
            reward_fn_path=None,
            reward_ckpt=None,
            metrics_log_dir="/tmp/areno/a/very/long/path/that/should/wrap",
        )
    )

    summary = _format_training_config_summary(cfg)

    lines = summary.splitlines()
    row_idx = next(idx for idx, line in enumerate(lines) if line.startswith("  metrics_log_dir"))
    assert lines[row_idx].startswith("  metrics_log_dir  ")
    assert lines[row_idx + 1].startswith(" " * 19)


def test_training_config_summary_marks_non_rollout_fields_not_applicable():
    cfg = _trainer_config_from_options(**_options(algo="sft", reward_fn_path=None, reward_ckpt=None))

    summary = _format_training_config_summary(cfg)

    assert "name              sft" in summary
    assert "requires_rollout  no" in summary
    assert "reward_fn       n/a" in summary
    assert "n_samples            n/a" in summary
    assert "max_running_prompts  n/a" in summary
    assert "sampling             n/a" in summary


def test_training_config_summary_handles_invalid_tp_size_defensively():
    cfg = TrainerConfig(algo="sft", ckpt="actor", dataset_path="dataset", tp_size=0, world_size=8)

    summary = _format_training_config_summary(cfg)

    assert "tp_size       0" in summary
    assert "dp_size       n/a" in summary


def test_training_config_summary_section_handles_empty_rows():
    assert _format_summary_section("Empty", [], color=False) == ["", "Empty", "-----"]


def test_independent_rollout_topology_parses_distinct_cuda_devices() -> None:
    cfg = _trainer_config_from_options(
        **_options(
            train_devices="0, 2",
            world_size=2,
            tp_size=2,
            rollout_devices="1,3",
            rollout_tp_size=1,
            policy_sync_bucket_mb=32,
            reward_ckpt="reward",
        )
    )

    assert cfg.train_devices == [0, 2]
    assert cfg.rollout_devices == [1, 3]
    assert cfg.rollout_tp_size == 1
    assert cfg.policy_sync_bucket_mb == 32
    backend = cfg.cuda_config()
    assert backend.devices == [0, 2]
    assert backend.rollout_devices == [1, 3]
    assert backend.resolved_rollout_tp_size() == 1
    assert backend.uses_separate_rollout_engine()


@pytest.mark.parametrize("value", [None, True, False])
def test_sequence_parallel_cli_override_reaches_cuda_config(value) -> None:
    cfg = _trainer_config_from_options(**_options(sequence_parallel=value))

    assert cfg.sequence_parallel is value
    assert cfg.cuda_config().sequence_parallel is value


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"train_devices": "0,,1", "world_size": 2}, "--train-devices must be a comma-separated"),
        ({"train_devices": "0,a", "world_size": 2}, "--train-devices must contain only integer"),
        ({"train_devices": "0..", "world_size": 2}, "--train-devices must contain only integer"),
        ({"train_devices": "3..1", "world_size": 2}, "--train-devices range start must not exceed"),
        ({"train_devices": "0..2,2", "world_size": 4}, "--train-devices must not contain duplicate"),
        ({"train_devices": "0,-1", "world_size": 2}, "--train-devices must not contain negative"),
        ({"train_devices": "0,0", "world_size": 2}, "--train-devices must not contain duplicate"),
        (
            {"world_size": 2, "rollout_devices": "2,3,4", "rollout_tp_size": 2},
            "--rollout-devices count must be divisible",
        ),
        (
            {"world_size": 3, "rollout_tp_size": 2},
            "--rollout-devices count must be divisible",
        ),
        ({"rollout_tp_size": 0}, "--rollout-tp-size must be positive"),
        ({"policy_sync_bucket_mb": 0}, "--policy-sync-bucket-mb must be positive"),
    ],
)
def test_independent_rollout_topology_rejects_invalid_values(overrides, message) -> None:
    with pytest.raises(UsageError, match=message):
        _trainer_config_from_options(**_options(reward_ckpt="reward", **overrides))


def test_train_and_rollout_devices_may_overlap() -> None:
    cfg = _trainer_config_from_options(
        **_options(
            reward_ckpt="reward",
            train_devices="0,1",
            world_size=2,
            tp_size=2,
            rollout_devices="0,1",
            rollout_tp_size=1,
        )
    )

    assert cfg.train_devices == [0, 1]
    assert cfg.rollout_devices == [0, 1]


def test_world_size_infers_shared_train_and_rollout_devices() -> None:
    cfg = _trainer_config_from_options(
        **_options(
            reward_ckpt="reward",
            world_size=8,
            tp_size=4,
            rollout_tp_size=2,
        )
    )

    assert cfg.world_size == 8
    assert cfg.train_devices == list(range(8))
    assert cfg.rollout_devices == list(range(8))
    assert cfg.rollout_tp_size == 2


def test_world_size_infers_train_devices_without_separate_rollout() -> None:
    cfg = _trainer_config_from_options(
        **_options(
            reward_ckpt="reward",
            world_size=4,
            tp_size=2,
        )
    )

    assert cfg.world_size == 4
    assert cfg.train_devices == [0, 1, 2, 3]
    assert cfg.rollout_devices is None


def test_cuda_device_ranges_are_inclusive_and_composable() -> None:
    assert train_cli._parse_cuda_devices("0..8,11..13,20", "--train-devices") == [
        *range(0, 9),
        *range(11, 14),
        20,
    ]


def test_train_devices_infer_world_size() -> None:
    cfg = _trainer_config_from_options(
        **_options(
            reward_ckpt="reward",
            train_devices="0..3",
            world_size=99,
            tp_size=2,
        )
    )

    assert cfg.world_size == 4
    assert cfg.train_devices == [0, 1, 2, 3]


def test_train_tp_size_alias_is_accepted(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(train_cli, "run", lambda config: captured.append(config))

    result = CliRunner().invoke(
        train_cli.train_command,
        [
            "--backend",
            "cuda",
            "--algo",
            "sft",
            "--ckpt",
            "actor",
            "--dataset-path",
            "dataset",
            "--dataset-loader-fn",
            "examples/sft/alpaca/dataset_loader.py",
            "--train-devices",
            "0..3",
            "--train-tp-size",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured[0].world_size == 4
    assert captured[0].tp_size == 2


def test_offline_algorithm_rejects_independent_rollout_devices() -> None:
    with pytest.raises(UsageError, match="only valid for rollout-based algorithms"):
        _trainer_config_from_options(
            **_options(
                algo="sft",
                dataset_loader_fn="examples/sft/alpaca/dataset_loader.py",
                reward_fn_path=None,
                reward_ckpt=None,
                rollout_devices="2",
            )
        )


def test_training_summary_shows_independent_rollout_topology() -> None:
    cfg = _trainer_config_from_options(
        **_options(
            world_size=2,
            tp_size=2,
            train_devices="0,1",
            rollout_devices="2,3",
            rollout_tp_size=1,
            reward_ckpt="reward",
        )
    )

    summary = _format_training_config_summary(cfg)

    assert "devices       0,1" in summary
    assert "topology             world=2, tp=1, dp=2, devices=2,3" in summary
    assert "policy_sync          NCCL direct, lazy, bucket=64 MiB" in summary


def test_training_config_summary_callable_name_handles_callable_objects():
    class CallableLoss:
        def __call__(self):
            return None

    assert _callable_name(CallableLoss()) == "CallableLoss"


def test_train_command_prints_summary_before_run(monkeypatch):
    events = []

    def fake_run(config):
        events.append(("run", config.algo))

    monkeypatch.setattr(train_cli, "run", fake_run)

    result = CliRunner().invoke(
        train_cli.train_command,
        [
            "--backend",
            "cuda",
            "--algo",
            "sft",
            "--ckpt",
            "actor",
            "--dataset-path",
            "dataset",
            "--dataset-loader-fn",
            "examples/sft/alpaca/dataset_loader.py",
            "--world-size",
            "2",
            "--tp-size",
            "1",
            "--save-path",
            "out",
        ],
    )

    assert result.exit_code == 0, result.output
    output = unstyle(result.output)
    assert output.startswith("AReno training config\n")
    assert "dp_size       2" in output
    assert "save_path        out" in output
    assert "WARNING: no checkpoint output path configured" not in output
    assert events == [("run", "sft")]


def test_train_command_tunes_params_before_summary_and_run(monkeypatch):
    from areno.cli.auto_tune import AutoTuneCandidate, AutoTuneMeasurement, AutoTuneResult

    events = []

    def fake_auto_tune(config, *, mem_frac, auto_max_samples):
        events.append(("tune", config.batch_size, config.n_samples, config.mini_bs, mem_frac, auto_max_samples))
        tuned = replace(
            config,
            tp_size=2,
            batch_size=1,
            n_samples=4,
            mini_bs=2,
            max_running_prompts=4,
            adam_8bit=True,
            keep_rollout_state=False,
        )
        return AutoTuneResult(
            config=tuned,
            measurement=AutoTuneMeasurement(
                candidate=AutoTuneCandidate(
                    tp_size=2,
                    batch_size=1,
                    n_samples=4,
                    mini_bs=2,
                    max_running_prompts=4,
                    adam_8bit=True,
                    keep_rollout_state=False,
                ),
                peak_mem_frac=0.81,
                ok=True,
            ),
            measurements=(),
        )

    def fake_run(config):
        events.append(
            ("run", config.batch_size, config.n_samples, config.mini_bs, config.resolved_max_running_prompts())
        )

    monkeypatch.setattr("areno.cli.auto_tune.auto_tune_config", fake_auto_tune)
    monkeypatch.setattr(train_cli, "resolve_model_refs_for_config", lambda config: config)
    monkeypatch.setattr(train_cli, "run", fake_run)

    result = CliRunner().invoke(
        train_cli.train_command,
        [
            "--backend",
            "cuda",
            "--algo",
            "gspo",
            "--ckpt",
            "actor",
            "--dataset-path",
            "dataset",
            "--reward-ckpt",
            "reward-model",
            "--world-size",
            "2",
            "--tp-size",
            "1",
            "--tune-params",
            "--mem-frac",
            "0.82",
            "--tune-max-samples",
            "64",
        ],
    )

    assert result.exit_code == 0, result.output
    output = unstyle(result.output)
    assert "AReno parameter tune selected: tp_size=2, batch_size=1, n_samples=4, mini_bs=2" in output
    assert "adam_8bit=True, drop_rollout_state=True" in output
    assert "tp_size       2" in output
    assert "batch_size           1" in output
    assert "n_samples            4" in output
    assert "max_running_prompts  4" in output
    assert events == [("tune", 32, 8, 16, 0.82, 64), ("run", 1, 4, 2, 4)]


def test_train_command_smoke_resolves_model_ref_before_probe(monkeypatch):
    events = []

    def fake_resolve(config):
        events.append(("resolve", config.ckpt))
        config.ckpt = "/cache/actor"
        return config

    def fake_smoke(config):
        events.append(("smoke", config.ckpt))
        return SimpleNamespace(
            ok=True,
            error=None,
            peak_mem_frac=0.1,
            candidate=SimpleNamespace(
                tp_size=1,
                batch_size=1,
                n_samples=1,
                mini_bs=1,
                max_running_prompts=1,
                adam_8bit=False,
                keep_rollout_state=False,
            ),
        )

    monkeypatch.setattr(train_cli, "resolve_model_refs_for_config", fake_resolve)
    monkeypatch.setattr("areno.cli.auto_tune.smoke_infer_config", fake_smoke)

    result = CliRunner().invoke(
        train_cli.train_command,
        [
            "--backend",
            "cuda",
            "--algo",
            "gspo",
            "--ckpt",
            "actor",
            "--smoke-infer",
        ],
    )

    assert result.exit_code == 0, result.output
    assert events == [("resolve", "actor"), ("smoke", "/cache/actor")]


@pytest.mark.parametrize(
    ("algo", "extra_args", "expected_type"),
    [
        ("sft", ["--dataset-loader-fn", "examples/sft/alpaca/dataset_loader.py"], TrainerConfig),
        ("dpo", [], DPOTrainerConfig),
    ],
)
def test_train_command_smoke_train_supports_offline_algorithms(monkeypatch, algo, extra_args, expected_type):
    events = []

    def fake_resolve(config):
        events.append(("resolve", type(config), config.ckpt))
        return config

    def fake_smoke(config):
        events.append(("smoke", type(config), config.ckpt))
        return SimpleNamespace(
            ok=True,
            error=None,
            peak_mem_frac=0.1,
            candidate=SimpleNamespace(
                tp_size=1,
                batch_size=1,
                n_samples=1,
                mini_bs=1,
                max_running_prompts=1,
                adam_8bit=False,
                keep_rollout_state=False,
            ),
        )

    monkeypatch.setattr(train_cli, "resolve_model_refs_for_config", fake_resolve)
    monkeypatch.setattr("areno.cli.auto_tune.smoke_train_config", fake_smoke)
    result = CliRunner().invoke(
        train_cli.train_command,
        ["--algo", algo, "--ckpt", "actor", "--dataset-path", "dataset", "--smoke-train", *extra_args],
    )

    assert result.exit_code == 0, result.output
    assert events == [("resolve", expected_type, "actor"), ("smoke", expected_type, "actor")]


EXPECTED_HELP_SECTIONS = [
    "Basic:",
    "Rollout:",
    "Train:",
    "Checkpoint:",
    "Observability:",
]


def _help_output() -> str:
    result = CliRunner().invoke(train_cli.train_command, ["--help"])
    assert result.exit_code == 0, result.output
    return unstyle(result.output)


def test_train_help_groups_sections_in_intent_order():
    output = _help_output()

    positions = []
    for section in EXPECTED_HELP_SECTIONS:
        assert section in output, f"missing help section: {section}"
        positions.append(output.index(section))
    assert positions == sorted(positions), "help sections out of intent order"


def test_train_help_places_epochs_under_basic_not_checkpointing():
    output = _help_output()

    basic = output.index("Basic:")
    next_section = output.index("Rollout:", basic)
    epochs = output.index("--epochs", basic)
    checkpoint = output.index("Checkpoint:")

    # --epochs is a run-setup flag that belongs in Basic, not with the
    # save flags in the Checkpoint group.
    assert basic < epochs < next_section
    assert "--epochs" not in output[checkpoint:]


def test_train_help_remains_complete_and_groups_every_declared_option():
    ctx = train_cli.click.Context(train_cli.train_command)
    declared = {
        param.name
        for param in train_cli.train_command.get_params(ctx)
        if param.get_help_record(ctx) is not None and not param.name.startswith("_click_")
    }
    grouped = [name for _, names in TRAIN_OPTION_GROUPS for name in names]

    assert len(grouped) == len(set(grouped)), "an option is listed in more than one group"
    # Every declared option is grouped except the auto-added --help, which the
    # renderer keeps under a trailing catch-all so help output stays complete.
    assert set(grouped) == declared - {"help"}

    output = _help_output()
    for param in train_cli.train_command.get_params(ctx):
        if param.name.startswith("_click_"):
            continue
        record = param.get_help_record(ctx)
        if record is not None:
            assert record[0].split()[0].rstrip(",") in output, f"option dropped from help: {param.name}"


def _options(**overrides):
    defaults = dict(
        algo="gspo",
        backend="cuda",
        ckpt="actor",
        dataset_path="dataset",
        dataset_loader_fn=None,
        reward_fn_path=None,
        save_path="save",
        save_interval=10,
        tune_params=False,
        mem_frac=0.9,
        tune_max_samples=256,
        epochs=2,
        max_steps=None,
        score_micro_bs=8,
        tp_size=1,
        sequence_parallel=None,
        world_size=1,
        batch_size=2,
        n_samples=2,
        mini_bs=1,
        gradient_accumulation_steps=None,
        max_prompt_tokens=128,
        max_new_tokens=16,
        max_context_len=None,
        greedy=False,
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        max_running_prompts=None,
        lora_rank=None,
        lora_alpha=16.0,
        lora_dropout=0.0,
        lora_target_modules="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        lora_adapter_path=None,
        reference_mode="independent",
        lr=1e-6,
        min_lr=1e-7,
        lr_decay_steps=100,
        lr_decay_style="cosine",
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_8bit=False,
        unfreeze_multimodal_tower=False,
        unfreeze_multimodal_projector=False,
        multimodal_tower_lr=None,
        multimodal_tower_min_lr=None,
        multimodal_tower_lr_decay_steps=None,
        multimodal_tower_lr_decay_style=None,
        multimodal_projector_lr=None,
        multimodal_projector_min_lr=None,
        multimodal_projector_lr_decay_steps=None,
        multimodal_projector_lr_decay_style=None,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        activation_checkpointing=True,
        drop_rollout_state=False,
        eager_decode=False,
        speculative_draft_tokens=0,
        mtp_loss_scale=None,
        attn_backend="native",
        disable_thinking=False,
        metrics_log_dir=None,
        agent_fn=None,
        train_tool_results=False,
        gspo_clip_eps=3.0e-4,
        grpo_clip_eps=0.2,
        ref_ckpt=None,
        dpo_beta=0.1,
        reward_ckpt="reward-model",
        critic_ckpt=None,
        critic_lr=1e-5,
        use_kl_loss=True,
        kl_loss_coef=0.001,
        kl_loss_type="low_var_kl",
        clip_eps=0.2,
        clip_ratio_c=3.0,
        value_clip_eps=0.5,
        value_loss_coef=0.5,
        gamma=1.0,
        lam=0.95,
        critic_warmup_steps=20,
    )
    defaults.update(overrides)
    if defaults["algo"] == "sft" and "dataset_loader_fn" not in overrides:
        defaults["dataset_loader_fn"] = "examples/sft/alpaca/dataset_loader.py"
    return defaults


@pytest.mark.parametrize("fraction", [None, "0.55", "0.82"])
def test_train_cli_passes_mst_budget_and_restores_environment(monkeypatch, fraction):
    import os

    seen = []
    monkeypatch.setenv("ARENO_MST_MEM_FRAC", "0.33")
    monkeypatch.setattr(train_cli, "_trainer_config_from_options", lambda **kwargs: object())

    def run(config, options):
        seen.append(float(os.environ["ARENO_MST_MEM_FRAC"]))
        raise RuntimeError("test exit")

    monkeypatch.setattr(train_cli, "_run_train_command", run)
    result = CliRunner().invoke(train_cli.train_command, [] if fraction is None else ["--mem-frac", fraction])
    assert isinstance(result.exception, RuntimeError)
    assert seen == [0.9 if fraction is None else float(fraction)]
    assert os.environ["ARENO_MST_MEM_FRAC"] == "0.33"


def test_q4_cli_selects_online_quantization_for_mlx(tmp_path):
    loader = tmp_path / "custom_loader.py"
    loader.write_text("def load_training_dataset(path, **kwargs):\n    return []\n")
    config = _trainer_config_from_options(
        **_options(
            algo="sft",
            backend="mlx",
            world_size=1,
            tp_size=1,
            save_path="runs/online-quant",
            dataset_loader_fn=str(loader),
            lora_rank=32,
            lora_alpha=64,
            q4=True,
            reward_fn_path=None,
            reward_ckpt=None,
        )
    )
    assert config.backend_config().quantization_bits == 4
    assert config.backend_config().quantization_group_size == 64


@pytest.mark.parametrize("q4", [False, True])
def test_jev_cli_uses_offline_decision_config_and_joint_lora(tmp_path, q4):
    from areno.api.jev import JevMlxConfig, JevTrainerConfig

    loader = tmp_path / "custom_jev_loader.py"
    loader.write_text("def load_training_dataset(path, **kwargs):\n    return []\n")
    config = _trainer_config_from_options(
        **_options(
            algo="jev",
            q4=q4,
            backend="mlx",
            world_size=1,
            tp_size=1,
            save_path="runs/jev",
            dataset_loader_fn=str(loader),
            lora_rank=32,
            lora_alpha=64,
            reward_fn_path=None,
            reward_ckpt=None,
        )
    )
    assert isinstance(config, JevTrainerConfig)
    assert isinstance(config.backend_config(), JevMlxConfig)
    assert config.lora.rank == 32

    assert config.backend_config().quantization_bits == (4 if q4 else None)


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("head_lr", [None, 2e-5])
def test_jev_head_lr_reaches_backend_and_summary(backend, head_lr):
    config = _trainer_config_from_options(
        **_options(
            algo="jev",
            backend=backend,
            world_size=1,
            tp_size=1,
            save_path="runs/jev",
            lora_rank=128,
            head_lr=head_lr,
            lr=1e-6,
        )
    )
    expected = 2e-4 if head_lr is None else head_lr
    assert config.head_lr == expected
    assert config.backend_config().head_lr == expected
    assert config.optimizer_lr == 1e-6
    summary = _format_training_config_summary(config)
    assert re.search(rf"(?m)^  head_lr\s+{re.escape(str(expected))}$", summary)


@pytest.mark.parametrize("head_lr", [0, -1e-5, float("nan"), float("inf"), -float("inf")])
def test_jev_head_lr_rejects_invalid_values(head_lr):
    with pytest.raises(UsageError, match="--head-lr must be finite and positive"):
        _trainer_config_from_options(**_options(algo="jev", head_lr=head_lr))


def test_head_lr_rejects_non_jev_algorithm():
    with pytest.raises(UsageError, match="--head-lr requires --algo jev"):
        _trainer_config_from_options(**_options(algo="sft", head_lr=2e-5))


def test_jev_head_lr_cli_parsing(monkeypatch):
    captured = []
    monkeypatch.setattr(train_cli, "_run_train_command", lambda config, options: captured.append(config))
    result = CliRunner().invoke(
        train_cli.train_command,
        [
            "--algo",
            "jev",
            "--backend",
            "mlx",
            "--ckpt",
            "model",
            "--dataset-path",
            "data.parquet",
            "--save-path",
            "runs/jev",
            "--world-size",
            "1",
            "--tp-size",
            "1",
            "--lora-rank",
            "128",
            "--head-lr",
            "2e-5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured[0].mlx_config().head_lr == 2e-5


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
def test_sgl_jev_flag_selects_label_training_cpu(backend):
    from areno.api.jev.labels.config import LabelJevTrainerConfig

    config = _trainer_config_from_options(**_options(sgl_jev=True, backend=backend, q4=backend == "mlx"))
    assert isinstance(config, LabelJevTrainerConfig)
    assert config.algo == "label_jev"
    assert config.world_size == config.tp_size == 1
    if backend == "mlx":
        assert config.mlx_config().label_jev
        assert config.mlx_config().quantization_bits == 4
    else:
        assert "decision_head" not in config.cuda_config().runtime


def test_sgl_jev_rejects_conflicting_algorithm_cpu():
    with pytest.raises(UsageError, match="another training algorithm"):
        _trainer_config_from_options(**_options(sgl_jev=True, algo="sft"))


def test_sgl_jev_keeps_scalar_head_jev_distinct_cpu():
    from areno.api.jev import JevTrainerConfig

    original = _trainer_config_from_options(**_options(algo="jev"))
    label = _trainer_config_from_options(**_options(algo="jev", sgl_jev=True))
    assert isinstance(original, JevTrainerConfig) and original.algo == "jev"
    assert label.algo == "label_jev"


def test_train_config_threads_galore_options_into_optimizer_config():
    config = _trainer_config_from_options(
        **_options(galore_rank=64, galore_update_proj_gap=25, galore_scale=0.5, adam_4bit=False)
    )

    assert (config.galore_rank, config.galore_update_proj_gap, config.galore_scale) == (64, 25, 0.5)
    optimizer = config.cuda_config().optimizer
    assert (optimizer["galore_rank"], optimizer["galore_update_proj_gap"], optimizer["galore_scale"]) == (64, 25, 0.5)
    summary = _format_training_config_summary(config)
    assert re.search(r"(?m)^  galore\s+rank=64, update_proj_gap=25, scale=0.5$", summary)
    assert _trainer_config_from_options(**_options()).galore_rank is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"galore_rank": 0}, "--galore-rank must be positive"),
        ({"galore_rank": 8, "galore_update_proj_gap": 0}, "--galore-update-proj-gap must be positive"),
        ({"galore_rank": 8, "galore_scale": 0.0}, "--galore-scale must be positive"),
        ({"galore_rank": 8, "adam_8bit": True}, "cannot be combined with --adam-8bit or --adam-4bit"),
        ({"galore_rank": 8, "world_size": 2}, r"single-GPU training only \(--world-size 1 --tp-size 1\)"),
        ({"galore_rank": 8, "lora_rank": 4}, "cannot be combined with LoRA"),
        (
            {"galore_rank": 8, "optimizer_state_offload": "disk", "optimizer_state_offload_dir": "/tmp/x"},
            "--optimizer-state-offload none or cpu",
        ),
    ],
)
def test_train_config_rejects_galore_outside_supported_scope(overrides, message):
    with pytest.raises(UsageError, match=message):
        _trainer_config_from_options(**_options(**overrides))


def test_train_cli_exposes_galore_options():
    output = _help_output()

    for option in ("--galore-rank", "--galore-update-proj-gap", "--galore-scale"):
        assert option in output

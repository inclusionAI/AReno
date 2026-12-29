"""Opt-in CUDA regressions for rollout and train logprob agreement."""

import os

import pytest
import torch

from areno import Trainer
from areno.adapters.config import BAILING_V3_TARGETS, LoraConfig
from areno.api import CudaConfig, SamplingParams, TrainSequence
from areno.api.algorithms import grpo_loss_fn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native CUDA LM head")
@pytest.mark.parametrize("active", [[], [1, 3]])
def test_response_only_native_head_matches_masked_dense_gradients(active):
    from areno.engine.layers.vocab import VocabParallelLMHead
    from areno.engine.runtime.logprobs import packed_next_token_logprobs_from_hidden

    torch.manual_seed(17)
    head = VocabParallelLMHead(32, 64, dtype=torch.float32).cuda()
    head.native_projection = True
    hidden = torch.randn(1, 6, 32, device="cuda", requires_grad=True)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]], device="cuda")
    cu = torch.tensor([0, 3, 6], device="cuda")
    mask = torch.zeros(4, device="cuda", dtype=torch.bool)
    mask[active] = True
    dense = packed_next_token_logprobs_from_hidden(hidden, tokens, cu, head)
    sparse = packed_next_token_logprobs_from_hidden(hidden, tokens, cu, head, response_mask=mask)
    torch.testing.assert_close(sparse, dense.masked_fill(~mask, 0))
    inputs = (hidden, head.weight)
    expected = torch.autograd.grad(dense[mask].sum(), inputs)
    actual = torch.autograd.grad(sparse.sum(), inputs)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("model_env", ["ARENO_E2E_LING_MODEL", "ARENO_E2E_MINICPM5_1B_MODEL"])
def test_native_rollout_matches_train_logprobs(model_env, tmp_path):
    model_path = os.getenv(model_env)
    if not model_path or not torch.cuda.is_available():
        pytest.skip(f"requires CUDA and a checkpoint in {model_env}")

    config = CudaConfig(
        devices=[0],
        max_running_prompts=1,
        optimizer={"adam_8bit": True},
        runtime={"compile_model": False, "decode_graph_buckets": [1]},
    )
    _assert_rollout_logprobs(model_path, config, tmp_path, prompt_len=4096, response_len=4096, seed=635)


@pytest.mark.parametrize("qlora", [False, True], ids=["lora", "qlora"])
def test_gpt_oss_adapter_rollout_matches_train_logprobs(qlora, tmp_path):
    model_path = os.getenv("ARENO_E2E_GPT_OSS_MODEL")
    if not model_path or not torch.cuda.is_available():
        pytest.skip("requires CUDA and a GPT-OSS checkpoint in ARENO_E2E_GPT_OSS_MODEL")

    config = CudaConfig(
        devices=[0],
        max_running_prompts=1,
        sequence_parallel=False,
        runtime={"compile_model": False, "decode_graph_buckets": [1]},
        lora=LoraConfig(qlora=qlora),
    )
    # Cross both the 128-token sliding window and the first KV page boundary.
    _assert_rollout_logprobs(model_path, config, tmp_path, prompt_len=248, response_len=32, seed=635)


@pytest.mark.parametrize("routing_replay", [False, True], ids=["default-routing", "routing-replay"])
def test_ling_qlora_32k_rollout_matches_train_logprobs(routing_replay, tmp_path, monkeypatch):
    model_path = os.getenv("ARENO_E2E_LING_QLORA_MODEL")
    if not model_path or not torch.cuda.is_available():
        pytest.skip("requires CUDA and a Ling 3.0 Tiny checkpoint in ARENO_E2E_LING_QLORA_MODEL")

    monkeypatch.setenv("ARENO_MST_CHUNK_SIZE", "2048")
    config = CudaConfig(
        devices=[0],
        max_running_prompts=1,
        optimizer={"adam_8bit": True},
        runtime={"compile_model": False, "decode_graph_buckets": [1], "rollout_routing_replay": routing_replay},
        lora=LoraConfig(qlora=True, target_modules=BAILING_V3_TARGETS),
    )
    _assert_rollout_logprobs(model_path, config, tmp_path, prompt_len=32640, response_len=128, seed=2026)


def _assert_rollout_logprobs(model_path, config, tmp_path, *, prompt_len, response_len, seed):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    trainer = Trainer(1, model_path, custom_config=config, metrics_log_dir=str(tmp_path))
    trainer.init()
    try:
        tokenizer = trainer.get_tokenizer()
        prompt = tokenizer.encode(
            "Describe how to measure rainfall at a weather station. " * (prompt_len // 7 + 10),
            add_special_tokens=False,
        )[:prompt_len]
        assert len(prompt) == prompt_len
        params = SamplingParams(
            max_prompt_len=prompt_len,
            max_context_len=prompt_len + response_len,
            max_new_tokens=response_len,
            seed=seed,
            ignore_eos=True,
        )
        trainer.begin_rollout_session()
        try:
            (result,) = trainer.rollout_token_batch([prompt], 1, params)
        finally:
            trainer.end_rollout_session()
        (response,) = result.sequences
        assert len(response.resp_tokens) == len(response.resp_logprobs) == response_len
        sample = TrainSequence(
            tokens=prompt + response.resp_tokens,
            prompt_len=len(prompt),
            logprobs=[0.0] * len(prompt) + response.resp_logprobs,
            scalar_advantage=1.0,
            reward=1.0,
            eos_token_id=tokenizer.eos_token_id,
            routed_experts=response.routed_experts,
        )
        metrics = trainer.train([sample], grpo_loss_fn, mini_bs=1)
        assert metrics["response_len"] == response_len
    finally:
        trainer.close()

    (event,) = EventAccumulator(str(tmp_path)).Reload().Scalars("train/logp_abs_diff_mean")
    assert event.value == 0.0

"""Real Qwen4-35B-A3B GRPO parity with MST before and after the first update."""

import math
import os

import pytest
import torch

from areno import Trainer
from areno.adapters import LoraConfig
from areno.adapters.config import QWEN35_TARGETS
from areno.api import CudaConfig, SamplingParams, TrainSequence
from areno.api.algorithms import grpo_loss_fn


@pytest.mark.parametrize("qlora", [False, True], ids=["lora", "qlora"])
def test_qwen4_mst_rollout_train(qlora, tmp_path, monkeypatch):
    path = os.getenv("ARENO_E2E_QWEN4_MODEL")
    if not path or not torch.cuda.is_available():
        pytest.skip("set ARENO_E2E_QWEN4_MODEL to a local checkpoint on a CUDA host")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    monkeypatch.setenv("ARENO_MST_CHUNK_SIZE", "64")

    def build(lora):
        cfg = CudaConfig(
            devices=[0],
            sequence_parallel=False,
            max_running_prompts=1,
            optimizer={"adam_8bit": True, "lr": 1e-4, "min_lr": 1e-4, "lr_decay_style": "constant"},
            runtime={"compile_model": False, "activation_checkpointing": True, "decode_graph_buckets": [1]},
            lora=lora,
        )
        return Trainer(1, path, custom_config=cfg, metrics_log_dir=str(tmp_path / "metrics"))

    trainer = build(LoraConfig(rank=8, qlora=qlora, target_modules=QWEN35_TARGETS))
    trainer.init()
    try:
        tokenizer = trainer.get_tokenizer()
        message = (
            "A weather station recorded daily rainfall in millimeters for a month. "
            "The readings in chronological order were " + ", ".join(str(i % 9) for i in range(31)) + ". "
            "Explain what instrument is used to collect these measurements and how to read it."
        )
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        assert len(prompt) > 128
        print("prompt tokens", len(prompt), flush=True)
        params = SamplingParams(
            max_prompt_len=len(prompt), max_context_len=len(prompt) + 16, max_new_tokens=16, seed=635, ignore_eos=True
        )
        for step in range(2):
            trainer.begin_rollout_session()
            try:
                (result,) = trainer.rollout_token_batch([prompt], 1, params)
            finally:
                trainer.end_rollout_session()
            assert result.adapter_version == step
            (response,) = result.sequences
            assert len(response.resp_tokens) == len(response.resp_logprobs) == 16
            print("decoded", tokenizer.decode(response.resp_tokens), flush=True)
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
            print("train", step + 1, metrics, flush=True)
            assert metrics["response_len"] == 16 and metrics["adapter_version"] == step + 1
            assert math.isfinite(metrics["loss"]) and 0 < metrics["grad_norm"] < math.inf
        trainer.export_adapter(str(tmp_path / "adapter"))
        scores = trainer.score_logprobs("actor", [sample.tokens], microbatch_size=1)[0]
    finally:
        trainer.close()
    events = EventAccumulator(str(tmp_path / "metrics")).Reload().Scalars("train/logp_abs_diff_mean")
    print("logp_abs_diff_mean", [event.value for event in events], flush=True)
    assert [event.value for event in events] == [0.0, 0.0]
    restored = build(LoraConfig(adapter_path=str(tmp_path / "adapter")))
    restored.init()
    try:
        replay = restored.score_logprobs("actor", [sample.tokens], microbatch_size=1)[0]
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(replay), atol=0, rtol=0)
    finally:
        restored.close()

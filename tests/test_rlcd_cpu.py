import pytest
import torch

from areno.api.algorithms import get_algorithm
from areno.api.jev.labels.rlcd import RLCDTrainer


def test_rlcd_gradient_and_kl():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0], [1.0, 1.0]], requires_grad=True)
    actions = torch.tensor([-7.0, -1.0, -2.0, -3.0, -4.0], requires_grad=True)
    ref = torch.tensor([-4.0, -1.0, -2.0, -4.0, -4.0], requires_grad=True)
    pack = {
        "_label_questions": [
            dict(ids=[0, 1], target=[1.0, 0.0], temperature=1.0, rlcd_stage=2, samples=2, group=i // 2)
            for i in range(4)
        ],
        "packed_response_mask": torch.tensor([False, True, True, True, True]),
        "packed_seq_ids": torch.tensor([0, 0, 1, 2, 3]),
        "packed_num_sequences": 4,
        "_rlcd_actions": actions,
        "_rlcd_reference": ref,
    }
    loss, metrics = get_algorithm("rlcd").default_loss_fn(pack, logits)
    loss.backward()
    brier = (logits.softmax(-1) - torch.tensor([1.0, 0.0])).square().sum(-1)
    torch.testing.assert_close(logits.grad, torch.autograd.grad(brier.mean(), logits)[0])
    assert ref.grad is None
    assert actions.grad[0] == 0
    assert actions.grad[1] < 0 < actions.grad[2]
    assert actions.grad[3].item() == pytest.approx(0.3 * 0.04 / 4, abs=1e-8)
    torch.testing.assert_close(metrics["rlcd_brier"], brier.detach().mean())
    for q in pack["_label_questions"]:
        q["rlcd_stage"] = 1
    readout, _ = get_algorithm("rlcd").default_loss_fn(pack, logits)
    torch.testing.assert_close(readout, brier.mean())
    pack["_label_questions"][1]["group"] = 3
    with pytest.raises(ValueError, match="complete question groups"):
        get_algorithm("rlcd").default_loss_fn(pack, logits)


def test_rlcd_cli_builds_label_jev_config(tmp_path):
    from areno.api.jev.labels.config import RLCDTrainerConfig
    from areno.cli.train import _trainer_config_from_options, train_command

    args = [
        "--algo",
        "rlcd",
        "--backend",
        "cuda",
        "--ckpt",
        str(tmp_path),
        "--dataset-path",
        "train.jsonl",
        "--save-path",
        str(tmp_path),
        "--world-size",
        "1",
        "--tp-size",
        "1",
    ]
    with train_command.make_context("train", args) as ctx:
        config = _trainer_config_from_options(**ctx.params)
    assert isinstance(config, RLCDTrainerConfig)
    assert config.algo == "rlcd"
    assert get_algorithm(config.algo).resolve_trainer_cls() is RLCDTrainer

    assert get_algorithm("rlcd").requires_rollout
    assert not get_algorithm("rlcd").requires_reward
    from dataclasses import replace

    with pytest.raises(ValueError, match="at least two samples"):
        replace(config, n_samples=1)


def test_rlcd_rollout_precedes_each_train_step(tmp_path):
    from unittest.mock import Mock

    from areno.api.jev.labels.config import RLCDTrainerConfig
    from areno.api.models import RolloutResult, RolloutSequence

    class Tokenizer:
        chat_template = "test"

        def encode(self, text, **kwargs):
            return [ord(c) for c in text.replace("</think>", "!")]

        def apply_chat_template(self, messages, enable_thinking, **kwargs):
            return messages[0]["content"] + "<think>" + ("" if enable_thinking else "</think>")

    sdk = Mock()
    sdk.get_tokenizer.return_value = Tokenizer()
    sdk.rollout_token_batch.return_value = [
        RolloutResult(
            sequences=[
                RolloutSequence(resp_tokens=[23, 33], resp_logprobs=[-1.0, -2.0]),
                RolloutSequence(resp_tokens=[25, 24], resp_logprobs=[-3.0, -4.0]),
            ]
        )
    ]
    sdk.train.side_effect = [{}, {}]
    config = RLCDTrainerConfig(
        algo="rlcd",
        backend="cuda",
        ckpt=str(tmp_path),
        dataset_path="train",
        save_path=str(tmp_path),
        world_size=1,
        tp_size=1,
        batch_size=1,
        epochs=2,
        n_samples=2,
        mini_bs=2,
    )
    question = dict(type="choice", criteria={"a": "alpha", "b": "beta"})
    data = [dict(request=dict(state="test", questions={"q": question}), targets={"q": "b"})]
    RLCDTrainer(config, instance=sdk, dataset=data, reward_fn=None, loss_fn=get_algorithm("rlcd").default_loss_fn).fit()

    phases = ["begin_rollout_session", "rollout_token_batch", "end_rollout_session", "train"]
    assert [call[0] for call in sdk.method_calls if call[0] in phases] == phases * 2
    for stage, call in enumerate(sdk.train.call_args_list, 1):
        sampled, forced = call.args[0]
        assert sampled.features["label_jev"]["rlcd_stage"] == stage
        assert sampled.prompt_mask[-2:] == [False, False]
        assert forced.tokens[-3:] == [25, 24, 33]
        assert forced.prompt_mask[-3:] == [False, False, True]

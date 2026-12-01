from __future__ import annotations

import unittest
from math import log

import pytest
import torch

from areno.api.advantages import _compute_gae_python
from areno.api.backend.cuda.losses import _kl_penalty, grpo_loss_fn, gspo_loss_fn, ppo_loss_fn
from areno.api.rewards import compute_group_advantages


class AdvantageAndRewardTest(unittest.TestCase):
    """Reward and advantage tests validate normalization and GAE fallback math."""

    def test_compute_group_advantages_normalizes_rewards(self):
        """Group rewards should standardize to zero mean and unit variance."""
        advantages = compute_group_advantages([1.0, 2.0, 3.0])

        tensor = torch.tensor(advantages)
        self.assertAlmostEqual(float(tensor.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(tensor.std(unbiased=False)), 1.0, places=6)

    def test_compute_group_advantages_handles_constant_rewards(self):
        """Constant reward groups should produce zero advantages."""
        advantages = compute_group_advantages([3.0, 3.0, 3.0])

        self.assertEqual(advantages, [0.0, 0.0, 0.0])

    def test_compute_gae_python_matches_manual_terminal_reward(self):
        """The Python GAE fallback should match hand-computed terminal returns."""
        advantages, returns = _compute_gae_python([0.0, 1.0], [0.2, 0.3], gamma=1.0, lam=1.0)

        self.assertEqual(len(advantages), 2)
        self.assertAlmostEqual(advantages[1], 0.7, places=6)
        self.assertAlmostEqual(advantages[0], 0.8, places=6)
        self.assertAlmostEqual(returns[0], 1.0, places=6)
        self.assertAlmostEqual(returns[1], 1.0, places=6)

    def test_compute_gae_rejects_mismatched_lengths(self):
        """GAE requires one critic value for every reward timestep."""
        with self.assertRaisesRegex(ValueError, "one value per reward"):
            _compute_gae_python([1.0, 2.0], [0.0], gamma=1.0, lam=1.0)


class LossFunctionTest(unittest.TestCase):
    """GRPO/PPO loss tests cover canonical packed response layouts."""

    def test_grpo_packed_loss_backpropagates(self):
        """Packed GRPO should produce finite loss and gradients."""
        data_pack = {
            "packed_response_mask": torch.tensor([False, True, True]),
            "packed_seq_ids": torch.tensor([0, 0, 0]),
            "packed_num_sequences": 1,
            "packed_advantages": torch.tensor([0.0, 1.0, 1.0]),
            "packed_logprobs": torch.tensor([0.0, -0.3, -0.4]),
        }
        logprobs = torch.tensor([0.0, -0.2, -0.3], requires_grad=True)

        loss, stats = grpo_loss_fn(data_pack, logprobs)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logprobs.grad)
        self.assertIn("policy_loss", stats)

    def test_grpo_packed_loss_mask_blocks_masked_response_gradients(self):
        """Explicit loss masks should remove selected response tokens from loss."""
        data_pack = {
            "packed_response_mask": torch.tensor([False, True, False]),
            "packed_seq_ids": torch.tensor([0, 0, 0]),
            "packed_num_sequences": 1,
            "packed_advantages": torch.tensor([0.0, 1.0, 100.0]),
            "packed_logprobs": torch.tensor([0.0, -0.3, -0.4]),
        }
        logprobs = torch.tensor([0.0, -0.3, -0.4], requires_grad=True)

        loss, stats = grpo_loss_fn(data_pack, logprobs)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats["response_len"]), 1.0)
        self.assertEqual(float(logprobs.grad[0]), 0.0)
        self.assertNotEqual(float(logprobs.grad[1]), 0.0)
        self.assertEqual(float(logprobs.grad[2]), 0.0)

    def test_grpo_packed_loss_groups_tokens_by_sequence(self):
        """Packed GRPO should aggregate response tokens by sequence id."""
        data_pack = {
            "packed_response_mask": torch.tensor([True, True, True]),
            "packed_seq_ids": torch.tensor([0, 0, 1]),
            "packed_num_sequences": 2,
            "packed_advantages": torch.tensor([1.0, 1.0, -1.0]),
            "packed_logprobs": torch.tensor([-0.1, -0.2, -0.3]),
        }
        logprobs = torch.tensor([-0.1, -0.2, -0.3], requires_grad=True)

        loss, stats = grpo_loss_fn(data_pack, logprobs)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logprobs.grad)
        self.assertEqual(float(stats["response_len"]), 1.5)

    def test_ppo_packed_loss_reports_kl_and_clip_stats(self):
        """Packed PPO should emit KL and clipping diagnostics."""
        data_pack = {
            "packed_response_mask": torch.tensor([False, True, True]),
            "packed_advantages": torch.tensor([0.0, 1.0, -1.0]),
            "packed_logprobs": torch.tensor([0.0, -0.3, -0.4]),
            "packed_ref_logprobs": torch.tensor([0.0, -0.25, -0.35]),
        }
        logprobs = torch.tensor([0.0, -0.2, -0.45], requires_grad=True)

        loss, stats = ppo_loss_fn(data_pack, logprobs, use_kl_loss=True, kl_loss_coef=0.01)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logprobs.grad)
        self.assertIn("pg_clipfrac", stats)
        self.assertIn("ppo_kl", stats)

    def test_ppo_packed_loss_reports_ratio_stats(self):
        """Packed PPO should still report policy ratio metrics."""
        data_pack = {
            "packed_response_mask": torch.tensor([True, True]),
            "packed_logprobs": torch.tensor([-0.2, -0.4]),
            "packed_ref_logprobs": torch.tensor([-0.25, -0.45]),
            "packed_advantages": torch.tensor([1.0, -1.0]),
        }
        logprobs = torch.tensor([-0.1, -0.5], requires_grad=True)

        loss, stats = ppo_loss_fn(data_pack, logprobs, use_kl_loss=True, kl_loss_coef=0.01)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logprobs.grad)
        self.assertIn("ratio_mean", stats)

    def test_kl_penalty_variants_are_finite(self):
        """Supported KL penalty variants should be finite on simple inputs."""
        logprob = torch.tensor([-0.2, -0.5])
        ref = torch.tensor([-0.3, -0.4])

        for name in ("kl", "abs", "mse", "low_var_kl"):
            value = _kl_penalty(logprob, ref, name)
            self.assertTrue(torch.isfinite(value).all())
        with self.assertRaises(NotImplementedError):
            _kl_penalty(logprob, ref, "unknown")


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("algo", ["grpo", "gspo"])
def test_rollout_importance_sampling_changes_clipped_loss_and_gradient(backend, algo):
    if algo == "grpo":
        ratios = [[1.1, 1.5, 0.5, 1.3, 1.0]]
        advantages = [[1.0, 1.0, -1.0, -1.0, 100.0]]
        mask = [[1, 1, 1, 1, 0]]
        clip_eps = 0.2
        expected_loss = -0.05
        expected_grad = [-1.1 / 4, 0.0, 0.0, 1.3 / 4, 0.0]
    else:
        ratios = [[0.8, 1.8, 1.0], [1.6, 1.0, 1.0], [0.5, 1.0, 1.0]]
        advantages = [[1.0, 1.0, 100.0], [1.0, 100.0, 100.0], [-1.0, 100.0, 100.0]]
        mask = [[1, 1, 0], [1, 0, 0], [1, 0, 0]]
        clip_eps = 0.3
        expected_loss = -(1.2 + 1.3 - 0.7) / 3
        expected_grad = [-0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # A large logprob difference at every masked site must stay out of the ratio.
    rollout = [[-2.0 if valid else -1000.0 for valid in row] for row in mask]
    current = [[log(ratio) - 2.0 for ratio in row] for row in ratios]

    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")

        from areno.api.backend.mlx.losses import mlx_loss

        def loss_fn(policy, behavior):
            batch = {"response_mask": mx.array(mask), "advantages": mx.array(advantages), "old_logprobs": behavior}
            return mlx_loss(algo, batch, policy, clip_eps=clip_eps)

        current, rollout = mx.array(current), mx.array(rollout)
        loss, stats = loss_fn(current, rollout)
        policy_grad, behavior_grad = mx.grad(lambda new, old: loss_fn(new, old)[0], argnums=(0, 1))(current, rollout)
        assert behavior_grad.reshape(-1).tolist() == [0.0] * len(expected_grad)
    else:
        current = torch.tensor(current).flatten().requires_grad_()
        rollout = torch.tensor(rollout).flatten().requires_grad_()
        batch = {
            "packed_response_mask": torch.tensor(mask).flatten().bool(),
            "packed_advantages": torch.tensor(advantages).flatten(),
            "packed_seq_ids": torch.arange(len(mask)).repeat_interleave(len(mask[0])),
            "packed_num_sequences": len(mask),
            "packed_logprobs": rollout,
        }
        loss_fn = grpo_loss_fn if algo == "grpo" else gspo_loss_fn
        loss, stats = loss_fn(batch, current, clip_eps=clip_eps)
        loss.backward()
        assert rollout.grad is None
        policy_grad = current.grad

    assert loss.item() == pytest.approx(expected_loss, abs=1e-6)
    assert stats["ratio_mean"].item() == pytest.approx(1.1)
    assert policy_grad.reshape(-1).tolist() == pytest.approx(expected_grad, abs=1e-6)


if __name__ == "__main__":
    unittest.main()

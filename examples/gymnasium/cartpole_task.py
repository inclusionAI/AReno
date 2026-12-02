"""CartPole rollout functions for the Gymnasium integration."""

from __future__ import annotations

import gymnasium as gym

from areno.integrations.gymnasium import make_gymnasium_rollout


def encode_observation(observation) -> str:
    position, velocity, angle, angular_velocity = observation
    return (
        f"Cart position: {position:.3f}, velocity: {velocity:.3f}. "
        f"Pole angle: {angle:.3f}, angular velocity: {angular_velocity:.3f}. "
        "Reply with 0 to push left or 1 to push right."
    )


def decode_action(model_text: str) -> int:
    action = int(model_text.strip())
    if action not in (0, 1):
        raise ValueError(f"CartPole action must be 0 or 1, got {action}")
    return action


_run_agent, _reward_fn = make_gymnasium_rollout(
    make_env=lambda: gym.make("CartPole-v1"),
    encode_observation=encode_observation,
    decode_action=decode_action,
    max_episode_steps=128,
)


async def run_agent(ctx, batch):
    return await _run_agent(ctx, batch)


def reward_fn(record):
    return _reward_fn(record)

"""RGB Crafter rollout functions for the Gymnasium integration."""

from __future__ import annotations

import base64
import io
import re

import crafter
from PIL import Image

from areno.integrations.gymnasium import make_gymnasium_rollout


def encode_observation(observation) -> list[dict]:
    image = Image.fromarray(observation)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        {
            "type": "text",
            "text": "Choose a Crafter action and output only its integer id. Actions: "
            + ", ".join(f"{index}={name}" for index, name in enumerate(crafter.constants.actions)),
        },
    ]


def decode_action(model_text: str) -> int:
    match = re.match(r"\s*(\d+)", model_text)
    if match is None:
        raise ValueError(f"Crafter action must start with an integer id, got {model_text!r}")
    return int(match.group(1))


_run_agent, _reward_fn = make_gymnasium_rollout(
    make_env=lambda: crafter.Env(),
    encode_observation=encode_observation,
    decode_action=decode_action,
    max_episode_steps=128,
)


async def run_agent(ctx, batch):
    return await _run_agent(ctx, batch)


def reward_fn(record):
    return _reward_fn(record)

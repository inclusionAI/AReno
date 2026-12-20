"""Gymnasium environment rollouts for agentic post-training.

The integration keeps environment ownership in the rollout function while
reusing AReno's existing OpenAI-compatible proxy and explicit trajectory
types. An observation encoder may return plain text or OpenAI content parts,
which lets the same loop serve language and vision environments.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, TypeAlias

from areno.api.agentic import AgentBatch, AgentItem, AgentTrajectory, AgentTrajectoryTurn

ObservationContent: TypeAlias = str | Mapping[str, Any] | Sequence[Mapping[str, Any]]
ObservationEncoder: TypeAlias = Callable[[Any], ObservationContent]
ActionDecoder: TypeAlias = Callable[[str], Any]
EnvironmentFactory: TypeAlias = Callable[[], Any]

_EPISODE_METADATA_KEY = "_areno_gymnasium"


def make_gymnasium_rollout(
    *,
    make_env: EnvironmentFactory,
    encode_observation: ObservationEncoder,
    decode_action: ActionDecoder,
    max_episode_steps: int = 128,
    system_prompt: str | None = None,
    invalid_action_reward: float = 0.0,
) -> tuple[Callable[[Any, AgentBatch], Awaitable[AgentTrajectory]], Callable[[Any], float]]:
    """Create an AReno agent function and episode-return reward function.

    make_env is called once per prompt/sample. The rollout sends the encoded
    observation to the policy, decodes the response into an action, and
    advances the environment until termination, truncation, or
    max_episode_steps. The returned reward function scores the complete
    episode using the accumulated environment reward.

    encode_observation can return a string or OpenAI-compatible content parts
    such as [{"type": "image_url", ...}, {"type": "text", ...}].
    A decoder or environment action error ends that episode and applies
    invalid_action_reward for the invalid action.
    """

    if not callable(make_env):
        raise TypeError("make_env must be callable")
    if not callable(encode_observation):
        raise TypeError("encode_observation must be callable")
    if not callable(decode_action):
        raise TypeError("decode_action must be callable")
    if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be a positive integer")

    async def run_agent(ctx, batch: AgentBatch) -> AgentTrajectory:
        """Run one independent environment episode for every batch sample."""

        try:
            import httpx
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Gymnasium rollout requires openai and httpx. Install them with pip install openai httpx."
            ) from exc

        items = list(batch.iter_samples())
        max_connections = max(len(items), ctx.max_running_prompts)
        http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
            timeout=httpx.Timeout(900.0, connect=30.0),
        )
        client = AsyncOpenAI(
            base_url=ctx.get_base_url(),
            api_key=ctx.api_key,
            http_client=http_client,
            max_retries=0,
        )

        async def request_chat(messages: list[dict[str, Any]]) -> Any:
            return await client.chat.completions.create(
                model="policy",
                messages=messages,
                stream=False,
            )

        tasks = [
            asyncio.create_task(
                _run_episode(
                    item=item,
                    make_env=make_env,
                    encode_observation=encode_observation,
                    decode_action=decode_action,
                    max_episode_steps=max_episode_steps,
                    system_prompt=system_prompt,
                    invalid_action_reward=float(invalid_action_reward),
                    request_chat=request_chat,
                )
            )
            for item in items
        ]
        try:
            episodes = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await client.close()

        turns = [turn for episode in episodes for turn in episode]
        return AgentTrajectory(turns=turns)

    def reward_fn(record: Any) -> float:
        """Return the accumulated reward recorded by a Gymnasium episode."""

        source_record = getattr(record, "source_record", None)
        if not isinstance(source_record, Mapping):
            raise ValueError("Gymnasium reward requires a RewardRecord with source_record metadata")
        episode_metadata = source_record.get(_EPISODE_METADATA_KEY)
        if not isinstance(episode_metadata, Mapping) or "episode_return" not in episode_metadata:
            raise ValueError("Gymnasium reward requires a trajectory produced by make_gymnasium_rollout")
        return float(episode_metadata["episode_return"])

    return run_agent, reward_fn


async def _run_episode(
    *,
    item: AgentItem,
    make_env: EnvironmentFactory,
    encode_observation: ObservationEncoder,
    decode_action: ActionDecoder,
    max_episode_steps: int,
    system_prompt: str | None,
    invalid_action_reward: float,
    request_chat: Callable[[list[dict[str, Any]]], Awaitable[Any]],
) -> list[AgentTrajectoryTurn]:
    """Run one episode and return one trainable turn per policy request."""

    env = make_env()
    episode_item = replace(item, record=dict(item.record), input_tokens=list(item.input_tokens))
    messages: list[dict[str, Any]] = []
    turns: list[AgentTrajectoryTurn] = []
    episode_return = 0.0
    terminated = False
    truncated = False
    invalid_action = False
    steps = 0

    try:
        observation = _reset_environment(env, episode_item.record)
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        while steps < max_episode_steps and not (terminated or truncated):
            messages.append(
                {
                    "role": "user",
                    "content": _observation_content(
                        encode_observation(observation),
                        prompt=episode_item.prompt if steps == 0 else None,
                    ),
                }
            )
            turn_messages = list(messages)
            response = await request_chat(turn_messages)
            response_text = _response_text(response)
            turn = AgentTrajectoryTurn(item=episode_item, messages=turn_messages, response=response)
            turns.append(turn)
            if turn.filtered:
                truncated = True
                break
            messages.append({"role": "assistant", "content": response_text})

            try:
                action = decode_action(response_text)
                _validate_action(env, action)
                observation, reward, terminated, truncated = _step_environment(env, action)
                episode_return += float(reward)
                steps += 1
            except (IndexError, ValueError):
                invalid_action = True
                episode_return += invalid_action_reward
                break

        if not terminated and not truncated and not invalid_action and steps >= max_episode_steps:
            truncated = True
    finally:
        _close_environment(env)
        episode_item.record[_EPISODE_METADATA_KEY] = {
            "episode_return": float(episode_return),
            "steps": steps,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "invalid_action": bool(invalid_action),
        }

    return turns


def _reset_environment(env: Any, record: Mapping[str, Any]) -> Any:
    """Reset an environment, using an optional per-sample seed and options."""

    seed = record.get("seed")
    options = record.get("reset_options")
    if seed is None and options is None:
        result = env.reset()
    else:
        kwargs = {}
        if seed is not None:
            kwargs["seed"] = int(seed)
        if options is not None:
            if not isinstance(options, Mapping):
                raise TypeError("reset_options must be a mapping")
            kwargs["options"] = dict(options)
        result = env.reset(**kwargs)
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
        return result[0]
    return result


def _step_environment(env: Any, action: Any) -> tuple[Any, float, bool, bool]:
    """Normalize the Gymnasium five-value step result."""

    result = env.step(action)
    if not isinstance(result, tuple):
        raise TypeError("Gymnasium env.step() must return a tuple")
    if len(result) == 5:
        observation, reward, terminated, truncated, _info = result
        return observation, float(reward), bool(terminated), bool(truncated)
    if len(result) == 4:
        observation, reward, done, _info = result
        return observation, float(reward), bool(done), False
    raise TypeError("Gymnasium env.step() must return 5 values")


def _validate_action(env: Any, action: Any) -> None:
    """Reject actions outside an environment's declared action space."""

    action_space = getattr(env, "action_space", None)
    contains = getattr(action_space, "contains", None)
    if callable(contains) and not contains(action):
        raise ValueError(f"decoded action is outside the environment action space: {action!r}")


def _close_environment(env: Any) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def _observation_content(observation: ObservationContent, *, prompt: str | None) -> str | list[dict[str, Any]]:
    """Build a user message from a text or multimodal observation."""

    prefix = f"{prompt}\n\nObservation:" if prompt else "Observation:"
    if isinstance(observation, str):
        return f"{prefix}\n{observation}"
    if isinstance(observation, Mapping):
        parts = [dict(observation)]
    elif isinstance(observation, Sequence) and not isinstance(observation, (str, bytes, bytearray)):
        parts = [dict(part) for part in observation]
    else:
        raise TypeError("encode_observation must return a string or OpenAI content parts")
    return [{"type": "text", "text": prefix}, *parts]


def _response_text(response: Any) -> str:
    """Extract assistant text from an OpenAI-compatible chat response."""

    choices = response.get("choices") if isinstance(response, Mapping) else getattr(response, "choices", None)
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, Mapping) else getattr(choice, "message", None)
    content = message.get("content") if isinstance(message, Mapping) else getattr(message, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return "".join(
            str(part.get("text", "")) if isinstance(part, Mapping) else str(getattr(part, "text", ""))
            for part in content
        )
    return str(content)


__all__ = [
    "ActionDecoder",
    "EnvironmentFactory",
    "ObservationContent",
    "ObservationEncoder",
    "make_gymnasium_rollout",
]

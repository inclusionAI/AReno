import asyncio
from types import SimpleNamespace

import pytest

from areno.api.agentic import AgentBatch
from areno.api.rewards import RewardRecord
from areno.integrations.gymnasium import (
    _observation_content,
    _run_episode,
    make_gymnasium_rollout,
)


class _Discrete:
    def __init__(self, n):
        self.n = n

    def contains(self, value):
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < self.n


class _EpisodeEnv:
    def __init__(self, transitions):
        self.action_space = _Discrete(2)
        self._transitions = list(transitions)
        self.actions = []
        self.seed = None
        self.closed = False

    def reset(self, *, seed=None, options=None):
        del options
        self.seed = seed
        self.actions.clear()
        return "initial", {"seed": seed}

    def step(self, action):
        self.actions.append(action)
        observation, reward, terminated, truncated = self._transitions[len(self.actions) - 1]
        return observation, reward, terminated, truncated, {}

    def close(self):
        self.closed = True


class _IndexErrorEnv(_EpisodeEnv):
    def step(self, action):
        del action
        raise IndexError("action index out of range")


def _item(record=None):
    return next(
        AgentBatch(
            records=[record or {}],
            prompts=["Choose an action."],
            input_tokens=[[1, 2]],
            n_samples=1,
        ).iter_samples()
    )


def _response(text, token):
    return {
        "choices": [{"message": {"content": text}}],
        "areno": {
            "input_tokens": [1, 2],
            "response_tokens": [token],
            "response_logprobs": [-0.1],
        },
    }


def _filtered_response():
    return {
        "choices": [{"message": {"content": ""}}],
        "areno": {
            "input_tokens": [],
            "response_tokens": [],
            "response_logprobs": [],
            "filtered": True,
        },
    }


def _requester(texts):
    responses = iter((_response(text, index + 10) for index, text in enumerate(texts)))
    messages = []

    async def request_chat(current_messages):
        messages.append(current_messages)
        return next(responses)

    return request_chat, messages


def _metadata(turn):
    return turn.item.record["_areno_gymnasium"]


def test_rollout_accumulates_final_step_reward_and_closes_environment():
    env = _EpisodeEnv(
        [
            ("after one", 1.0, False, False),
            ("after two", 2.5, True, False),
        ]
    )
    request_chat, messages = _requester(["0", "1"])

    turns = asyncio.run(
        _run_episode(
            item=_item({"seed": 17}),
            make_env=lambda: env,
            encode_observation=lambda value: value,
            decode_action=lambda text: int(text),
            max_episode_steps=4,
            system_prompt="Use the action space.",
            invalid_action_reward=-3.0,
            request_chat=request_chat,
        )
    )

    assert len(turns) == 2
    assert env.actions == [0, 1]
    assert env.seed == 17
    assert env.closed
    assert _metadata(turns[-1]) == {
        "episode_return": 3.5,
        "steps": 2,
        "terminated": True,
        "truncated": False,
        "invalid_action": False,
    }
    assert messages[0][0] == {"role": "system", "content": "Use the action space."}
    assert messages[0][-1]["content"] == "Choose an action.\n\nObservation:\ninitial"
    assert messages[1][-1]["content"] == "Observation:\nafter one"
    assert messages[1][-2] == {"role": "assistant", "content": "0"}


def test_native_gymnasium_cartpole_uses_fixed_seed_and_actions():
    gym = pytest.importorskip("gymnasium")

    async def request_chat(_messages):
        return _response("0", 10)

    reference_env = gym.make("CartPole-v1")
    observation, _ = reference_env.reset(seed=23)
    reference_observations = [
        ",".join(f"{value:.6f}" for value in observation),
    ]
    reference_return = 0.0
    for _ in range(2):
        observation, reward, terminated, truncated, _ = reference_env.step(0)
        reference_return += reward
        reference_observations.append(",".join(f"{value:.6f}" for value in observation))
        if terminated or truncated:
            break
    reference_env.close()

    turns = asyncio.run(
        _run_episode(
            item=_item({"seed": 23}),
            make_env=lambda: gym.make("CartPole-v1"),
            encode_observation=lambda observation: ",".join(f"{value:.6f}" for value in observation),
            decode_action=int,
            max_episode_steps=2,
            system_prompt=None,
            invalid_action_reward=0.0,
            request_chat=request_chat,
        )
    )

    assert len(turns) == 2
    assert [turn.messages[-1]["content"].split("Observation:\n")[-1] for turn in turns] == reference_observations[:-1]
    assert _metadata(turns[-1])["episode_return"] == reference_return
    assert _metadata(turns[-1])["steps"] == 2
    assert _metadata(turns[-1])["truncated"] is True


def test_crafter_rgb_adapter_uses_same_rollout_contract():
    crafter = pytest.importorskip("crafter")
    from examples.gymnasium.crafter_task import decode_action, encode_observation

    async def request_chat(_messages):
        return _response("0", 10)

    turns = asyncio.run(
        _run_episode(
            item=_item(),
            make_env=crafter.Env,
            encode_observation=encode_observation,
            decode_action=int,
            max_episode_steps=1,
            system_prompt=None,
            invalid_action_reward=0.0,
            request_chat=request_chat,
        )
    )

    content = turns[0].messages[-1]["content"]
    assert content[0] == {"type": "text", "text": "Choose an action.\n\nObservation:"}
    assert content[1]["type"] == "image_url"
    assert _metadata(turns[0])["steps"] == 1
    assert decode_action("5<|im_end|>") == 5


def test_rollout_marks_wrapper_limit_as_truncation():
    env = _EpisodeEnv(
        [
            ("after one", 1.0, False, False),
            ("after two", 2.0, False, False),
            ("after three", 3.0, False, False),
        ]
    )
    request_chat, _ = _requester(["0", "0", "0"])

    turns = asyncio.run(
        _run_episode(
            item=_item(),
            make_env=lambda: env,
            encode_observation=lambda value: value,
            decode_action=lambda text: int(text),
            max_episode_steps=2,
            system_prompt=None,
            invalid_action_reward=0.0,
            request_chat=request_chat,
        )
    )

    assert len(turns) == 2
    assert _metadata(turns[-1])["episode_return"] == 3.0
    assert _metadata(turns[-1])["truncated"] is True
    assert _metadata(turns[-1])["terminated"] is False


def test_proxy_context_limit_truncates_without_invalid_action():
    env = _EpisodeEnv([("after one", 1.0, False, False)])
    request_chat, _ = _requester(["0"])

    async def request_then_filter(messages):
        if len(messages) == 1:
            return await request_chat(messages)
        return _filtered_response()

    turns = asyncio.run(
        _run_episode(
            item=_item(),
            make_env=lambda: env,
            encode_observation=lambda value: value,
            decode_action=lambda text: int(text),
            max_episode_steps=4,
            system_prompt=None,
            invalid_action_reward=-1.0,
            request_chat=request_then_filter,
        )
    )

    assert len(turns) == 2
    assert turns[-1].filtered is True
    assert _metadata(turns[-1])["episode_return"] == 1.0
    assert _metadata(turns[-1])["truncated"] is True
    assert _metadata(turns[-1])["invalid_action"] is False


def test_invalid_action_is_recorded_and_gets_configured_reward():
    env = _EpisodeEnv([("never reached", 10.0, True, False)])
    request_chat, _ = _requester(["invalid"])

    turns = asyncio.run(
        _run_episode(
            item=_item(),
            make_env=lambda: env,
            encode_observation=lambda value: value,
            decode_action=lambda text: 7,
            max_episode_steps=2,
            system_prompt=None,
            invalid_action_reward=-2.0,
            request_chat=request_chat,
        )
    )

    assert len(turns) == 1
    assert env.actions == []
    assert _metadata(turns[0])["episode_return"] == -2.0
    assert _metadata(turns[0])["invalid_action"] is True


def test_environment_index_error_is_recorded_as_invalid_action():
    request_chat, _ = _requester(["0"])

    turns = asyncio.run(
        _run_episode(
            item=_item(),
            make_env=lambda: _IndexErrorEnv([]),
            encode_observation=lambda value: value,
            decode_action=int,
            max_episode_steps=1,
            system_prompt=None,
            invalid_action_reward=-1.0,
            request_chat=request_chat,
        )
    )

    assert _metadata(turns[0])["invalid_action"] is True
    assert _metadata(turns[0])["episode_return"] == -1.0


def test_episode_records_are_isolated_between_samples():
    environments = []
    original_record = {"seed": 1}

    def make_env():
        reward = len(environments) + 1.0
        env = _EpisodeEnv([("done", reward, True, False)])
        environments.append(env)
        return env

    async def request_chat(_messages):
        return _response("0", 10)

    async def run():
        items = list(
            AgentBatch(
                records=[original_record],
                prompts=["same prompt"],
                input_tokens=[[1]],
                n_samples=2,
            ).iter_samples()
        )
        assert items[0].record is items[1].record
        episodes = await asyncio.gather(
            *(
                _run_episode(
                    item=item,
                    make_env=make_env,
                    encode_observation=lambda value: value,
                    decode_action=lambda text: int(text),
                    max_episode_steps=2,
                    system_prompt=None,
                    invalid_action_reward=0.0,
                    request_chat=request_chat,
                )
                for item in items
            )
        )
        return episodes

    episodes = asyncio.run(run())

    first_record = episodes[0][0].item.record
    second_record = episodes[1][0].item.record
    assert [env.seed for env in environments] == [1, 1]
    assert first_record is not second_record
    assert first_record["_areno_gymnasium"]["episode_return"] == 1.0
    assert second_record["_areno_gymnasium"]["episode_return"] == 2.0
    assert "_areno_gymnasium" not in original_record


@pytest.mark.parametrize("failure", ["request", "cancel"])
def test_run_agent_closes_all_environments_before_client(monkeypatch, failure):
    openai = pytest.importorskip("openai")
    environments = []
    client_closed = []

    def make_env():
        env = _EpisodeEnv([])
        environments.append(env)
        return env

    async def run():
        both_started = asyncio.Event()
        requests = 0

        class Client:
            def __init__(self, **kwargs):
                self.http_client = kwargs["http_client"]
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

            async def create(self, **kwargs):
                nonlocal requests
                requests += 1
                first_request = requests == 1
                if requests == 2:
                    both_started.set()
                await both_started.wait()
                if first_request and failure == "request":
                    raise RuntimeError("policy request failed")
                await asyncio.Event().wait()

            async def close(self):
                assert all(env.closed for env in environments)
                await self.http_client.aclose()
                client_closed.append(True)

        monkeypatch.setattr(openai, "AsyncOpenAI", Client)
        run_agent, _ = make_gymnasium_rollout(
            make_env=make_env,
            encode_observation=str,
            decode_action=int,
        )
        context = SimpleNamespace(
            max_running_prompts=2,
            api_key="test",
            get_base_url=lambda: "http://localhost:1/v1",
        )
        batch = AgentBatch(records=[{}], prompts=["Choose an action."], input_tokens=[[1]], n_samples=2)
        task = asyncio.create_task(run_agent(context, batch))
        await both_started.wait()
        if failure == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError, match="policy request failed"):
                await task
        assert len(environments) == 2
        assert all(env.closed for env in environments)
        assert client_closed == [True]

    asyncio.run(run())


def test_multimodal_observation_preserves_content_parts():
    content = _observation_content(
        [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
        prompt="Choose an action.",
    )

    assert content == [
        {"type": "text", "text": "Choose an action.\n\nObservation:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]


def test_reward_fn_returns_episode_return():
    _, reward_fn = make_gymnasium_rollout(
        make_env=lambda: _EpisodeEnv([]),
        encode_observation=str,
        decode_action=int,
        max_episode_steps=1,
    )
    record = RewardRecord(
        prompt="p",
        completion="0",
        source_record={"_areno_gymnasium": {"episode_return": 4.25}},
    )

    assert reward_fn(record) == 4.25


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_max_episode_steps_must_be_positive_integer(value):
    with pytest.raises(ValueError, match="positive integer"):
        make_gymnasium_rollout(
            make_env=lambda: _EpisodeEnv([]),
            encode_observation=str,
            decode_action=int,
            max_episode_steps=value,
        )

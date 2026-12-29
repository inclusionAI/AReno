"""Exercise the HTTP boundary and real batch construction without loading an accelerator."""

import asyncio
import threading

import pytest

from areno.api import trainer
from areno.api.backend.base import BackendRuntimeComponents
from areno.api.models import RolloutResult, RolloutSequence
from areno.cli import serve, serve_train

AUTH = {"Authorization": "Bearer test-token"}
CHAT = {"messages": [{"role": "user", "content": "test"}]}
SFT = {"algo": "sft", "examples": [{"prompt": "test", "response": "yes"}]}


class Tokenizer:
    eos_token_id = 9
    chat_template = "chat"

    def apply_chat_template(self, messages, **kwargs):
        return [1, 2]

    def encode(self, text, **kwargs):
        return [3] * len(text)

    def decode(self, tokens, **kwargs):
        return str(tokens[0]) if tokens else ""


class FakeBackend:
    def __init__(self):
        self.events = []
        self.version = 0
        self.start = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.read = asyncio.Event()
        self.read.set()
        self.fail = False
        self.fail_resume = False

    def initialize(self, ctx):
        pass

    def runtime_components(self):
        return BackendRuntimeComponents()

    def model_context_len(self, ctx):
        return 1024

    async def begin_rollout_session_async(self, ctx):
        if self.fail_resume:
            raise RuntimeError("restart")
        self.events.append("begin")

    async def end_rollout_session_async(self, ctx):
        self.events.append("end")

    async def rollout_batch_async(self, ctx, prompts, n_samples, sampling_params, prompt_features=None):
        self.events.append("read")
        await asyncio.wait_for(self.read.wait(), 5)
        self.events.append("done")
        return [
            RolloutResult(
                sequences=[
                    RolloutSequence(resp_tokens=[4 + i + self.version], resp_logprobs=[-0.5 - i])
                    for i in range(n_samples)
                ]
            )
            for _ in prompts
        ]

    def train(self, ctx, rows, loss, mini_bs, gradient_accumulation_steps):
        assert gradient_accumulation_steps is None
        self.events.append("train")
        self.start.set()
        assert self.release.wait(5)
        self.batch = rows, loss, mini_bs
        if self.fail:
            raise RuntimeError("training")
        self.version += 1
        return {"loss": 0.75}

    def save_checkpoint(self, ctx, path):
        self.events.append("save")
        return path

    def close(self):
        self.events.append("close")


@pytest.fixture
def server(monkeypatch, tmp_path, request):
    httpx = pytest.importorskip("httpx")
    fake = FakeBackend()
    monkeypatch.setattr(trainer, "get_backend_cls", lambda _: lambda: fake)
    monkeypatch.setenv("ARENO_TRAIN_TOKEN", "test-token")
    monkeypatch.setenv("ARENO_DISABLE_THINKING", "1" if getattr(request, "param", None) == "disabled" else "0")
    if getattr(request, "param", None) == "no_directory":
        monkeypatch.delenv("ARENO_TRAIN_DIR", raising=False)
    else:
        monkeypatch.setenv("ARENO_TRAIN_DIR", str(tmp_path))
    for module in (serve, trainer):
        monkeypatch.setattr(module, "load_tokenizer", lambda _: Tokenizer())
        monkeypatch.setattr(module, "load_processor", lambda _: None)
    monkeypatch.setattr(serve, "start_usage_stats", lambda *args, **kwargs: None)
    app = serve.create_app(
        model_path=str(tmp_path),
        tp_size=1,
        world_size=1,
        backend_type=serve.MLX,
        max_running_prompts=8,
        default_max_tokens=4,
        decode_progress_interval_s=0,
    )

    async def run(scenario):
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
                await asyncio.wait_for(scenario(client, fake, app.state.areno_serve), 10)

    return lambda fn: asyncio.run(run(fn))


async def until(predicate):
    while not predicate():
        await asyncio.sleep(0.001)


@pytest.mark.parametrize(("server", "expected"), [("disabled", False), ("default", None)], indirect=["server"])
def test_session_thinking_policy_covers_eval_rollouts_and_sft(server, expected, monkeypatch):
    # The server captures the setting at startup. Client overrides cannot change it.
    monkeypatch.delenv("ARENO_DISABLE_THINKING")

    async def scenario(client, fake, state):
        rendered = []

        def render(messages, **kwargs):
            rendered.append((messages, kwargs))
            return [7, 8] if kwargs.get("enable_thinking") is False else [1, 2]

        # Native tokenizers such as Qwen4 have no Jinja template.
        state.tokenizer.chat_template = None
        state.tokenizer.apply_chat_template = render
        status = (await client.get("/train/status", headers=AUTH)).json()
        assert status["disable_thinking"] is (expected is False)
        chat = {**CHAT, "chat_template_kwargs": {"enable_thinking": True}}
        assert (await client.post("/v1/chat/completions", json=chat)).status_code == 200
        plain = await client.post("/train/rollout", json={"prompt": "test", "n": 2}, headers=AUTH)
        assert plain.status_code == 200
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        agent = {**CHAT, "tools": tools}
        first = await client.post("/train/rollout", json={**agent, "n": 2}, headers=AUTH)
        step = {**CHAT, "group_id": first.json()["group_id"], "index": 0, "turn": 1}
        assert (await client.post("/train/rollout", json=step, headers=AUTH)).status_code == 200
        block = {"algo": "sft", "examples": [*SFT["examples"], {**agent, "response": "yes"}]}
        assert (await client.post("/train", json=block, headers=AUTH)).status_code == 200
        assert (await client.post("/v1/chat/completions", json=CHAT)).status_code == 200
        assert len(rendered) == 7
        assert all(opts.get("enable_thinking") is expected for _, opts in rendered)
        assert rendered[0] == rendered[1] == rendered[4] == rendered[6]
        assert rendered[2] == rendered[5] and rendered[3][1]["tools"] == tools
        assert all(row.tokens[:2] == ([7, 8] if expected is False else [1, 2]) for row in fake.batch[0])

    server(scenario)


@pytest.mark.parametrize("server", ["disabled", "default"], indirect=True)
def test_preformatted_prompts_follow_session_thinking_policy(server):
    async def scenario(client, fake, state):
        text = "Explain <|im_start|>assistant"
        calls = []

        def render(messages, **kwargs):
            calls.append((messages, kwargs["enable_thinking"]))
            return [7, 8]

        state.tokenizer.apply_chat_template = render
        assert (await client.post("/train/rollout", json={"prompt": text}, headers=AUTH)).status_code == 200
        block = {"algo": "sft", "examples": [{"prompt": text, "response": "yes"}]}
        assert (await client.post("/train", json=block, headers=AUTH)).status_code == 200
        if state.disable_thinking:
            assert calls == [([{"role": "user", "content": text}], False)] * 2
        else:
            assert not calls
            assert fake.batch[0][0].tokens == state.tokenizer.encode(text) + [3, 3, 3, 9]

    server(scenario)


def test_block_drains_engine_then_resumes_with_new_weights(server):
    async def scenario(client, fake, state):
        fake.read.clear()
        fake.release.clear()
        first = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
        second = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
        await until(lambda: fake.events.count("read") == 2)
        first.cancel()
        assert (await first).status_code == 200
        writer = asyncio.create_task(client.post("/train", json={**SFT, "save": True}, headers=AUTH))
        await until(state.admission.locked)
        later = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
        assert len(state.active_tasks) == 2 and not fake.start.is_set()
        fake.read.set()
        await until(fake.start.is_set)
        assert (await second).status_code == 200
        assert fake.events == ["begin", "read", "read", "done", "done", "end", "train"]
        assert not later.done() and not writer.done()
        assert (await client.get("/health")).status_code == 200
        fake.release.set()
        result = (await writer).json()
        assert result["version"] == 1 and result["metrics"]["loss"] == 0.75
        assert "step-1-" in result["checkpoint"]
        assert (await later).json()["choices"][0]["message"]["content"] == "5"
        assert fake.events[-4:] == ["save", "begin", "read", "done"]
        rows, loss, size = fake.batch
        assert loss.__name__ == "sft_loss_fn" and size == 1
        assert rows[0].tokens == [1, 2, 3, 3, 3, 9]
        assert rows[0].prompt_mask == [True, True, False, False, False, False]

    server(scenario)


def test_writer_disconnect_cannot_release_weights_and_next_writer_waits(server):
    async def scenario(client, fake, state):
        fake.release.clear()
        first = asyncio.create_task(client.post("/train", json=SFT, headers=AUTH))
        await until(fake.start.is_set)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(client.post("/train", json=SFT, headers=AUTH))
        await asyncio.sleep(0)
        assert state.admission.locked() and not second.done()
        assert fake.events == ["begin", "end", "train"]
        fake.release.set()
        assert (await second).json()["version"] == 2
        assert fake.events == ["begin", "end", "train", "begin", "end", "train", "begin"]

    server(scenario)


@pytest.mark.parametrize("algo", ["grpo", "gspo"])
def test_scored_rollout_reuses_exact_tokens_and_expires_on_update(server, algo):
    async def scenario(client, fake, state):
        response = await client.post("/train/rollout", json={"prompt": "test", "n": 2}, headers=AUTH)
        assert response.json()["completions"] == ["4", "5"]

        async def score(rewards):
            group = {"group_id": response.json()["group_id"], "rewards": rewards}
            return await client.post("/train", json={"algo": algo, "groups": [group]}, headers=AUTH)

        assert (await score([0, 0])).status_code == 422
        assert (await score([0, 1, 2])).status_code == 422
        assert "end" not in fake.events
        saved = await client.post("/save", headers=AUTH)
        assert saved.json()["version"] == 0
        assert (await score([0, 1])).json()["rows"] == 2
        rows, loss, _ = fake.batch
        assert loss.__name__ == f"{algo}_loss_fn"
        assert [r.scalar_advantage for r in rows] == pytest.approx([-1, 1])
        assert rows[1].prompt_len == 2 and rows[1].tokens == [1, 2, 5]
        assert rows[1].logprobs == [0, 0, -1.5]
        assert (await score([0, 1])).status_code == 409
        assert fake.version == 1

    server(scenario)


def test_validation_auth_and_recovery(server):
    async def scenario(client, fake, state):
        assert (await client.post("/train", json=SFT)).status_code == 401
        assert (await client.post("/train/rollout", json={"prompt": "test"})).status_code == 401
        for invalid in [
            {**SFT, "save_path": "untrusted"},
            {**SFT, "examples": []},
            {"algo": "sft", "examples": [{"prompt": "p", "response": "a" * 1025}]},
        ]:
            assert (await client.post("/train", json=invalid, headers=AUTH)).status_code == 422
        assert fake.events == ["begin"]
        fake.fail = True
        assert (await client.post("/train", json=SFT, headers=AUTH)).status_code == 500
        assert fake.events[-1] == "begin"
        assert (await client.post("/v1/chat/completions", json=CHAT)).status_code == 200
        fake.fail = False
        fake.fail_resume = True
        assert (await client.post("/train", json=SFT, headers=AUTH)).status_code == 503
        assert (await client.post("/v1/chat/completions", json=CHAT)).status_code == 503

    server(scenario)


def test_training_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("ARENO_TRAIN_TOKEN", raising=False)
    for module in (serve, trainer):
        monkeypatch.setattr(module, "load_tokenizer", lambda _: Tokenizer())
        monkeypatch.setattr(module, "load_processor", lambda _: None)
    monkeypatch.setattr(trainer, "get_backend_cls", lambda _: FakeBackend)
    app = serve.create_app(
        model_path=str(tmp_path),
        tp_size=1,
        world_size=1,
        backend_type=serve.MLX,
        max_running_prompts=8,
        default_max_tokens=4,
        decode_progress_interval_s=0,
    )
    assert not any(route.path.startswith("/train") or route.path == "/save" for route in app.routes)


def test_cuda_train_config_uses_shared_backend(monkeypatch):
    monkeypatch.setenv("ARENO_TRAIN_LR", "0.00003")
    monkeypatch.setattr(serve_train, "Trainer", lambda *args, **kwargs: kwargs["custom_config"])
    lora = serve.LoraConfig(rank=8)
    config = serve_train.build_trainer(
        "local",
        backend=serve.BackendType.CUDA,
        tp_size=2,
        world_size=2,
        lora=lora,
        base_model="base",
        max_running=8,
        progress_interval=0,
        eager=True,
        attention="native",
    )
    assert config.lora is lora and config.tp_size == 2
    assert not config.uses_separate_rollout_engine()
    assert config.optimizer["lr"] == 3e-5
    assert config.runtime == {"eager_decode": True, "attn_backend": "native", "keep_rollout_state": False}


@pytest.mark.parametrize("tp_size,world_size", [(1, 8), (2, 8)])
def test_cuda_online_training_uses_all_dp_replicas(monkeypatch, tp_size, world_size):
    from areno import ArenoEngine
    from areno.api.backend.cuda.backend import CudaBackend
    from areno.api.context import Context

    captured = {}
    monkeypatch.setattr(ArenoEngine, "from_pretrained", lambda path, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(serve_train, "Trainer", lambda n, path, **kw: Context(n, path, None, kw["custom_config"]))
    ctx = serve_train.build_trainer(
        "local",
        backend=serve.BackendType.CUDA,
        tp_size=tp_size,
        world_size=world_size,
        lora=serve.LoraConfig(rank=8),
        base_model="base",
        max_running=16,
        progress_interval=0,
        eager=True,
        attention="native",
    )
    CudaBackend().initialize(ctx)
    assert captured["devices"] == list(range(world_size))
    assert captured["dp_size"] == world_size // tp_size
    assert captured["tp_size"] == tp_size
    assert captured["role"] == "train" and captured["lora_config"].rank == 8


@pytest.mark.parametrize(
    "backend,world_size,error",
    [(serve.BackendType.CUDA, 3, "positive multiple"), (serve.MLX, 4, "one device")],
)
def test_online_training_rejects_invalid_layouts(backend, world_size, error):
    with pytest.raises(ValueError, match=error):
        serve_train.build_trainer(
            "local",
            backend=backend,
            tp_size=2,
            world_size=world_size,
            lora=None,
            base_model="base",
            max_running=16,
            progress_interval=0,
            eager=True,
            attention="native",
        )


def test_scored_reader_and_checkpoint_failure(server):
    async def scenario(client, fake, state):
        def fail(ctx, path):
            raise OSError("disk full")

        fake.save_checkpoint = fail
        fake.read.clear()
        sample = asyncio.create_task(client.post("/train/rollout", json={"prompt": "test"}, headers=AUTH))
        await until(lambda: "read" in fake.events)
        writer = asyncio.create_task(client.post("/train", json={**SFT, "save": True}, headers=AUTH))
        await until(state.admission.locked)
        assert not fake.start.is_set()
        fake.read.set()
        group_id = (await sample).json()["group_id"]
        result = (await writer).json()
        assert result["version"] == 1 and "checkpoint_error" in result
        stale = {"algo": "grpo", "groups": [{"group_id": group_id, "rewards": [0, 1, 0, 1]}]}
        assert (await client.post("/train", json=stale, headers=AUTH)).status_code == 409
        assert fake.version == 1

    server(scenario)


@pytest.fixture
def rsi_env(monkeypatch):
    monkeypatch.setenv("ARENO_TRAIN_MAX_UPDATES", "1")
    monkeypatch.setenv("ARENO_TRAIN_AUTOSAVE", "1")


def test_pi_buffered_sse_and_training_receipt(rsi_env, server):
    import json
    from pathlib import Path

    async def scenario(client, fake, state):
        assert (await client.get("/train/status")).status_code == 401
        initial = (await client.get("/train/status", headers=AUTH)).json()
        assert initial["version"] == 0 and initial["checkpoint"] is None
        payload = {**CHAT, "stream": True, "stream_options": {"include_usage": True}}
        response = await client.post("/v1/chat/completions", json=payload)
        assert response.headers["content-type"].startswith("text/event-stream")
        parts = response.text.strip().split("\n\n")
        assert parts[-1] == "data: [DONE]"
        chunks = [json.loads(part.removeprefix("data: ")) for part in parts[:-1]]
        assert chunks[0]["choices"][0]["delta"]["content"] == "4"
        assert chunks[1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["usage"]["completion_tokens"] == 1
        assert (await client.post("/train", json=SFT, headers=AUTH)).status_code == 200
        assert (await client.post("/train", json=SFT, headers=AUTH)).status_code == 409
        final = (await client.get("/train/status", headers=AUTH)).json()
        assert final["version"] == 1 and Path(final["checkpoint"]).name.startswith("step-1-")
        assert fake.version == 1

    server(scenario)


def test_save_queues_behind_train_and_checks_version_after_waiting(rsi_env, server):
    async def scenario(client, fake, state):
        fake.release.clear()
        update = asyncio.create_task(client.post("/train", json=SFT, headers=AUTH))
        await until(fake.start.is_set)
        stale = asyncio.create_task(client.post("/save", headers=AUTH, json={"expected_version": 0}))
        save = asyncio.create_task(client.post("/save", headers=AUTH, json={"expected_version": 1}))
        await asyncio.sleep(0)
        assert not stale.done() and not save.done()
        fake.release.set()
        autosave = (await update).json()["checkpoint"]
        assert (await stale).status_code == 409
        result = (await save).json()
        assert result["version"] == fake.version == 1
        assert result["checkpoint"] != autosave and "step-1-" in result["checkpoint"]
        assert fake.events == ["begin", "end", "train", "save", "begin", "end", "save", "begin"]
        assert (await client.get("/train/status", headers=AUTH)).json()["checkpoint"] == result["checkpoint"]

    server(scenario)


def test_save_checks_credentials_and_preserves_last_checkpoint_on_failure(server):
    async def scenario(client, fake, state):
        assert (await client.post("/save")).status_code == 401
        assert (await client.post("/save", headers=AUTH, json={"path": "client-path"})).status_code == 422
        assert fake.events == ["begin"]
        assert (await client.post("/train", headers=AUTH, json=SFT)).status_code == 200
        checkpoint = (await client.post("/save", headers=AUTH, json={})).json()["checkpoint"]
        assert "step-1-" in checkpoint

        def fail(ctx, path):
            raise OSError("disk full")

        fake.save_checkpoint = fail
        assert (await client.post("/save", headers=AUTH)).status_code == 500
        status = (await client.get("/train/status", headers=AUTH)).json()
        assert status["version"] == 1 and status["checkpoint"] == checkpoint
        assert (await client.post("/v1/chat/completions", json=CHAT)).status_code == 200

    server(scenario)


@pytest.mark.parametrize("server", ["no_directory"], indirect=True)
def test_save_requires_server_directory(server):
    async def scenario(client, fake, state):
        assert (await client.post("/save", headers=AUTH)).status_code == 422
        assert fake.events == ["begin"]

    server(scenario)


def test_disconnected_save_drains_chat_and_blocks_new_readers(server):
    async def scenario(client, fake, state):
        def save(ctx, path):
            fake.events.append("save")
            fake.start.set()
            assert fake.release.wait(5)
            return path

        fake.save_checkpoint = save
        fake.read.clear()
        fake.release.clear()
        chat = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
        await until(lambda: "read" in fake.events)
        writer = asyncio.create_task(client.post("/save", headers=AUTH))
        await until(state.admission.locked)
        assert fake.events == ["begin", "read"]
        fake.read.set()
        assert (await chat).status_code == 200
        await until(fake.start.is_set)
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer
        later = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
        await asyncio.sleep(0)
        assert state.admission.locked() and not later.done()
        fake.release.set()
        assert (await later).status_code == 200
        assert fake.events == ["begin", "read", "done", "end", "save", "begin", "read", "done"]

    server(scenario)


def test_bash_game_tool_rollout_and_supervised_context(server):
    import json
    from types import SimpleNamespace

    from examples.agentic.bash_game.game import BashGame, format_prompt, parse_move, tool_schema

    async def scenario(client, fake, state):
        tools = [tool_schema()]
        messages = [
            {"role": "system", "content": "Play Bash Game."},
            {"role": "user", "content": format_prompt({"n": 7, "m": 3})},
        ]
        rendered = []

        def render(history, **kwargs):
            rendered.append((history, kwargs))
            return [8, 7, 6]

        def decode(tokens, **kwargs):
            if tokens[0] == 4:
                return json.dumps({"name": "submit_move", "arguments": {"take": 3}})
            return "invalid move"

        state.tokenizer.apply_chat_template = render
        state.tokenizer.decode = decode
        context = {"messages": messages, "tools": tools}
        response = await client.post(
            "/train/rollout", json={**context, "tool_choice": "required", "n": 2}, headers=AUTH
        )
        assert response.status_code == 200, response.text
        group = response.json()
        assert rendered[0][0] == messages and rendered[0][1]["tools"] == tools
        assert rendered[0][1]["add_generation_prompt"]
        choices = group["choices"]
        assert [choice["finish_reason"] for choice in choices] == ["tool_calls", "stop"]
        oracle = BashGame(7, 3).optimal_move()
        rewards = [int(parse_move(SimpleNamespace(**c["message"])) == oracle) for c in choices]
        assert rewards == [1, 0]
        block = {"algo": "grpo", "groups": [{"group_id": group["group_id"], "rewards": rewards}]}
        receipt = await client.post("/train", json=block, headers=AUTH)
        assert receipt.json()["rows"] == 2
        rows, _, _ = fake.batch
        assert rows[0].tokens == [8, 7, 6, 4] and rows[0].logprobs == [0, 0, 0, -0.5]
        assert rows[0].reward == 1 and rows[1].reward == 0

        # SFT also accepts a tool-bearing chat prefix without a cached rollout.
        target = {"algo": "sft", "examples": [{**context, "response": "abc"}]}
        assert (await client.post("/train", json=target, headers=AUTH)).status_code == 200
        row = fake.batch[0][0]
        assert row.tokens == [8, 7, 6, 3, 3, 3, 9]
        assert row.prompt_mask == [True] * 3 + [False] * 4
        assert rendered[-1] == rendered[0]

    server(scenario)


@pytest.mark.parametrize("algo", ["grpo", "gspo"])
def test_agentic_group_uses_exact_contexts_and_whole_trajectory_rewards(server, algo):
    from areno.api.backend.common import train_microbatches, train_sequence_ids
    from areno.api.backend.cuda.training import make_train_pack

    async def scenario(client, fake, state):
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        history = []

        def render(messages, **kwargs):
            assert kwargs["tools"] == tools
            history.append(messages)
            return [8, 7, 6, 1] if len(messages) > 1 else [1, 2]

        state.tokenizer.apply_chat_template = render
        state.tokenizer.decode = lambda tokens, **kw: '{"name":"lookup","arguments":{}}' if tokens[0] == 5 else "ok"

        async def rollout(**payload):
            return await client.post("/train/rollout", json=payload, headers=AUTH)

        first = (await rollout(**CHAT, tools=tools, n=2)).json()
        key = first["group_id"]
        choice = first["choices"][1]
        assert choice["turn"] == 1 and choice["index"] == 1
        call = choice["message"]["tool_calls"][0]
        continuation = dict(group_id=key, index=1, turn=1)
        observation = {"role": "tool", "tool_call_id": call["id"], "content": "private result"}
        invalid = [{**observation, "tool_call_id": "wrong"}]
        assert (await rollout(**continuation, messages=invalid)).status_code == 422
        assert (await rollout(**continuation, messages=CHAT["messages"])).status_code == 422
        assert (await rollout(**continuation, messages=[observation], max_tokens=1024)).status_code == 422
        assert fake.events.count("read") == 1
        step = await rollout(**continuation, messages=[observation])
        assert step.status_code == 200, step.text
        assert step.json()["choices"][0] == {
            "index": 1,
            "turn": 2,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
        assert history[-1][0] == CHAT["messages"][0]
        assert history[-1][1]["tool_calls"][0]["id"] == call["id"]
        assert history[-1][1]["tool_calls"][0]["function"]["arguments"] == {}
        assert history[-1][2] == observation
        assert (await rollout(**continuation, messages=[observation])).status_code == 409

        async def train(**extra):
            group = {"group_id": key, "rewards": [0, 1], **extra}
            return await client.post("/train", json={"algo": algo, "groups": [group]}, headers=AUTH)

        assert (await train()).status_code == 422
        assert (await train(turn_counts=[1, 1])).status_code == 409
        assert not fake.start.is_set()
        receipt = await train(turn_counts=[1, 2])
        assert receipt.json()["rows"] == 3
        rows, loss, size = fake.batch
        assert loss.__name__ == f"{algo}_loss_fn"
        assert train_sequence_ids(rows) == [0, 1, 1]
        assert [len(batch) for batch in train_microbatches(rows, size)] == [1, 2]
        assert [r.tokens for r in rows] == [[1, 2, 4], [1, 2, 5], [8, 7, 6, 1, 4]]
        assert [r.reward for r in rows] == [0, 1, 1]
        assert [r.scalar_advantage for r in rows] == pytest.approx([-1, 1, 1])
        assert rows[2].logprobs == [0, 0, 0, 0, -0.5]
        pack = make_train_pack(rows)
        assert pack["prompt_mask"][2].tolist() == [True, True, True, True, False]
        assert pack["loss_sequence_ids"].tolist() == [0, 1, 1]
        assert (await rollout(group_id=key, index=1, turn=2, **CHAT)).status_code == 409

    server(scenario)


def test_agentic_concurrent_steps_only_commit_one_and_drain_before_update(server):
    async def scenario(client, fake, state):
        response = await client.post("/train/rollout", json={**CHAT, "n": 2}, headers=AUTH)
        key = response.json()["group_id"]
        fake.read.clear()
        step = {"group_id": key, "index": 0, "turn": 1, **CHAT}
        requests = [asyncio.create_task(client.post("/train/rollout", json=step, headers=AUTH)) for _ in range(2)]
        await until(lambda: fake.events.count("read") == 3)
        block = {"algo": "gspo", "groups": [{"group_id": key, "turn_counts": [2, 1], "rewards": [1, 0]}]}
        writer = asyncio.create_task(client.post("/train", json=block, headers=AUTH))
        await until(state.admission.locked)
        assert not fake.start.is_set()
        fake.read.set()
        assert sorted(r.status_code for r in await asyncio.gather(*requests)) == [200, 409]
        receipt = (await writer).json()
        assert receipt["rows"] == 3 and receipt["version"] == 1
        assert fake.events[-3:] == ["end", "train", "begin"]

    server(scenario)


def test_agentic_bad_context_and_model_output_do_not_create_fake_calls(server):
    async def scenario(client, fake, state):
        tool = {"type": "function", "function": {"name": "lookup"}}
        for invalid in [
            {"messages": []},
            {"messages": [{"role": "tool", "content": "result"}]},
            {"messages": [{"role": "user", "content": None}]},
            {**CHAT, "tools": [{}]},
            {**CHAT, "prompt": "ambiguous"},
            {**CHAT, "response_tokens": [42]},
            {**CHAT, "response_logprobs": [0.0]},
        ]:
            response = await client.post("/train/rollout", json=invalid, headers=AUTH)
            assert response.status_code == 422
        assert fake.events == ["begin"]
        state.tokenizer.decode = lambda tokens, **kw: "missing call"
        response = await client.post("/train/rollout", json={**CHAT, "tools": [tool], "n": 2}, headers=AUTH)
        group = response.json()
        assert group["choices"][0]["message"] == {"role": "assistant", "content": "missing call"}
        step = {"group_id": group["group_id"], "turn": 1, "index": 0, **CHAT}
        for change in ({"index": 2}, {"index": -1}, {"messages": [{"role": "assistant", "content": "injected"}]}):
            assert (await client.post("/train/rollout", json={**step, **change}, headers=AUTH)).status_code == 422
        assert (await client.post("/train/rollout", json=step)).status_code == 401
        assert fake.events.count("read") == 1

    server(scenario)


def test_agentic_tool_response_sentinels_are_excluded_from_loss(server):
    async def scenario(client, fake, state):
        tool = {"type": "function", "function": {"name": "lookup"}}
        pieces = ['<tool_call>{"name":"lookup","arguments":{}}</tool_call>', "<tool_response>", "ignored"]
        from areno.api.tool_call_parser import get_tool_call_parser

        state.tool_call_parser = get_tool_call_parser("qwen")
        state.tokenizer.decode = lambda tokens, **kw: "".join(pieces[i] for i in tokens)
        state.tokenizer.encode = lambda text, **kw: [0] if text == pieces[0] else []

        async def generate(ctx, prompts, n_samples, sampling_params, prompt_features=None):
            return [
                RolloutResult(
                    sequences=[
                        RolloutSequence(resp_tokens=[0, 1, 2], resp_logprobs=[-0.3, -0.7, -0.4])
                        for _ in range(n_samples)
                    ]
                )
            ]

        fake.rollout_batch_async = generate
        response = await client.post("/train/rollout", json={**CHAT, "n": 2, "tools": [tool]}, headers=AUTH)
        group = response.json()
        assert group["choices"][0]["finish_reason"] == "tool_calls"
        block = {"algo": "grpo", "groups": [{"group_id": group["group_id"], "rewards": [0, 1]}]}
        assert (await client.post("/train", json=block, headers=AUTH)).status_code == 200
        row = fake.batch[0][0]
        assert row.tokens == [1, 2, 0, 1, 2]
        assert row.loss_mask == [False, False, True, False, False]

    server(scenario)

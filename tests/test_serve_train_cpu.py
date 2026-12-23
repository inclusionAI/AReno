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

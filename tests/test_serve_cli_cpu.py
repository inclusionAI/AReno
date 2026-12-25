from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
import uvicorn
from click.testing import CliRunner

from areno.adapters import LoraConfig
from areno.api.tokenizer import configure_chat_template_enable_thinking
from areno.api.tool_call_parser import QwenToolCallParser
from areno.cli import dashboard_registry
from areno.cli import serve as serve_mod
from areno.engine.config import ModelConfig


@pytest.fixture(autouse=True)
def local_serve_defaults(monkeypatch):
    monkeypatch.setattr(serve_mod, "default_backend_type", lambda: serve_mod.BackendType.CUDA)
    monkeypatch.setattr(serve_mod, "load_processor", lambda path: None)


def test_create_app_passes_eager_decode_runtime_config(monkeypatch):
    captured = {}

    class FakeEngine:
        config = SimpleNamespace(model=SimpleNamespace(max_position_embeddings=1024))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args
            captured["runtime_config"] = kwargs["runtime_config"]
            captured["base_model_name_or_path"] = kwargs["base_model_name_or_path"]
            captured["role"] = kwargs["role"]
            return cls()

    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(serve_mod, "ArenoEngine", FakeEngine)

    serve_mod.create_app(
        model_path="model",
        tp_size=1,
        world_size=1,
        max_running_prompts=4,
        default_max_tokens=16,
        decode_progress_interval_s=0.0,
        eager_decode=True,
        attn_backend="native",
        base_model_name_or_path="org/base",
    )

    assert captured["runtime_config"].eager_decode is True
    assert captured["runtime_config"].attn_backend == "native"
    assert captured["base_model_name_or_path"] == "org/base"
    assert captured["role"] == "rollout"


def test_create_app_can_disable_chat_template_thinking(monkeypatch):
    class FakeEngine:
        config = SimpleNamespace(model=SimpleNamespace(max_position_embeddings=1024))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args, kwargs
            return cls()

    tokenizer = _ToolAwareTokenizer()
    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: tokenizer)
    monkeypatch.setattr(serve_mod, "ArenoEngine", FakeEngine)

    app = serve_mod.create_app(
        model_path="model",
        tp_size=1,
        world_size=1,
        max_running_prompts=4,
        default_max_tokens=16,
        decode_progress_interval_s=0.0,
        attn_backend="native",
        chat_template_enable_thinking=False,
    )

    assert serve_mod._encode_messages(
        app.state.areno_serve.tokenizer, [serve_mod.ChatMessage(role="user", content="hi")]
    )
    assert tokenizer.calls[0][1]["enable_thinking"] is False


@pytest.mark.parametrize("attn_backend", ["native", "flash"])
def test_npu_serve_preserves_attention_choice_without_coordinator_probes(monkeypatch, attn_backend):
    import importlib

    captured = {}

    class FakeEngine:
        config = SimpleNamespace(model=SimpleNamespace(max_position_embeddings=1024))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            captured.update(kwargs)
            return cls()

    def unexpected_probe(*args, **kwargs):
        pytest.fail("NPU FlashAttention availability must be checked on the selected worker device")

    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(serve_mod, "ArenoEngine", FakeEngine)
    monkeypatch.setattr(serve_mod, "flash_attention_unsupported_gpu_reason", unexpected_probe)
    monkeypatch.setattr(importlib.import_module("areno.accel.flash_attention"), "import_module", unexpected_probe)
    serve_mod.create_app(
        model_path="model",
        backend_type=serve_mod.BackendType.NPU,
        tp_size=2,
        world_size=4,
        max_running_prompts=4,
        default_max_tokens=16,
        decode_progress_interval_s=0,
        attn_backend=attn_backend,
    )
    assert captured["runtime_config"].attn_backend == attn_backend
    assert captured["runtime_config"].device_type == "npu"
    assert captured["role"] == "rollout"


def test_create_app_falls_back_to_native_for_flash_unsupported_model(monkeypatch):
    captured = {}

    class FakeEngine:
        config = SimpleNamespace(model=SimpleNamespace(max_position_embeddings=1024))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args
            captured["runtime_config"] = kwargs["runtime_config"]
            return cls()

    model_config = ModelConfig(
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=16,
        vocab_size=32,
        head_dim=512,
    )
    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(serve_mod, "ArenoEngine", FakeEngine)
    monkeypatch.setattr(serve_mod, "config_from_hf", lambda model_path: model_config)
    monkeypatch.setattr(serve_mod, "flash_attention_unsupported_gpu_reason", lambda devices: None)

    with pytest.warns(RuntimeWarning, match="qk head dim 512.*attn_backend='native'.*slower"):
        serve_mod.create_app(
            model_path="model",
            tp_size=1,
            world_size=1,
            max_running_prompts=4,
            default_max_tokens=16,
            decode_progress_interval_s=0.0,
            attn_backend="flash",
        )

    assert captured["runtime_config"].attn_backend == "native"


def _mtp_model_config(num_nextn_predict_layers: int) -> ModelConfig:
    return ModelConfig(
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=16,
        vocab_size=32,
        num_nextn_predict_layers=num_nextn_predict_layers,
    )


def test_create_app_passes_speculative_draft_tokens(monkeypatch):
    captured = {}

    class FakeEngine:
        config = SimpleNamespace(model=SimpleNamespace(max_position_embeddings=1024))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args
            captured["runtime_config"] = kwargs["runtime_config"]
            return cls()

    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(serve_mod, "ArenoEngine", FakeEngine)
    monkeypatch.setattr(serve_mod, "config_from_hf", lambda model_path: _mtp_model_config(1))
    monkeypatch.setattr(serve_mod, "flash_attention_unsupported_gpu_reason", lambda devices: None)

    serve_mod.create_app(
        model_path="model",
        tp_size=1,
        world_size=1,
        max_running_prompts=4,
        default_max_tokens=16,
        decode_progress_interval_s=0.0,
        attn_backend="flash",
        speculative_draft_tokens=2,
    )

    assert captured["runtime_config"].speculative_draft_tokens == 2


def test_create_app_rejects_speculative_without_mtp_layers(monkeypatch):
    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(serve_mod, "config_from_hf", lambda model_path: _mtp_model_config(0))
    monkeypatch.setattr(serve_mod, "flash_attention_unsupported_gpu_reason", lambda devices: None)

    with pytest.raises(ValueError, match="num_nextn_predict_layers=0"):
        serve_mod.create_app(
            model_path="model",
            tp_size=1,
            world_size=1,
            max_running_prompts=4,
            default_max_tokens=16,
            decode_progress_interval_s=0.0,
            attn_backend="flash",
            speculative_draft_tokens=2,
        )


def test_create_app_rejects_speculative_on_native_attention(monkeypatch):
    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda model_path: SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(serve_mod, "config_from_hf", lambda model_path: _mtp_model_config(1))

    with pytest.raises(ValueError, match="requires the flash attention backend"):
        serve_mod.create_app(
            model_path="model",
            tp_size=1,
            world_size=1,
            max_running_prompts=4,
            default_max_tokens=16,
            decode_progress_interval_s=0.0,
            attn_backend="native",
            speculative_draft_tokens=2,
        )


def test_serve_speculative_draft_tokens_defaults_to_off():
    option = next(param for param in serve_mod.serve_command.params if param.name == "speculative_draft_tokens")

    assert option.default == 0


def test_serve_default_max_running_prompts_is_16():
    option = next(param for param in serve_mod.serve_command.params if param.name == "max_running_prompts")

    assert option.default == 16


def test_serve_default_model_hub_is_modelscope():
    option = next(param for param in serve_mod.serve_command.params if param.name == "model_hub")

    assert option.default == "modelscope"


@pytest.mark.parametrize(
    ("prompt_len", "max_model_len", "max_new_tokens", "expected_max_prompt_len"),
    [
        (16, 262144, 1024, serve_mod._DEFAULT_MAX_PROMPT_LEN),
        (16, 2048, 1024, 1024),
        (5000, 262144, 1024, 5000),
    ],
)
def test_serve_request_rollout_caps_kv_cache_prompt_budget(
    prompt_len, max_model_len, max_new_tokens, expected_max_prompt_len
):
    captured = {}

    class FakeEngine:
        async def generate_rollout_async(self, prompts, *, sampling_params, **kwargs):
            del sampling_params
            captured.update(kwargs)
            return SimpleNamespace(
                response_ids=[[2] for _ in prompts],
                finish_reason=["stop" for _ in prompts],
            )

    state = SimpleNamespace(
        engine=FakeEngine(),
        max_model_len=max_model_len,
        max_running_prompts=4,
        tokenizer=_TokenTokenizer({2: "ok"}),
        model_path="model",
        tool_call_parser=QwenToolCallParser(),
        default_max_tokens=1024,
    )
    app = SimpleNamespace(state=SimpleNamespace(areno_serve=state, decode_progress_interval_s=0.0))
    request = serve_mod.ChatCompletionRequest(messages=[serve_mod.ChatMessage(role="user", content="hi")])

    async def run():
        item = serve_mod.PendingRequest(
            request=request,
            prompt=list(range(prompt_len)),
            prompt_features=None,
            key=serve_mod.BatchKey(
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seed=None,
                stop_token_ids=(),
                eos_token_id=None,
            ),
            future=asyncio.get_running_loop().create_future(),
        )
        return await serve_mod._run_request_rollout(app, item)

    response = asyncio.run(run())
    assert response.choices[0].message["content"] == "ok"
    assert captured["max_prompt_len"] == expected_max_prompt_len


@pytest.mark.parametrize("failure", [None, "rollout", "position_limit"])
def test_serve_run_once_uses_chat_rollout_and_releases_engine(monkeypatch, tmp_path, failure):
    events = []
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 32, "target_modules": ["q_proj"]}),
        encoding="utf-8",
    )

    class Tokenizer(_ToolAwareTokenizer):
        eos_token_id = 9

        def decode(self, token_ids, *, skip_special_tokens=False):
            assert token_ids == [2, 3]
            return "13, 21"

    class FakeEngine:
        config = SimpleNamespace(model=SimpleNamespace(max_position_embeddings=1024, learned_position_embeddings=True))

        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            assert model_path == "resolved/model"
            assert kwargs["base_model_name_or_path"] == "org/model"
            assert kwargs["lora_config"].adapter_path == str(tmp_path)
            assert kwargs["lora_config"].rank == 32
            return cls()

        async def begin_rollout_session_async(self):
            events.append("begin")

        async def generate_rollout_async(self, prompts, *, sampling_params, **kwargs):
            events.append("generate")
            assert prompts == [[1]]
            assert kwargs["max_new_tokens"] == 1000
            assert sampling_params.temperature == 0.7
            assert sampling_params.top_p == 0.8
            assert sampling_params.top_k == 20
            if failure == "rollout":
                raise RuntimeError("rollout failed")
            return SimpleNamespace(response_ids=[[2, 3]], finish_reason=["stop"])

        async def end_rollout_session_async(self):
            events.append("end")

        def close(self):
            events.append("close")

    def unexpected_http_service(*args, **kwargs):
        pytest.fail("--run-once must not start or register an HTTP server")

    tokenizer = Tokenizer()
    monkeypatch.setattr(serve_mod, "load_tokenizer", lambda path: tokenizer)
    monkeypatch.setattr(serve_mod, "resolve_model_ref", lambda path, *, model_hub: "resolved/model")
    monkeypatch.setattr(serve_mod, "ArenoEngine", FakeEngine)
    stats = SimpleNamespace(
        record_serving_request=lambda: events.append("record"),
        close=lambda: events.append("close_stats"),
    )
    monkeypatch.setattr(serve_mod, "start_usage_stats", lambda *args, **kwargs: stats)
    monkeypatch.setattr(uvicorn, "run", unexpected_http_service)
    monkeypatch.setattr(dashboard_registry, "register_dashboard_job", unexpected_http_service)

    result = CliRunner().invoke(
        serve_mod.serve_command,
        [
            "--run-once",
            "--prompt",
            "Continue the sequence: 1, 1, 2, 3, 5, 8,",
            "--model-path",
            "org/model",
            "--attn-backend",
            "native",
            "--lora-adapter-path",
            str(tmp_path),
            "--default-max-tokens",
            "1024" if failure == "position_limit" else "1000",
            "--temperature",
            "0.7",
            "--top-p",
            "0.8",
            "--top-k",
            "20",
        ],
    )

    assert tokenizer.calls[0][0] == [{"role": "user", "content": "Continue the sequence: 1, 1, 2, 3, 5, 8,"}]
    if failure == "position_limit":
        assert events == ["begin", "end", "close", "close_stats"], result.exception
        assert result.exit_code == 1
        assert "1024-token position table" in str(result.exception)
    elif failure == "rollout":
        assert events == ["begin", "generate", "end", "close", "close_stats"], result.exception
        assert result.exit_code == 1
        assert str(result.exception) == "rollout failed"
    else:
        assert events == ["begin", "generate", "record", "end", "close", "close_stats"], result.exception
        assert result.exit_code == 0, result.exception
        assert result.output == "13, 21\n"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--run-once"], "requires a non-empty --prompt"),
        (["--run-once", "--prompt", " "], "requires a non-empty --prompt"),
        (["--prompt", "hi"], "require --run-once"),
        (["--top-k", "20"], "require --run-once"),
        (["--run-once", "--prompt", "hi", "--sgl-jev"], "cannot be combined with JEV options"),
    ],
)
def test_serve_run_once_rejects_invalid_options_before_model_load(monkeypatch, args, message):
    def unexpected_model_load(*args, **kwargs):
        pytest.fail("CLI must validate --run-once options before resolving the model")

    monkeypatch.setattr(serve_mod, "resolve_model_ref", unexpected_model_load)

    result = CliRunner().invoke(serve_mod.serve_command, ["--model-path", "org/model", *args])

    assert result.exit_code == 2
    assert message in result.output


def test_mlx_serve_runtime_receives_peft_lora_config(monkeypatch):
    captured = {}

    class FakeTrainer:
        def __init__(self, world_size, model_path, *, backend_type, custom_config):
            captured.update(
                world_size=world_size,
                model_path=model_path,
                backend_type=backend_type,
                custom_config=custom_config,
            )

        def init(self):
            pass

        def get_tokenizer(self):
            return SimpleNamespace()

        def get_processor(self):
            return None

        def model_context_len(self):
            return 1024

    lora = LoraConfig(rank=4, alpha=8)
    monkeypatch.setattr(serve_mod, "Trainer", FakeTrainer)

    runtime = serve_mod._create_serve_runtime(
        model_path="resolved/model",
        backend_type=serve_mod.MLX,
        tp_size=1,
        world_size=1,
        max_running_prompts=4,
        decode_progress_interval_s=0.5,
        eager_decode=False,
        attn_backend="native",
        lora=lora,
        base_model_name_or_path="org/model",
    )

    assert isinstance(runtime, serve_mod._MlxServeRuntime)
    assert captured["backend_type"] == serve_mod.MLX
    assert captured["custom_config"].lora is lora
    assert captured["custom_config"].base_model_name_or_path == "org/model"


def test_chat_completion_request_defaults_match_sampling_params():
    request = serve_mod.ChatCompletionRequest(messages=[serve_mod.ChatMessage(role="user", content="hi")])

    assert request.temperature == 1.0
    assert request.top_p == 1.0
    assert request.top_k == -1


def test_serve_response_reuses_tool_call_parser():
    tokenizer = _TokenTokenizer(
        {1: "<tool_call>", 2: '{"name":"choose_move","arguments":{"direction":"left"}}', 3: "</tool_call>"}
    )
    request = serve_mod.ChatCompletionRequest(
        model="areno",
        messages=[serve_mod.ChatMessage(role="user", content="choose")],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "choose_move",
                    "parameters": {
                        "type": "object",
                        "properties": {"direction": {"type": "string", "enum": ["left", "right"]}},
                    },
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "choose_move"}},
    )

    response = serve_mod._build_response_from(
        tokenizer,
        "model",
        QwenToolCallParser(),
        request,
        [10, 11],
        [[1, 2, 3]],
        ["stop"],
    )

    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message["content"] is None
    assert choice.message["tool_calls"][0]["function"]["name"] == "choose_move"
    assert '"direction":"left"' in choice.message["tool_calls"][0]["function"]["arguments"]


def test_serve_text_response_preserves_decoded_content():
    class ThinkTokenizer:
        def decode(self, token_ids, *, skip_special_tokens=False):
            del token_ids
            if skip_special_tokens:
                return "plan the answer</think>\n\nFinal answer"
            return "plan the answer</think>\n\nFinal answer<|im_end|>"

    request = serve_mod.ChatCompletionRequest(
        model="areno",
        messages=[serve_mod.ChatMessage(role="user", content="describe")],
    )

    response = serve_mod._build_response_from(
        ThinkTokenizer(),
        "model",
        QwenToolCallParser(),
        request,
        [10, 11],
        [[1, 2, 3]],
        ["stop"],
    )

    choice = response.choices[0]
    assert "reasoning_content" not in choice.message
    assert choice.message["content"] == "plan the answer</think>\n\nFinal answer"


def test_serve_usage_counts_prompt_tokens_once_for_multiple_completions():
    tokenizer = _TokenTokenizer({1: "a", 2: "b", 3: "c"})
    request = serve_mod.ChatCompletionRequest(
        model="areno",
        messages=[serve_mod.ChatMessage(role="user", content="hi")],
        n=2,
    )
    prompt = [10, 11]

    response = serve_mod._build_response_from(
        tokenizer,
        "model",
        QwenToolCallParser(),
        request,
        prompt,
        [[1, 2], [2, 3]],
        ["stop", "stop"],
    )

    assert len(response.choices) == 2
    assert response.usage.prompt_tokens == len(prompt)
    assert response.usage.completion_tokens == 4
    assert response.usage.total_tokens == len(prompt) + 4


def test_serve_tool_call_response_does_not_attach_reasoning_content():
    tokenizer = _TokenTokenizer(
        {
            1: "<think>block the fork</think>",
            2: "<tool_call>",
            3: '{"name":"choose_move","arguments":{"direction":"left"}}',
            4: "</tool_call>",
        }
    )
    request = serve_mod.ChatCompletionRequest(
        model="areno",
        messages=[serve_mod.ChatMessage(role="user", content="choose")],
        tools=[
            {
                "type": "function",
                "function": {"name": "choose_move"},
            }
        ],
        tool_choice={"type": "function", "function": {"name": "choose_move"}},
    )

    response = serve_mod._build_response_from(
        tokenizer,
        "model",
        QwenToolCallParser(),
        request,
        [10, 11],
        [[1, 2, 3, 4]],
        ["stop"],
    )

    choice = response.choices[0]
    assert choice.message["content"] is None
    assert "reasoning_content" not in choice.message
    assert choice.message["tool_calls"][0]["function"]["name"] == "choose_move"


def test_serve_chat_template_receives_tools_and_tool_messages():
    tokenizer = _ToolAwareTokenizer()
    messages = [
        serve_mod.ChatMessage(role="user", content="choose"),
        serve_mod.ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call-1", "type": "function", "function": {"name": "choose_move", "arguments": "{}"}}],
        ),
        serve_mod.ChatMessage(role="tool", content="{}", tool_call_id="call-1", name="choose_move"),
    ]
    tools = [{"type": "function", "function": {"name": "choose_move"}}]

    assert serve_mod._encode_messages(tokenizer, messages, tools=tools) == [3]
    rendered_messages, rendered_kwargs = tokenizer.calls[0]
    assert rendered_kwargs["tools"] == tools
    assert rendered_messages[1]["content"] == ""
    assert rendered_messages[1]["tool_calls"][0]["function"]["name"] == "choose_move"
    assert rendered_messages[2]["tool_call_id"] == "call-1"


def test_serve_chat_template_can_disable_thinking():
    tokenizer = _ToolAwareTokenizer()
    configure_chat_template_enable_thinking(tokenizer, False)

    assert serve_mod._encode_messages(tokenizer, [serve_mod.ChatMessage(role="user", content="hello")]) == [1]
    assert tokenizer.calls[0][1]["enable_thinking"] is False


def test_serve_multimodal_processor_chat_template_can_disable_thinking():
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP8z8BQDwAFgwJ/lwJw6QAAAABJRU5ErkJggg=="
    )

    class FakeProcessor:
        image_token_id = 99

        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, **kwargs):
            self.calls.append((messages, dict(kwargs)))
            return "<image> describe"

        def __call__(self, *, text, images, return_tensors):
            del text, images, return_tensors
            return {
                "input_ids": torch.tensor([[1, 99, 2]]),
                "image_embeds": torch.ones(1, 4),
            }

    processor = FakeProcessor()
    configure_chat_template_enable_thinking(processor, False)
    messages = [
        serve_mod.ChatMessage(
            role="user",
            content=[
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": "describe"},
            ],
        )
    ]

    serve_mod._encode_messages_with_features(SimpleNamespace(eos_token_id=1), processor, messages)

    assert processor.calls[0][1]["enable_thinking"] is False


def test_serve_multimodal_encoder_uses_processor_for_image_data_url():
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP8z8BQDwAFgwJ/lwJw6QAAAABJRU5ErkJggg=="
    )

    class FakeProcessor:
        image_token_id = 99

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            self.messages = messages
            self.template_args = (tokenize, add_generation_prompt)
            return "<image> describe"

        def __call__(self, *, text, images, return_tensors):
            self.call_args = (text, len(images), return_tensors)
            return {
                "input_ids": torch.tensor([[1, 99, 2]]),
                "image_embeds": torch.ones(1, 4),
            }

    tokenizer = SimpleNamespace(eos_token_id=1)
    processor = FakeProcessor()
    messages = [
        serve_mod.ChatMessage(
            role="user",
            content=[
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": "describe"},
            ],
        )
    ]

    tokens, features = serve_mod._encode_messages_with_features(tokenizer, processor, messages)

    assert tokens == [1, 99, 2]
    assert features["image_token_id"] == 99
    assert torch.equal(features["image_embeds"], torch.ones(1, 4))
    assert processor.call_args == (["<image> describe"], 1, "pt")
    assert processor.messages[0]["content"][0]["type"] == "image"
    assert processor.messages[0]["content"][0]["image"] == image
    assert "image_url" not in processor.messages[0]["content"][0]


def test_serve_multimodal_encoder_passes_tools_to_processor_chat_template():
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP8z8BQDwAFgwJ/lwJw6QAAAABJRU5ErkJggg=="
    )

    class FakeProcessor:
        image_token_id = 99

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools=None):
            self.messages = messages
            self.kwargs = {
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "tools": tools,
            }
            return "<image> choose"

        def __call__(self, *, text, images, return_tensors):
            self.call_args = (text, len(images), return_tensors)
            return {
                "input_ids": torch.tensor([[1, 99, 2]]),
                "image_embeds": torch.ones(1, 4),
            }

    tools = [{"type": "function", "function": {"name": "choose_square"}}]
    processor = FakeProcessor()
    messages = [
        serve_mod.ChatMessage(
            role="user",
            content=[
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": "choose"},
            ],
        )
    ]

    tokens, features = serve_mod._encode_messages_with_features(
        SimpleNamespace(eos_token_id=1),
        processor,
        messages,
        tools=tools,
    )

    assert tokens == [1, 99, 2]
    assert features["image_token_id"] == 99
    assert processor.kwargs["tools"] == tools
    assert processor.messages[0]["content"][0]["type"] == "image"
    assert processor.call_args == (["<image> choose"], 1, "pt")


def test_serve_multimodal_encoder_expands_qwen_image_grid_tokens():
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP8z8BQDwAFgwJ/lwJw6QAAAABJRU5ErkJggg=="
    )

    class FakeProcessor:
        image_token_id = 99

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            del messages, tokenize, add_generation_prompt
            return "<image> describe"

        def __call__(self, *, text, images, return_tensors):
            del text, images, return_tensors
            return {
                "input_ids": torch.tensor([[1, 99, 2]]),
                "pixel_values": torch.zeros(256, 1536),
                "image_grid_thw": torch.tensor([[1, 16, 16]]),
            }

    tokens, features = serve_mod._encode_messages_with_features(
        SimpleNamespace(eos_token_id=1),
        FakeProcessor(),
        [
            serve_mod.ChatMessage(
                role="user",
                content=[
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": "describe"},
                ],
            )
        ],
    )

    assert len(tokens) == 66
    assert tokens.count(99) == 64
    assert features["image_token_id"] == 99


def test_serve_multimodal_encoder_rejects_images_without_processor():
    messages = [serve_mod.ChatMessage(role="user", content=[{"type": "image", "image": "/tmp/missing.png"}])]

    with pytest.raises(ValueError, match="requires a checkpoint processor"):
        serve_mod._encode_messages_with_features(SimpleNamespace(), None, messages)


class _TokenTokenizer:
    def __init__(self, pieces):
        self._pieces = pieces

    def decode(self, token_ids, *, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(self._pieces[token_id] for token_id in token_ids)


class _ToolAwareTokenizer:
    chat_template = "tool template"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, dict(kwargs)))
        return [len(messages)]

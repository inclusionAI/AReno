"""Chat encoders without Jinja and schema-aware Qwen tool calls."""

import json
from types import SimpleNamespace

import pytest

from areno.api.openai_chat import messages_to_prompt_tokens
from areno.api.tokenizer import configure_chat_template_enable_thinking
from areno.api.tool_call_parser import get_tool_call_parser, infer_tool_call_parser_name
from areno.cli.serve_train import chat_prompt


def _tools(**types):
    properties = {key: {"type": kind} for key, kind in types.items()}
    parameters = {"type": "object", "properties": properties}
    return [{"type": "function", "function": {"name": "save", "parameters": parameters}}]


def test_native_encoder_shared_by_serve_and_agent_training():
    tools = _tools(text="string")
    messages = [{"role": "user", "content": "save this"}]

    class Native:
        chat_template = None

        def apply_chat_template(self, history, **kwargs):
            assert history == messages
            assert kwargs == dict(tools=tools, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            return [12, 34, 56]

    tokenizer = Native()
    configure_chat_template_enable_thinking(tokenizer, False)
    assert messages_to_prompt_tokens(tokenizer, messages, tools=tools) == [12, 34, 56]
    assert chat_prompt(tokenizer, messages, tools) == [12, 34, 56]


def test_tool_schema_retry_keeps_disabled_thinking():
    switches = []

    class Native:
        def apply_chat_template(self, messages, *, tools, enable_thinking=True, **kwargs):
            switches.append(enable_thinking)
            if not tools[0]["function"].get("parameters"):
                raise TypeError("tool requires a parameters object")
            return [42]

    tokenizer = Native()
    configure_chat_template_enable_thinking(tokenizer, False)
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    assert messages_to_prompt_tokens(tokenizer, [{"role": "user", "content": "hi"}], tools=tools) == [42]
    assert switches == [False, False]


def test_unconfigured_hf_template_keeps_text_fallback():
    from transformers import PreTrainedTokenizerBase

    class Base:
        chat_template = None
        apply_chat_template = PreTrainedTokenizerBase.apply_chat_template

        def encode(self, text):
            assert text == "hello"
            return [9]

    assert messages_to_prompt_tokens(Base(), [{"role": "user", "content": "hello"}]) == [9]


def test_infer_parser_from_case_sensitive_checkpoint(tmp_path):
    path = tmp_path / "CheckpointA"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"qwen4_moe"}')
    trainer = SimpleNamespace(_model_path=str(path), get_tokenizer=lambda: None)
    assert infer_tool_call_parser_name(trainer) == "qwen"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "text", ["75001", "true", "", "\n  def f():\n    pass\n\n", '  {"name":"save","arguments":{}}  ']
)
def test_qwen_xml_preserves_typed_strings_and_framing(text, newline):
    tools = _tools(text="string", count="integer", flags="array", enabled="boolean")
    body = newline.join(
        [
            "<tool_call>",
            "<function=save>",
            "<parameter=text>",
            text,
            "</parameter>",
            "<parameter=count>",
            "3",
            "</parameter>",
            "<parameter=flags>",
            '[1,"two"]',
            "</parameter>",
            "<parameter=enabled>",
            "false",
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]
    )
    result = get_tool_call_parser("qwen4_moe").parse("</think>" + body, tools, "required")
    (call,) = result.tool_calls
    assert call["function"]["name"] == "save"
    assert json.loads(call["function"]["arguments"]) == {
        "text": text,
        "count": 3,
        "flags": [1, "two"],
        "enabled": False,
    }


def test_qwen_xml_never_recovers_a_call_from_truncated_file_content():
    body = '<tool_call>\n<function=save>\n<parameter=text>\n{"name":"save","arguments":{"text":"partial"}}'
    assert not get_tool_call_parser("qwen").parse(body, _tools(text="string"), "required").tool_calls

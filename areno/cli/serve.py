"""OpenAI-compatible FastAPI server fronting the areno engine.

Exposes a `/v1/chat/completions` endpoint backed by concurrent rollout calls.
HTTP disconnects resolve the client request promptly. The engine rollout keeps
running so worker-side continuous batching can admit later requests.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import click
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from areno.adapters import LoraConfig
from areno.api import MLX, BackendType, MlxConfig, SamplingParams, Trainer, default_backend_type
from areno.api.multimodal import (
    expand_image_tokens,
    image_token_counts_from_features,
    mrope_position_ids_from_image_grid,
)
from areno.api.openai_chat import build_chat_completion_response, messages_to_prompt_tokens
from areno.api.tokenizer import (
    apply_chat_template_with_options,
    configure_chat_template_enable_thinking,
    eos_token_ids,
)
from areno.api.tool_call_parser import ToolCallParser, get_tool_call_parser, infer_tool_call_parser_name
from areno.cli.model_refs import resolve_model_ref
from areno.engine.data.tokenizer import load_processor, load_tokenizer
from areno.usage_stats import start_usage_stats

# Kept as an injectable compatibility seam for CPU tests and embedders. The
# CUDA runtime imports the real class lazily; MLX installations never import it.
ArenoEngine = None

# Default per-request prompt cache budget for serve requests. Sizing the KV
# cache from the full model context window reserves hundreds of thousands of
# tokens even for short prompts and OOMs on long-context models.
_DEFAULT_MAX_PROMPT_LEN = 4096


def config_from_hf(model_path: str):
    """Load CUDA model config lazily while preserving the injectable CLI seam."""

    from areno.models.registry import config_from_hf as load_config

    return load_config(model_path)


def flash_attention_unsupported_gpu_reason(devices):
    """Resolve CUDA capability lazily so MLX-only imports do not require Torch."""

    from areno.engine.config import flash_attention_unsupported_gpu_reason as resolve_reason

    return resolve_reason(devices)


def flash_attention_unsupported_model_reason(model_config):
    """Resolve model attention support lazily so tests can replace the probe."""

    from areno.engine.config import flash_attention_unsupported_model_reason as resolve_reason

    return resolve_reason(model_config)


class ChatMessage(BaseModel):
    """OpenAI chat message: role plus string or multi-part content."""

    role: Literal["system", "user", "assistant", "tool"] | str
    content: str | list[Any] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat-completions request schema accepted by this server."""

    model: str | None = None
    messages: list[ChatMessage]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=-1, ge=-1)
    n: int = Field(default=1, ge=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    seed: int | None = None


class ChatCompletionChoice(BaseModel):
    """One generated completion within a response, indexed by `n` position."""

    index: int
    message: dict[str, Any]
    finish_reason: str


class ChatCompletionUsage(BaseModel):
    """Token accounting echoed back to the caller."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response envelope."""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage


@dataclass(frozen=True, slots=True)
class BatchKey:
    """Hashable bundle of fields that must match for two requests to share a rollout.

    Requests with identical `BatchKey` produce bit-comparable sampling behaviour
    (same length budget, temperature/top-p/top-k, seed, stop ids, eos id) and
    can therefore be merged into one engine call.
    """

    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int | None
    stop_token_ids: tuple[int, ...]
    eos_token_id: int | None


@dataclass(slots=True)
class PendingRequest:
    """Per-request bookkeeping carried from HTTP handler through the scheduler.

    `future` is the asyncio handoff used to deliver the response back to the
    request coroutine.
    """

    request: ChatCompletionRequest
    prompt: list[int]
    prompt_features: dict[str, Any] | None
    key: BatchKey
    future: asyncio.Future
    created_at: float = field(default_factory=time.monotonic)
    cancelled: bool = False


@dataclass(slots=True)
class ServeState:
    """Process-wide serving state held on `app.state.areno_serve`.

    Holds the loaded engine/tokenizer and tracks in-flight request tasks.
    """

    model_path: str
    tokenizer: Any
    processor: Any
    engine: Any
    max_running_prompts: int
    default_max_tokens: int
    max_model_len: int
    tool_call_parser: ToolCallParser
    stop_token_ids: tuple[int, ...]
    eos_token_id: int | None
    disable_thinking: bool = False
    active_tasks: set[asyncio.Task] = field(default_factory=set)
    admission: asyncio.Lock = field(default_factory=asyncio.Lock)
    training_tasks: set[asyncio.Task] = field(default_factory=set)
    closing: bool = False
    rollout_session_started: bool = False

    async def admit(self, function, *args) -> asyncio.Task:
        # Only admission is serialized. A writer holds this same FIFO lock
        # across drain, train and resume. Track actual engine work, not HTTP lifetimes.
        async with self.admission:
            if self.closing:
                raise HTTPException(status_code=503, detail="server is shutting down")
            task = asyncio.create_task(function(*args))
            self.active_tasks.add(task)
            task.add_done_callback(self.active_tasks.discard)
            return task


class _ToolParserTrainerShim:
    """Adapter used to infer the shared tool-call parser in serve mode."""

    def __init__(self, *, model_path: str, tokenizer: Any) -> None:
        self._model_path = model_path
        self._tokenizer = tokenizer

    def get_tokenizer(self) -> Any:
        return self._tokenizer


@dataclass(slots=True)
class _ServeRollout:
    response_ids: list[list[int]]
    finish_reason: list[str]


class _CudaServeRuntime:
    """Lazy CUDA adapter preserving the existing ArenoEngine serving path."""

    def __init__(
        self,
        model_path: str,
        *,
        tp_size: int,
        world_size: int,
        eager_decode: bool,
        attn_backend: str,
        speculative_draft_tokens: int,
        lora: LoraConfig | None,
        base_model_name_or_path: str | None,
        device_type: str = "cuda",
    ) -> None:
        from areno.engine.config import RuntimeConfig

        engine_cls = ArenoEngine
        if engine_cls is None:
            from areno.engine import ArenoEngine as engine_cls

        self._engine = engine_cls.from_pretrained(
            model_path,
            tp_size=tp_size,
            dp_size=world_size // tp_size,
            devices=list(range(world_size)),
            runtime_config=RuntimeConfig(
                eager_decode=bool(eager_decode),
                attn_backend=attn_backend,
                speculative_draft_tokens=int(speculative_draft_tokens),
                device_type=device_type,
            ),
            role="rollout",
            lora_config=lora,
            base_model_name_or_path=base_model_name_or_path,
        )
        self.max_model_len = int(self._engine.config.model.max_position_embeddings)
        self.learned_position_embeddings = bool(
            getattr(self._engine.config.model, "learned_position_embeddings", False)
        )

    async def begin_rollout_session_async(self) -> None:
        await self._engine.begin_rollout_session_async()

    async def end_rollout_session_async(self) -> None:
        await self._engine.end_rollout_session_async()

    def close(self) -> None:
        self._engine.close()

    async def generate_rollout_async(self, prompts, *, sampling_params: SamplingParams, **kwargs) -> Any:
        from areno.engine.data import SamplingParams as CudaSamplingParams

        cuda_sampling = CudaSamplingParams(
            temperature=0.0 if sampling_params.greedy else sampling_params.temperature,
            top_p=sampling_params.top_p,
            top_k=max(sampling_params.top_k, 0),
            seed=getattr(sampling_params, "seed", None),
            stop_token_ids=tuple(sampling_params.stop_token_ids or ()),
        )
        return await self._engine.generate_rollout_async(prompts, sampling_params=cuda_sampling, **kwargs)


class _TrainerServeRuntime:
    """Run generation and optional exclusive updates on the same Trainer."""

    def __init__(self, trainer: Trainer) -> None:
        self._trainer = trainer
        self._trainer._usage_stats_mode = None  # The HTTP app owns the reporting session.
        self._trainer.init()
        self.tokenizer = self._trainer.get_tokenizer()
        self.processor = self._trainer.get_processor()
        self.max_model_len = int(self._trainer.model_context_len() or 32768)

    async def begin_rollout_session_async(self) -> None:
        await self._trainer.begin_rollout_session_async()

    async def end_rollout_session_async(self) -> None:
        await self._trainer.end_rollout_session_async()

    def close(self) -> None:
        self._trainer.close()

    async def generate_rollout_async(
        self,
        prompts,
        *,
        max_new_tokens: int,
        sampling_params: SamplingParams,
        prompt_features=None,
        **kwargs,
    ) -> _ServeRollout:
        del kwargs
        params = sampling_params.model_copy(update={"max_new_tokens": int(max_new_tokens)})
        results = await self._trainer.rollout_token_batch_async(
            prompts,
            n_samples=1,
            sampling_params=params,
            prompt_features=prompt_features,
        )
        sequences = [result.sequences[0] for result in results]
        response_ids = [sequence.resp_tokens for sequence in sequences]
        finish_reason = ["length" if len(tokens) >= max_new_tokens else "stop" for tokens in response_ids]
        return _ServeRollout(response_ids=response_ids, finish_reason=finish_reason)


class _MlxServeRuntime(_TrainerServeRuntime):
    """Serve adapter over the same public Trainer lifecycle used by training."""

    def __init__(
        self,
        model_path: str,
        *,
        max_running_prompts: int,
        decode_progress_interval_s: float,
        lora: LoraConfig | None,
        base_model_name_or_path: str | None,
        quantization_bits: int | None = None,
        quantization_group_size: int = 64,
    ) -> None:
        config = MlxConfig(
            quantization_bits=quantization_bits,
            quantization_group_size=quantization_group_size,
            inference_only=True,
            model_path=model_path,
            base_model_name_or_path=base_model_name_or_path,
            max_running_prompts=max_running_prompts,
            decode_progress_interval_s=decode_progress_interval_s,
            lora=lora,
        )
        super().__init__(Trainer(1, model_path, backend_type=MLX, custom_config=config))


def _create_serve_runtime(
    *,
    model_path: str,
    backend_type: BackendType,
    tp_size: int,
    world_size: int,
    max_running_prompts: int,
    decode_progress_interval_s: float,
    eager_decode: bool,
    attn_backend: str,
    speculative_draft_tokens: int = 0,
    lora: LoraConfig | None,
    base_model_name_or_path: str | None,
    quantization_bits: int | None = None,
    quantization_group_size: int = 64,
    train_enabled: bool = False,
) -> _CudaServeRuntime | _TrainerServeRuntime:
    if train_enabled:
        from areno.cli.serve_train import build_trainer

        return _TrainerServeRuntime(
            build_trainer(
                model_path,
                backend=backend_type,
                tp_size=tp_size,
                world_size=world_size,
                lora=lora,
                base_model=base_model_name_or_path,
                max_running=max_running_prompts,
                progress_interval=decode_progress_interval_s,
                eager=eager_decode,
                attention=attn_backend,
            )
        )
    if backend_type == MLX:
        if world_size != 1 or tp_size != 1:
            raise ValueError("MLX serving requires --world-size 1 and --tp-size 1")
        return _MlxServeRuntime(
            model_path,
            max_running_prompts=max_running_prompts,
            decode_progress_interval_s=decode_progress_interval_s,
            lora=lora,
            base_model_name_or_path=base_model_name_or_path,
            **(
                {"quantization_bits": quantization_bits, "quantization_group_size": quantization_group_size}
                if quantization_bits is not None
                else {}
            ),
        )
    del max_running_prompts
    return _CudaServeRuntime(
        model_path,
        device_type=backend_type.value.lower(),
        tp_size=tp_size,
        world_size=world_size,
        eager_decode=eager_decode,
        attn_backend=attn_backend,
        speculative_draft_tokens=speculative_draft_tokens,
        lora=lora,
        base_model_name_or_path=base_model_name_or_path,
    )


def create_app(
    *,
    model_path: str,
    tp_size: int,
    world_size: int,
    max_running_prompts: int,
    default_max_tokens: int,
    decode_progress_interval_s: float,
    backend_type: BackendType | None = None,
    eager_decode: bool = False,
    attn_backend: Literal["flash", "native"] = "flash",
    speculative_draft_tokens: int = 0,
    chat_template_enable_thinking: bool | None = None,
    lora: LoraConfig | None = None,
    base_model_name_or_path: str | None = None,
    decision_checkpoint: str | None = None,
    sgl_jev: bool = False,
    bi_attn: bool | None = None,
    mlx_quantize_bits: int | None = None,
    mlx_quantize_group_size: int = 64,
) -> FastAPI:
    """Construct the FastAPI app: load tokenizer/engine, install routes and lifecycle hooks."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if tp_size < 1:
        raise ValueError("tp_size must be >= 1")
    if world_size % tp_size != 0:
        raise ValueError("world_size must be divisible by tp_size")

    backend_type = backend_type or default_backend_type()
    train_token = os.environ.get("ARENO_TRAIN_TOKEN")
    if train_token:
        if not train_token.isascii() or not train_token.isprintable() or not train_token.strip():
            raise ValueError("ARENO_TRAIN_TOKEN requires a nonempty ASCII token")
        if sgl_jev or decision_checkpoint is not None or speculative_draft_tokens or mlx_quantize_bits is not None:
            raise ValueError("online training requires ordinary chat serving without speculation or --q4")
    if mlx_quantize_bits is not None:
        from areno.api.backend.mlx.quantization import validate_quantization

        if backend_type != MLX:
            raise ValueError("--q4 requires --backend mlx")
        validate_quantization(mlx_quantize_bits, mlx_quantize_group_size)
    if bi_attn is not None and not sgl_jev:
        raise ValueError("--bi-attn requires --sgl-jev")
    if sgl_jev:
        if backend_type not in {BackendType.CUDA, BackendType.MLX}:
            raise ValueError("--sgl-jev serving requires CUDA or MLX")
        if decision_checkpoint is not None:
            raise ValueError("--sgl-jev cannot be combined with --decision-checkpoint")
        if tp_size != 1 or world_size != 1:
            raise ValueError("--sgl-jev currently requires --tp-size 1 --world-size 1")
        if speculative_draft_tokens:
            raise ValueError("--sgl-jev scores labels without speculative decoding")
        from areno.api.jev.labels.serve import create_label_decision_app

        return create_label_decision_app(
            model_path,
            backend_type=backend_type,
            lora=lora,
            quantization_bits=mlx_quantize_bits,
            quantization_group_size=mlx_quantize_group_size,
            attn_backend=attn_backend,
            eager_decode=eager_decode,
            bi_attn=bi_attn,
        )
    if decision_checkpoint is not None:
        if backend_type == MLX and (tp_size != 1 or world_size != 1):
            raise ValueError("MLX JEV serving requires --tp-size 1 --world-size 1")
        if lora is not None:
            raise ValueError("--decision-checkpoint includes its LoRA; do not combine with separate LoRA options")
        from areno.api.jev.serve import create_decision_app

        return create_decision_app(
            model_path,
            decision_checkpoint,
            **(
                {"backend_type": backend_type, "tp_size": tp_size, "world_size": world_size}
                if backend_type != MLX
                else {}
            ),
            **(
                {"quantization_bits": mlx_quantize_bits, "quantization_group_size": mlx_quantize_group_size}
                if mlx_quantize_bits is not None
                else {}
            ),
        )
    # Resolve once in the server. Pi and its skill subprocesses cannot override it per request.
    if os.environ.get("ARENO_DISABLE_THINKING") == "1":
        chat_template_enable_thinking = False
    tokenizer = load_tokenizer(model_path)
    processor = load_processor(model_path)
    configure_chat_template_enable_thinking(tokenizer, chat_template_enable_thinking)
    configure_chat_template_enable_thinking(processor, chat_template_enable_thinking)
    attn_backend, attn_warning = _resolve_serve_attn_backend(
        model_path=model_path, attn_backend=attn_backend, world_size=world_size, backend_type=backend_type
    )
    if attn_warning is not None:
        warnings.warn(attn_warning, RuntimeWarning, stacklevel=2)
    _check_serve_speculative(
        model_path=model_path,
        speculative_draft_tokens=speculative_draft_tokens,
        attn_backend=attn_backend,
        backend_type=backend_type,
    )
    parser_trainer = _ToolParserTrainerShim(model_path=model_path, tokenizer=tokenizer)
    engine = _create_serve_runtime(
        train_enabled=bool(train_token),
        model_path=model_path,
        backend_type=backend_type,
        tp_size=tp_size,
        world_size=world_size,
        max_running_prompts=max_running_prompts,
        decode_progress_interval_s=decode_progress_interval_s,
        eager_decode=eager_decode,
        attn_backend=attn_backend,
        speculative_draft_tokens=speculative_draft_tokens,
        lora=lora,
        base_model_name_or_path=base_model_name_or_path,
        **(
            {"quantization_bits": mlx_quantize_bits, "quantization_group_size": mlx_quantize_group_size}
            if mlx_quantize_bits is not None
            else {}
        ),
    )
    if backend_type == MLX or train_token:
        tokenizer = engine.tokenizer
        processor = engine.processor
        configure_chat_template_enable_thinking(tokenizer, chat_template_enable_thinking)
        configure_chat_template_enable_thinking(processor, chat_template_enable_thinking)
    # Some multimodal processors render through their own text tokenizer.
    configure_chat_template_enable_thinking(getattr(processor, "tokenizer", None), chat_template_enable_thinking)
    generation_eos_token_ids = _generation_eos_token_ids(model_path, tokenizer)
    state = ServeState(
        model_path=model_path,
        tokenizer=tokenizer,
        processor=processor,
        engine=engine,
        max_running_prompts=max_running_prompts,
        default_max_tokens=default_max_tokens,
        max_model_len=int(engine.max_model_len),
        tool_call_parser=get_tool_call_parser(infer_tool_call_parser_name(parser_trainer)),
        stop_token_ids=generation_eos_token_ids,
        eos_token_id=generation_eos_token_ids[0] if generation_eos_token_ids else None,
        disable_thinking=chat_template_enable_thinking is False,
    )
    app = FastAPI(title="areno OpenAI-compatible server")
    app.state.areno_serve = state
    app.state.decode_progress_interval_s = float(decode_progress_interval_s)
    app.state.usage_stats = None
    if train_token:
        from areno.cli.serve_train import install_training

        install_training(app, state, engine._trainer, train_token)

    @app.on_event("startup")
    async def startup() -> None:
        """Open one long-lived rollout session for serving."""
        try:
            await state.engine.begin_rollout_session_async()
        except BaseException:
            state.engine.close()
            raise
        state.rollout_session_started = True
        features = tuple(
            name
            for name, active in (
                ("lora", lora is not None),
                ("speculative_decode", speculative_draft_tokens > 0),
                ("quantization", mlx_quantize_bits is not None or getattr(lora, "qlora", False)),
            )
            if active
        )
        app.state.usage_stats = start_usage_stats(
            "serve",
            backend_type.value,
            world_size,
            tp_size,
            features=features,
            attn_backend=attn_backend,
            model_path=model_path,
            model_ref=base_model_name_or_path,
        )

    @app.on_event("shutdown")
    async def shutdown() -> None:
        """Signal closing, drain in-flight request tasks, then tear the engine down."""
        state.closing = True
        await asyncio.gather(*state.training_tasks, *state.active_tasks, return_exceptions=True)
        try:
            if state.rollout_session_started:
                await state.engine.end_rollout_session_async()
        finally:
            try:
                state.engine.close()
            finally:
                if app.state.usage_stats is not None:
                    await asyncio.to_thread(app.state.usage_stats.close)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness probe."""
        if state.closing:
            raise HTTPException(status_code=503, detail="server unavailable")
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        """Single-entry OpenAI-style model listing for the loaded checkpoint."""
        return {
            "object": "list",
            "data": [
                {
                    "id": state.model_path,
                    "object": "model",
                    "created": 0,
                    "owned_by": "areno",
                }
            ],
        }

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(
        raw_request: Request, request: ChatCompletionRequest
    ) -> ChatCompletionResponse | Response:
        """Validate the request, encode the prompt, run rollout, and await the response."""
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")

        try:
            pending = _prepare_request(state, request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await state.admit(_run_request_task, app, pending)
        response = await _await_pending_response(state, raw_request, pending)
        if app.state.usage_stats is not None:
            app.state.usage_stats.record_serving_request()
        if request.stream:
            # Pi expects SSE, including indexed tool_call deltas. Like the Harbor
            # proxy, emit completion events once the whole rollout is available.
            from areno.agent.harness_proxy import stream_chunks

            usage = bool((request.stream_options or {}).get("include_usage"))
            chunks = stream_chunks(response.model_dump(), include_usage=usage)
            body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return Response(body + "data: [DONE]\n\n", media_type="text/event-stream")
        return response

    return app


def _resolve_serve_attn_backend(
    *,
    model_path: str,
    attn_backend: Literal["flash", "native"],
    world_size: int,
    backend_type: BackendType = BackendType.CUDA,
) -> tuple[Literal["flash", "native"], str | None]:
    """Apply flash-attn compatibility fallback before serve starts workers."""

    if backend_type != BackendType.CUDA:
        return (attn_backend if backend_type == BackendType.NPU else "native"), None
    if attn_backend != "flash":
        return attn_backend, None
    model_config = None
    try:
        model_config = config_from_hf(model_path)
    except Exception:
        # Engine startup still owns config loading errors. This preflight can
        # still catch GPU-only fallback when model config is unavailable.
        pass
    reasons = [
        reason
        for reason in (
            flash_attention_unsupported_gpu_reason(list(range(world_size))),
            flash_attention_unsupported_model_reason(model_config) if model_config is not None else None,
        )
        if reason is not None
    ]
    if not reasons:
        return "flash", None
    reason = "; ".join(reasons)
    warning = (
        f"flash-attn does not support the detected serve runtime configuration ({reason}); "
        "AReno will use attn_backend='native'. Native attention is a compatibility path and may be slower."
    )
    return "native", warning


def _check_serve_speculative(
    *,
    model_path: str,
    speculative_draft_tokens: int,
    attn_backend: Literal["flash", "native"],
    backend_type: BackendType = BackendType.CUDA,
) -> None:
    """Reject a speculative-decoding request the serve runtime cannot honour.

    Runs before workers start so the caller gets one clear error instead of the
    same failure raised inside every rank at the first request.
    """

    if speculative_draft_tokens <= 0:
        return
    if backend_type == MLX:
        raise ValueError("--speculative-draft-tokens requires the CUDA backend")
    if attn_backend != "flash":
        raise ValueError(
            "--speculative-draft-tokens requires the flash attention backend "
            f"(resolved attn_backend={attn_backend!r}); the native backend verifies one token per step"
        )
    try:
        model_config = config_from_hf(model_path)
    except Exception:
        # Engine startup still owns config loading errors.
        return
    if int(getattr(model_config, "num_nextn_predict_layers", 0) or 0) <= 0:
        raise ValueError(
            "--speculative-draft-tokens needs a checkpoint that ships MTP layers "
            f"(num_nextn_predict_layers=0 in {model_path})"
        )


def _prepare_request(state: ServeState, request: ChatCompletionRequest) -> PendingRequest:
    prompt, prompt_features = _encode_messages_with_features(
        state.tokenizer, state.processor, request.messages, tools=request.tools
    )
    max_new_tokens = int(request.max_completion_tokens or request.max_tokens or state.default_max_tokens)
    if (
        getattr(state.engine, "learned_position_embeddings", False)
        and len(prompt) + max_new_tokens > state.max_model_len
    ):
        raise ValueError(f"prompt and completion exceed the model's {state.max_model_len}-token position table")
    return PendingRequest(
        request=request,
        prompt=prompt,
        prompt_features=prompt_features,
        key=BatchKey(
            max_new_tokens=max_new_tokens,
            temperature=float(request.temperature),
            top_p=float(request.top_p),
            top_k=int(request.top_k),
            seed=request.seed,
            stop_token_ids=state.stop_token_ids,
            eos_token_id=state.eos_token_id,
        ),
        future=asyncio.get_running_loop().create_future(),
    )


async def _run_once(app: FastAPI, request: ChatCompletionRequest) -> str:
    async with app.router.lifespan_context(app):
        pending = _prepare_request(app.state.areno_serve, request)
        response = await _run_request_rollout(app, pending)
        assert response is not None
        if app.state.usage_stats is not None:
            app.state.usage_stats.record_serving_request()
    return response.choices[0].message["content"]


async def _run_request_task(app: FastAPI, item: PendingRequest) -> None:
    """Run one HTTP request as an independent concurrent rollout call."""

    try:
        response = await _run_request_rollout(app, item)
        _set_future_result(item.future, response)
    except BaseException as exc:
        if not item.future.done():
            item.future.set_exception(exc)


async def _run_request_rollout(app: FastAPI, item: PendingRequest) -> ChatCompletionResponse | None:
    """Run one request through the async engine rollout path."""

    state: ServeState = app.state.areno_serve
    key = item.key
    prompts = [item.prompt for _ in range(int(item.request.n))]
    prompt_features = [item.prompt_features for _ in prompts] if item.prompt_features is not None else None
    if item.cancelled or item.future.done():
        return None

    rollout = await state.engine.generate_rollout_async(
        prompts,
        max_new_tokens=key.max_new_tokens,
        max_running_prompts=max(state.max_running_prompts, len(prompts)),
        max_prompt_len=max(
            len(item.prompt),
            min(state.max_model_len - key.max_new_tokens, _DEFAULT_MAX_PROMPT_LEN),
        ),
        eos_token_id=key.eos_token_id,
        sampling_params=SamplingParams(
            temperature=key.temperature,
            top_p=key.top_p,
            top_k=key.top_k,
            seed=key.seed,
            stop_token_ids=key.stop_token_ids,
        ),
        prompt_features=prompt_features,
        decode_progress_interval_s=app.state.decode_progress_interval_s,
    )
    if item.future.done():
        return None
    return _build_response(state, item.request, item.prompt, rollout.response_ids, rollout.finish_reason)


def _set_future_result(future: asyncio.Future, response: ChatCompletionResponse) -> None:
    """Resolve `future` with `response` unless something else got there first."""
    if response is not None and not future.done():
        future.set_result(response)


async def _await_pending_response(
    state: ServeState, raw_request: Request, item: PendingRequest
) -> ChatCompletionResponse:
    """Wait for `item.future`, run a disconnect watcher in parallel, and return the response.

    Uses `asyncio.shield` so a cancelled awaiter (e.g. client gone) does not
    propagate cancellation into the future itself; instead we explicitly mark
    the request cancelled and synthesise an empty response.
    """
    disconnect_task = asyncio.create_task(_watch_disconnect(state, raw_request, item))
    try:
        return await asyncio.shield(item.future)
    except asyncio.CancelledError:
        _cancel_pending_request(item)
        return _build_cancelled_response(state, item)
    finally:
        disconnect_task.cancel()


async def _watch_disconnect(state: ServeState, raw_request: Request, item: PendingRequest) -> None:
    """Poll the underlying HTTP request and flag cancellation if the client drops.

    On disconnect, resolves the future with an empty cancelled response so the
    caller's await returns promptly. The already-submitted engine rollout is
    allowed to finish so serve requests remain batchable.
    """
    while not item.future.done():
        if await raw_request.is_disconnected():
            _cancel_pending_request(item)
            if not item.future.done():
                item.future.set_result(_build_cancelled_response(state, item))
            return
        await asyncio.sleep(0.1)


def _cancel_pending_request(item: PendingRequest) -> None:
    """Mark the request cancelled."""
    item.cancelled = True


def _build_cancelled_response(state: ServeState, item: PendingRequest) -> ChatCompletionResponse:
    """Synthesise an empty-token response with stop finish reason for a cancelled request."""
    response_ids = [[] for _ in range(int(item.request.n))]
    finish_reasons = ["stop" for _ in response_ids]
    return _build_response(state, item.request, item.prompt, response_ids, finish_reasons)


def _build_response(
    state: ServeState,
    request: ChatCompletionRequest,
    prompt: list[int],
    response_ids: list[list[int]],
    finish_reasons: list[str],
) -> ChatCompletionResponse:
    """Thin shim that forwards to `_build_response_from` using state's tokenizer/model_path."""
    return _build_response_from(
        state.tokenizer, state.model_path, state.tool_call_parser, request, prompt, response_ids, finish_reasons
    )


def _build_response_from(
    tokenizer: Any,
    model_path: str,
    tool_call_parser: ToolCallParser,
    request: ChatCompletionRequest,
    prompt: list[int],
    response_ids: list[list[int]],
    finish_reasons: list[str],
) -> ChatCompletionResponse:
    """Decode token ids, parse optional tool calls, and assemble the OpenAI envelope."""

    data = build_chat_completion_response(
        tokenizer=tokenizer,
        model=request.model or model_path,
        prompt_tokens=len(prompt),
        response_ids=response_ids,
        finish_reasons=finish_reasons,
        tools=request.tools,
        tool_choice=request.tool_choice,
        tool_call_parser=tool_call_parser,
        stop_strings=_normalize_stop(request.stop),
    )
    return ChatCompletionResponse(**data)


def _encode_messages(
    tokenizer: Any, messages: list[ChatMessage], *, tools: list[dict[str, Any]] | None = None
) -> list[int]:
    """Tokenise a chat history, using the tokenizer's chat template when available."""
    payload = [_chat_message_payload(msg) for msg in messages]
    return messages_to_prompt_tokens(tokenizer, payload, tools=tools, fallback_prompt=_messages_fallback_text(payload))


def _encode_messages_with_features(
    tokenizer: Any,
    processor: Any,
    messages: list[ChatMessage],
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[int], dict[str, Any] | None]:
    payload = [_chat_message_payload(msg, preserve_content_parts=True) for msg in messages]
    if not _messages_have_multimodal(payload):
        return (
            messages_to_prompt_tokens(
                tokenizer, payload, tools=tools, fallback_prompt=_messages_fallback_text(payload)
            ),
            None,
        )
    if processor is None:
        raise ValueError("multimodal input requires a checkpoint processor")
    from areno.api.multimodal import encode_processor_messages, uses_minicpmv47_processor

    if uses_minicpmv47_processor(processor) or _messages_have_audio_or_video(payload):
        return encode_processor_messages(processor, payload, tools=tools)
    images = _load_message_images(payload)
    text = _processor_chat_text(processor, payload, tools=tools)
    encoded = _encode_text_and_images(tokenizer, processor, text, images)
    input_ids = encoded.get("input_ids")
    if input_ids is None:
        raise ValueError("processor did not return input_ids for image request")
    features = {
        key: value
        for key, value in dict(encoded).items()
        if key not in {"input_ids", "attention_mask", "token_type_ids"}
    }
    image_token_id = _image_token_id(tokenizer, processor)
    if image_token_id is not None:
        features["image_token_id"] = image_token_id
    counts = image_token_counts_from_features(features)
    tokens = input_ids[0].tolist()
    if counts:
        if image_token_id is None:
            raise ValueError("image input requires an image token id from tokenizer or processor")
        tokens, _ = expand_image_tokens(tokens, image_token_id=image_token_id, image_token_counts=counts)
        mrope_position_ids = mrope_position_ids_from_image_grid(
            tokens,
            image_token_id=image_token_id,
            features=features,
        )
        if mrope_position_ids is not None:
            features["mrope_position_ids"] = mrope_position_ids
    return tokens, features or None


def _encode_text_and_images(tokenizer: Any, processor: Any, text: str, images: list[Any]) -> dict[str, Any]:
    return_tensors = getattr(processor, "_areno_return_tensors", "pt")
    try:
        return dict(processor(text=[text], images=images, return_tensors=return_tensors))
    except TypeError as exc:
        if "images" not in str(exc):
            raise
    image_processor = _image_processor_from_processor(processor)
    text_encoded = tokenizer([text], return_tensors=return_tensors)
    image_encoded = image_processor(images=images, return_tensors=return_tensors)
    encoded = dict(image_encoded)
    encoded["input_ids"] = text_encoded["input_ids"]
    if text_encoded.get("attention_mask") is not None:
        encoded["attention_mask"] = text_encoded["attention_mask"]
    return encoded


def _image_processor_from_processor(processor: Any):
    nested = getattr(processor, "image_processor", None)
    if nested is not None:
        return nested
    try:
        from transformers import AutoImageProcessor
    except ImportError as exc:
        raise ValueError("image input requires transformers AutoImageProcessor") from exc
    name_or_path = getattr(processor, "name_or_path", None)
    if not name_or_path:
        raise ValueError("image input requires an image processor")
    return AutoImageProcessor.from_pretrained(name_or_path, trust_remote_code=True)


def _chat_message_payload(message: ChatMessage, *, preserve_content_parts: bool = False) -> dict[str, Any]:
    content = message.content if preserve_content_parts else _message_content(message.content)
    payload: dict[str, Any] = {"role": message.role, "content": content}
    if message.name is not None:
        payload["name"] = message.name
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls is not None:
        payload["tool_calls"] = message.tool_calls
    return payload


def _messages_fallback_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(f"{msg['role']}: {msg.get('content', '')}" for msg in messages) + "\nassistant:"


def _message_content(content: str | list[Any] | None) -> str:
    """Flatten OpenAI-style content (string or list of parts) into a plain string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        if isinstance(item, dict):
            if item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        else:
            parts.append(str(item))
    return "\n".join(part for part in parts if part)


def _messages_have_images(messages: list[dict[str, Any]]) -> bool:
    return any(_content_has_image(message.get("content")) for message in messages)


def _messages_have_multimodal(messages: list[dict[str, Any]]) -> bool:
    return any(_content_has_multimodal(message.get("content")) for message in messages)


def _messages_have_audio_or_video(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = str(part.get("type", ""))
            if kind == "input_audio" or kind.removesuffix("_url") in {"audio", "video"}:
                return True
    return False


def _content_has_multimodal(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    return any(
        isinstance(item, dict)
        and item.get("type") in {"image", "image_url", "audio", "audio_url", "input_audio", "video", "video_url"}
        for item in content
    )


def _content_has_image(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    return any(isinstance(item, dict) and item.get("type") in {"image", "image_url"} for item in content)


def _load_message_images(messages: list[dict[str, Any]]) -> list[Any]:
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") not in {"image", "image_url"}:
                continue
            images.append(_load_image_part(item))
    if not images:
        raise ValueError("image request did not include any image parts")
    return images


def _load_image_part(part: dict[str, Any]) -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("image input requires Pillow") from exc
    image_ref = part.get("image")
    if image_ref is None:
        image_url = part.get("image_url")
        image_ref = image_url.get("url") if isinstance(image_url, dict) else image_url
    if not image_ref:
        raise ValueError("image part must include image or image_url.url")
    if not isinstance(image_ref, str):
        raise ValueError("image reference must be a string path, file URL, or data URL")
    if image_ref.startswith("data:"):
        _, _, payload = image_ref.partition(",")
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    parsed = urlparse(image_ref)
    if parsed.scheme == "file":
        return Image.open(parsed.path).convert("RGB")
    if parsed.scheme in {"http", "https"}:
        raise ValueError("HTTP image URLs are not supported yet; use a local path, file URL, or data URL")
    return Image.open(image_ref).convert("RGB")


def _processor_chat_text(
    processor: Any, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None
) -> str:
    apply_chat_template = getattr(processor, "apply_chat_template", None)
    messages = _normalize_processor_multimodal_messages(messages)
    if type(processor).__name__ == "Phi4MMProcessor":
        from areno.api.multimodal import _phi4mm_image_messages

        messages = _phi4mm_image_messages(messages)
    if callable(apply_chat_template):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        rendered = apply_chat_template_with_options(processor, messages, **kwargs)
        if isinstance(rendered, str):
            return rendered
    if tools:
        raise ValueError("image input with tools requires a processor chat template that supports tools")
    text_messages = [{**message, "content": _message_content(message.get("content"))} for message in messages]
    return _messages_fallback_text(text_messages)


def _normalize_processor_multimodal_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI image_url parts to the Transformers processor chat format."""

    normalized = []
    for message in messages:
        item = dict(message)
        content = item.get("content")
        if isinstance(content, list):
            item["content"] = [_normalize_processor_content_part(part) for part in content]
        normalized.append(item)
    return normalized


def _normalize_processor_content_part(part: Any) -> Any:
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return part
    image_url = part.get("image_url")
    if not isinstance(image_url, dict) or "url" not in image_url:
        raise ValueError("image_url content must be an object with a url field")
    normalized = dict(part)
    normalized["type"] = "image"
    normalized["image"] = image_url["url"]
    normalized.pop("image_url", None)
    return normalized


def _image_token_id(tokenizer: Any, processor: Any) -> int | None:
    from areno.api.multimodal import _image_token_id as resolve_image_token_id

    return resolve_image_token_id(tokenizer, processor)


def _generation_eos_token_ids(model_path: str, tokenizer: Any) -> tuple[int, ...]:
    """Use the checkpoint generation config's complete EOS set when available."""

    return eos_token_ids(model_path, tokenizer)


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    """Coerce the OpenAI `stop` field (str/list/None) into a list of non-empty strings."""
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return [value for value in stop if value]


@click.command(
    name="serve",
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Serve chat completions or typed JEV decisions, or generate one text reply.",
)
@click.option("--model-path", required=True, help="Local checkpoint/tokenizer path or remote model repo ID.")
@click.option(
    "--model-hub",
    type=click.Choice(["hf", "modelscope"], case_sensitive=False),
    default="hf",
    show_default=True,
    help="Remote hub for non-local model refs. Use 'hf' for Hugging Face or 'modelscope' for ModelScope.",
)
@click.option(
    "--base-model-name-or-path",
    default=None,
    help="Stable base model reference associated with the PEFT adapter; defaults to the original model path.",
)
@click.option("--tp-size", type=int, default=1, show_default=True, help="Tensor parallel size.")
@click.option("--world-size", type=int, default=1, show_default=True, help="Total number of local worker ranks.")
@click.option("--host", default="0.0.0.0", show_default=True, help="HTTP bind host.")
@click.option("--port", type=int, default=8000, show_default=True, help="HTTP bind port.")
@click.option("--run-once", is_flag=True, help="Generate one text reply, print it, and exit.")
@click.option("--prompt", help="User message for --run-once.")
@click.option("--temperature", type=click.FloatRange(min=0.0), help="Sampling temperature for --run-once.")
@click.option("--top-p", type=click.FloatRange(0.0, 1.0), help="Nucleus sampling threshold for --run-once.")
@click.option("--top-k", type=click.IntRange(min=-1), help="Top-k sampling cutoff for --run-once.")
@click.option(
    "--max-running-prompts",
    type=int,
    default=16,
    show_default=True,
    help="Maximum concurrent rollout prompts per request chunk.",
)
@click.option("--default-max-tokens", type=int, default=1024, show_default=True, help="Default max generated tokens.")
@click.option(
    "--decode-progress-interval-s",
    type=float,
    default=0.0,
    show_default=True,
    help="Worker decode progress log interval.",
)
@click.option("--eager-decode", is_flag=True, help="Run decode in eager mode instead of CUDA graph replay.")
@click.option(
    "--attn-backend",
    type=click.Choice(["flash", "native"]),
    default="flash",
    show_default=True,
    help="Attention backend. Use native for slower areno_accel attention compatibility/logprob diagnostics.",
)
@click.option(
    "--speculative-draft-tokens",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Speculative decoding: draft this many tokens per step with the checkpoint's MTP layer (0 = off).",
)
@click.option(
    "--disable-thinking",
    is_flag=True,
    help="Pass enable_thinking=False to tokenizer chat templates when supported.",
)
@click.option("--lora-rank", type=int, default=None, help="Enable native LoRA with this rank.")
@click.option("--q4", is_flag=True, help="Load with MLX 4-bit online quantization; source weights stay unchanged.")
@click.option("--lora-alpha", type=float, default=16.0, show_default=True, help="Native LoRA alpha.")
@click.option("--lora-dropout", type=float, default=0.0, show_default=True, help="Native LoRA dropout (must be 0).")
@click.option(
    "--lora-target-modules",
    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    show_default=True,
    help=(
        "Comma-separated native projection targets (selected Bailing V3 KDA q/k/v/f/g projections "
        "use independent canonical adapters)."
    ),
)
@click.option("--lora-adapter-path", default=None, help="Standard PEFT adapter to serve.")
@click.option(
    "--decision-checkpoint",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="JEV checkpoint containing LoRA, decision head and calibration; serves typed decisions.",
)
@click.option(
    "--bi-attn/--no-bi-attn", default=None, help="LM-label full attention; reload checkpoint mode by default."
)
@click.option(
    "--sgl-jev",
    is_flag=True,
    help="Serve LM-label JEV decisions using the training prompt and original LM head (CUDA/MLX).",
)
@click.option("--backend", type=click.Choice(["cuda", "mlx", "npu"]), default=None)
def serve_command(
    backend: str | None,
    model_path: str,
    model_hub: Literal["hf", "modelscope"],
    base_model_name_or_path: str | None,
    tp_size: int,
    world_size: int,
    host: str,
    port: int,
    run_once: bool,
    prompt: str | None,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    max_running_prompts: int,
    default_max_tokens: int,
    decode_progress_interval_s: float,
    eager_decode: bool,
    attn_backend: Literal["flash", "native"],
    speculative_draft_tokens: int,
    disable_thinking: bool,
    lora_rank: int | None,
    lora_alpha: float,
    lora_dropout: float,
    lora_target_modules: str,
    lora_adapter_path: str | None,
    decision_checkpoint: str | None,
    sgl_jev: bool,
    bi_attn: bool | None,
    q4: bool,
) -> None:
    """Run one chat completion locally or start the HTTP server."""
    sampling_options = {
        key: value
        for key, value in {"temperature": temperature, "top_p": top_p, "top_k": top_k}.items()
        if value is not None
    }
    if run_once:
        if prompt is None or not prompt.strip():
            raise click.UsageError("--run-once requires a non-empty --prompt.")
        if sgl_jev or decision_checkpoint is not None or bi_attn is not None:
            raise click.UsageError("--run-once is for text chat and cannot be combined with JEV options.")
        if default_max_tokens < 1:
            raise click.BadParameter("must be at least 1", param_hint="--default-max-tokens")
    elif prompt is not None or sampling_options:
        raise click.UsageError("--prompt, --temperature, --top-p, and --top-k require --run-once.")

    if base_model_name_or_path is None:
        base_model_name_or_path = model_path
    model_path = resolve_model_ref(model_path, model_hub=model_hub)
    lora = None
    if lora_rank is not None or lora_adapter_path is not None:
        lora = LoraConfig(
            rank=8 if lora_rank is None else lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_modules=tuple(item.strip() for item in lora_target_modules.split(",") if item.strip()),
            adapter_path=lora_adapter_path,
        )
    if not run_once:
        from areno.cli.dashboard_registry import register_dashboard_job

        register_dashboard_job(
            kind="serve",
            name=f"serve {model_path}",
            config={
                "ckpt": model_path,
                "model_hub": model_hub,
                "tp_size": tp_size,
                "world_size": world_size,
                "host": host,
                "port": port,
                "max_running_prompts": max_running_prompts,
                "default_max_tokens": default_max_tokens,
                "eager_decode": eager_decode,
                "attn_backend": attn_backend,
                "speculative_draft_tokens": speculative_draft_tokens,
            },
            metrics_dir=None,
        )
    app = create_app(
        backend_type=BackendType(backend.upper()) if backend else None,
        model_path=model_path,
        tp_size=tp_size,
        world_size=world_size,
        max_running_prompts=max_running_prompts,
        default_max_tokens=default_max_tokens,
        decode_progress_interval_s=decode_progress_interval_s,
        eager_decode=eager_decode,
        attn_backend=attn_backend,
        speculative_draft_tokens=speculative_draft_tokens,
        chat_template_enable_thinking=False if disable_thinking else None,
        lora=lora,
        base_model_name_or_path=base_model_name_or_path,
        decision_checkpoint=decision_checkpoint,
        sgl_jev=sgl_jev,
        bi_attn=bi_attn,
        mlx_quantize_bits=4 if q4 else None,
        mlx_quantize_group_size=64,
    )
    if run_once:
        request = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)], **sampling_options)
        click.echo(asyncio.run(_run_once(app, request)))
        return

    import uvicorn

    uvicorn.run(app, host=host, port=port)


def main() -> None:
    """Console-script entrypoint for `areno serve`."""

    serve_command.main(prog_name="areno serve")


if __name__ == "__main__":
    main()

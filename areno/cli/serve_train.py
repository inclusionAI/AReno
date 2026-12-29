"""Opt-in blocking updates on the same Trainer that serves chat requests."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import secrets
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Body, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from areno.api import MLX, BackendType, CudaConfig, MlxConfig, RolloutSequence, SamplingParams, Trainer, TrainSequence
from areno.api.advantages import compute_batch_group_advantages
from areno.api.agentic import _tool_call_loss_mask
from areno.api.algorithms import get_algorithm
from areno.api.data_utils import response_to_tokens_and_mask
from areno.api.openai_chat import build_chat_completion_response, messages_to_prompt_tokens
from areno.api.tokenizer import _looks_chat_formatted, has_chat_template, normalize_token_ids

logger = logging.getLogger(__name__)


def build_trainer(
    model_path, *, backend, tp_size, world_size, lora, base_model, max_running, progress_interval, eager, attention
):
    lr = float(os.environ.get("ARENO_TRAIN_LR", "1e-5"))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("ARENO_TRAIN_LR must be finite and positive")
    if backend not in (BackendType.CUDA, MLX):
        raise ValueError("online training requires CUDA or MLX")
    if tp_size < 1 or world_size < 1 or world_size % tp_size:
        raise ValueError("--world-size must be a positive multiple of --tp-size")
    common = dict(
        model_path=model_path,
        base_model_name_or_path=base_model,
        max_running_prompts=max_running,
        decode_progress_interval_s=progress_interval,
        lora=lora,
        optimizer={"lr": lr},
    )
    if backend == MLX:
        if world_size != 1 or tp_size != 1 or (lora and lora.qlora):
            raise ValueError("online MLX training requires one device and unquantized weights")
        config = MlxConfig(**common, keep_rollout_state=False)
    else:
        config = CudaConfig(
            **common,
            tp_size=tp_size,
            runtime={"eager_decode": eager, "attn_backend": attention, "keep_rollout_state": False},
        )
    return Trainer(world_size, model_path, backend_type=backend, custom_config=config)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Example(Payload):
    prompt: str = Field(min_length=1, max_length=131072)
    response: str = Field(min_length=1, max_length=131072)


class Message(Payload):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def validate_message(self):
        if self.content is None and not self.tool_calls:
            raise ValueError("a message needs content or assistant tool calls")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages can contain tool calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool result needs tool_call_id")
        return self


class ChatContext(Payload):
    messages: list[Message] = Field(min_length=1)
    tools: list[dict] | None = None


class ChatExample(ChatContext):
    response: str = Field(min_length=1, max_length=131072)


class SampleRequest(Payload):
    prompt: str = Field(min_length=1, max_length=131072)
    n: int = Field(default=4, ge=2, le=16)
    max_tokens: int = Field(default=512, ge=1, le=16384)


class AgentSample(ChatContext):
    n: int = Field(default=4, ge=2, le=16)
    max_tokens: int = Field(default=512, ge=1, le=16384)
    tool_choice: str | dict | None = None


class AgentStep(Payload):
    group_id: str = Field(min_length=1, max_length=64)
    index: int = Field(ge=0)
    turn: int = Field(ge=1)
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=16384)
    tool_choice: str | dict | None = None


class ScoredGroup(Payload):
    group_id: str = Field(min_length=1, max_length=64)
    rewards: list[Annotated[float, Field(ge=-1e6, le=1e6)]] = Field(min_length=2, max_length=16)
    turn_counts: list[Annotated[int, Field(ge=1)]] | None = Field(default=None, max_length=16)


class SaveRequest(Payload):
    expected_version: int | None = Field(default=None, ge=0)


class Block(Payload):
    mini_bs: int = Field(default=1, ge=1, le=64)
    save: bool = False


class SupervisedBlock(Block):
    algo: Literal["sft"]
    examples: list[Example | ChatExample] = Field(min_length=1, max_length=64)


class PolicyBlock(Block):
    algo: Literal["grpo", "gspo"]
    groups: list[ScoredGroup] = Field(min_length=1, max_length=16)


@dataclass(slots=True)
class Turn:
    prompt: list[int]
    sequence: RolloutSequence
    has_tool_calls: bool = False


@dataclass(slots=True)
class Trajectory:
    # Each model call has its own exact causal context. Only the reward is shared.
    turns: list[Turn]
    messages: list[dict] | None = None
    tools: list[dict] | None = None


def chat_prompt(tokenizer, messages: list[dict], tools: list[dict] | None) -> list[int]:
    if not has_chat_template(tokenizer):
        raise HTTPException(422, "agentic training requires a chat template")
    for tool in tools or []:
        fn = tool.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise HTTPException(422, "expected OpenAI function tools")
    try:
        return messages_to_prompt_tokens(tokenizer, messages, tools=tools)
    except Exception as exc:  # Tokenizer templates raise model-specific rendering errors.
        raise HTTPException(422, "cannot render agent messages with the model chat template") from exc


class Training:
    """Only the event loop mutates the cache and version. Workers see one phase at a time."""

    def __init__(self, state, trainer: Trainer):
        self.state = state
        self.trainer = trainer
        self.groups: OrderedDict[str, list[Trajectory]] = OrderedDict()
        self.version = 0
        self.directory = os.environ.get("ARENO_TRAIN_DIR")
        self.limit = int(os.environ.get("ARENO_TRAIN_MAX_UPDATES", "0"))
        self.autosave = os.environ.get("ARENO_TRAIN_AUTOSAVE") == "1"
        self.checkpoint = None
        if self.limit < 0 or (self.autosave and not self.directory):
            raise ValueError("expected nonnegative ARENO_TRAIN_MAX_UPDATES and a checkpoint directory for autosave")

    def group(self, key: str) -> list[Trajectory]:
        if key not in self.groups:
            raise HTTPException(409, "unknown, evicted or stale group_id; sample again")
        return self.groups[key]

    def continuation(self, request: AgentStep) -> Trajectory:
        group = self.group(request.group_id)
        if request.index >= len(group) or group[request.index].messages is None:
            raise HTTPException(422, "expected a chat trajectory at this index")
        trajectory = group[request.index]
        if request.turn != len(trajectory.turns):
            raise HTTPException(409, "trajectory already advanced or turn is stale")
        return trajectory

    async def _generate(self, prompt: list[int], n: int, max_tokens: int) -> list[RolloutSequence]:
        if not prompt or len(prompt) + max_tokens > self.state.max_model_len:
            raise HTTPException(422, "empty prompt or context limit exceeded")
        params = SamplingParams(max_new_tokens=max_tokens, stop_token_ids=list(self.state.stop_token_ids))
        (result,) = await self.trainer.rollout_token_batch_async([prompt], n_samples=n, sampling_params=params)
        seqs = result.sequences
        if len(seqs) != n or any(
            not s.resp_tokens
            or len(s.resp_tokens) != len(s.resp_logprobs)
            or not all(map(math.isfinite, s.resp_logprobs))
            for s in seqs
        ):
            raise HTTPException(502, "incomplete rollout or invalid behavior logprobs")

        return seqs

    def _text_prompt(self, text: str) -> list[int]:
        # Preserve preformatted prompts unless the server must enforce its template.
        if not self.state.disable_thinking and _looks_chat_formatted(text):
            return normalize_token_ids(self.state.tokenizer.encode(text))
        # Use the same chat encoder as evaluation, including native tokenizers.
        return messages_to_prompt_tokens(self.state.tokenizer, [{"role": "user", "content": text}])

    async def sample(self, request: SampleRequest | AgentSample | AgentStep):
        tokenizer = self.state.tokenizer
        if isinstance(request, SampleRequest):
            prompt = self._text_prompt(request.prompt)
            seqs = await self._generate(prompt, request.n, request.max_tokens)
            texts = [tokenizer.decode(s.resp_tokens, skip_special_tokens=True) for s in seqs]
            return self._store([Trajectory([Turn(prompt, seq)]) for seq in seqs], completions=texts)

        messages = [message.model_dump(exclude_none=True) for message in request.messages]
        if isinstance(request, AgentStep):
            previous = self.continuation(request)
            calls = previous.messages[-1].get("tool_calls", [])
            if calls:
                expected = [call["id"] for call in calls]
                if (
                    any(m.role != "tool" for m in request.messages)
                    or [m.tool_call_id for m in request.messages] != expected
                ):
                    raise HTTPException(422, "supply one tool result per call in order with matching tool_call_id")
            elif any(m.role != "user" for m in request.messages):
                raise HTTPException(422, "expected user feedback after an assistant text reply")
            messages = previous.messages + messages
            tools = previous.tools
            n = 1
        else:
            tools = request.tools
            n = request.n
        prompt = chat_prompt(tokenizer, messages, tools)
        seqs = await self._generate(prompt, n, request.max_tokens)
        choices = build_chat_completion_response(
            tokenizer=tokenizer,
            model=self.state.model_path,
            prompt_tokens=len(prompt),
            response_ids=[s.resp_tokens for s in seqs],
            finish_reasons=["length" if len(s.resp_tokens) >= request.max_tokens else "stop" for s in seqs],
            tools=tools,
            tool_choice=request.tool_choice,
            tool_call_parser=self.state.tool_call_parser,
        )["choices"]
        if isinstance(request, AgentStep):
            # A concurrent step or cache eviction may have won during generation.
            group = [self.continuation(request)]
            choices[0]["index"] = request.index
        else:
            group = [Trajectory([], tools=tools) for _ in seqs]
        for trajectory, choice, seq in zip(group, choices, seqs, strict=True):
            message = choice["message"]
            trajectory.turns.append(Turn(prompt, seq, bool(message.get("tool_calls"))))
            trajectory.messages = [*messages, message]
            choice["turn"] = len(trajectory.turns)
        if isinstance(request, AgentStep):
            return {"group_id": request.group_id, "version": self.version, "choices": choices}
        return self._store(group, choices=choices)

    def _store(self, group: list[Trajectory], **output) -> dict:
        key = uuid4().hex
        self.groups[key] = group
        if len(self.groups) > 16:
            self.groups.popitem(last=False)
        return {"group_id": key, "version": self.version, **output}

    def rows(self, block: SupervisedBlock | PolicyBlock) -> list[TrainSequence]:
        eos = self.state.eos_token_id
        rows = []
        if isinstance(block, SupervisedBlock):
            for ex in block.examples:
                tokenizer = self.state.tokenizer
                if isinstance(ex, ChatExample):
                    prompt = chat_prompt(tokenizer, [m.model_dump(exclude_none=True) for m in ex.messages], ex.tools)
                else:
                    prompt = self._text_prompt(ex.prompt)
                tokens, mask = response_to_tokens_and_mask(prompt, ex.response, tokenizer, eos)
                if len(tokens) > self.state.max_model_len or not any(mask) or all(mask):
                    raise HTTPException(422, "invalid prompt/target or context limit exceeded")
                rows.append(TrainSequence(tokens=tokens, prompt_mask=mask, eos_token_id=eos or 0))
            return rows

        if len({g.group_id for g in block.groups}) != len(block.groups):
            raise HTTPException(422, "duplicate group_id")
        for group in block.groups:
            trajectories = self.group(group.group_id)
            if len(trajectories) != len(group.rewards):
                raise HTTPException(422, "supply one reward per trajectory, in order")
            counts = [len(t.turns) for t in trajectories]
            if group.turn_counts is None and max(counts) > 1:
                raise HTTPException(422, "include turn_counts for multi-turn groups")
            if group.turn_counts is not None and group.turn_counts != counts:
                raise HTTPException(409, "trajectory lengths changed; check the scored turns")
            if max(group.rewards) == min(group.rewards):
                continue
            # Center before the float32 group reduction to avoid cancellation for large offsets.
            minimum = min(group.rewards)
            centered = [r - minimum for r in group.rewards]
            advantages = compute_batch_group_advantages(centered, [len(trajectories)])
            for trajectory, reward, advantage in zip(trajectories, group.rewards, advantages, strict=True):
                trajectory_id = len(rows) if trajectory.messages is not None else None
                for turn in trajectory.turns:
                    prompt, seq = turn.prompt, turn.sequence
                    mask = []
                    if turn.has_tool_calls:
                        response_mask = _tool_call_loss_mask(self.state.tokenizer, seq.resp_tokens)
                        if not all(response_mask):
                            mask = [False] * len(prompt) + response_mask
                    rows.append(
                        TrainSequence(
                            tokens=prompt + seq.resp_tokens,
                            prompt_len=len(prompt),
                            loss_mask=mask,
                            trajectory_id=trajectory_id,
                            scalar_advantage=advantage,
                            logprobs=[0.0] * len(prompt) + seq.resp_logprobs,
                            reward=reward,
                            eos_token_id=eos or 0,
                            routed_experts=seq.routed_experts,
                        )
                    )
        if not rows:
            raise HTTPException(422, "all groups have constant rewards; no learning signal")
        return rows

    async def _write_checkpoint(self) -> str:
        path = Path(self.directory) / f"step-{self.version}-{uuid4().hex}"
        self.checkpoint = await asyncio.to_thread(self.trainer.save_checkpoint, str(path))
        return self.checkpoint

    @asynccontextmanager
    async def _pause_rollouts(self):
        state = self.state
        state.rollout_session_started = False
        try:
            await state.engine.end_rollout_session_async()
        except Exception:
            state.closing = True
            raise
        try:
            yield
        finally:
            try:
                await state.engine.begin_rollout_session_async()
                state.rollout_session_started = True
            except Exception as exc:
                state.closing = True
                logger.exception("Cannot reopen rollout session")
                raise HTTPException(503, "rollout restart failed; restart the server") from exc

    async def run_exclusive(self, block: SupervisedBlock | PolicyBlock | SaveRequest):
        try:
            if not isinstance(block, SaveRequest) and self.limit and self.version >= self.limit:
                raise HTTPException(409, "training update limit reached")
            if (isinstance(block, SaveRequest) or block.save) and not self.directory:
                raise HTTPException(422, "set ARENO_TRAIN_DIR on the server to allow checkpoints")
            await asyncio.gather(*self.state.active_tasks, return_exceptions=True)
            if isinstance(block, SaveRequest):
                if block.expected_version is not None and block.expected_version != self.version:
                    raise HTTPException(409, "model version changed; check /train/status")
                async with self._pause_rollouts():
                    try:
                        return {"version": self.version, "checkpoint": await self._write_checkpoint()}
                    except Exception as exc:
                        logger.exception("Failed to save the serving model")
                        raise HTTPException(500, "checkpoint failed; check server log") from exc

            return await self._update(block)
        finally:
            self.state.admission.release()

    async def _update(self, block: SupervisedBlock | PolicyBlock):
        rows = self.rows(block)
        loss_fn = get_algorithm(block.algo).default_loss_fn
        self.groups.clear()
        async with self._pause_rollouts():
            try:
                metrics = await asyncio.to_thread(self.trainer.train, rows, loss_fn, mini_bs=block.mini_bs)
                self.version += 1
                result = {
                    "version": self.version,
                    "algo": block.algo,
                    "rows": len(rows),
                    "metrics": {k: v for k, v in metrics.items() if isinstance(v, float | int) and math.isfinite(v)},
                }
                self.checkpoint = None
                if block.save or self.autosave:
                    try:
                        result["checkpoint"] = await self._write_checkpoint()
                    except Exception:
                        logger.exception("Failed to save the applied online update")
                        result["checkpoint_error"] = "update applied but checkpoint failed; check server log"
                return result
            except Exception as exc:
                logger.exception("Online training failed")
                raise HTTPException(500, "update failed; weights may have changed, inspect before retrying") from exc


def install_training(app, state, trainer, token):
    training = Training(state, trainer)

    async def authenticate(request: Request):
        if not secrets.compare_digest(request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "invalid training credential")

    @app.get("/train/status", dependencies=[Depends(authenticate)])
    async def status():
        async with state.admission:
            if state.closing:
                raise HTTPException(503, "server unavailable")
            return {
                "pid": os.getpid(),
                "model": state.model_path,
                "context": state.max_model_len,
                "disable_thinking": state.disable_thinking,
                "version": training.version,
                "checkpoint": training.checkpoint,
            }

    @app.post("/train/rollout", dependencies=[Depends(authenticate)])
    async def sample(request: SampleRequest | AgentSample | AgentStep):
        task = await state.admit(training.sample, request)
        return await asyncio.shield(task)

    async def submit(block: SupervisedBlock | PolicyBlock | SaveRequest):
        # Enter the FIFO in this request, before a later reader can slip past.
        # Transfer release to the shielded task so disconnect cannot interrupt a write.
        await state.admission.acquire()
        if state.closing:
            state.admission.release()
            raise HTTPException(503, "server is shutting down")
        task = asyncio.create_task(training.run_exclusive(block))
        state.training_tasks.add(task)
        task.add_done_callback(state.training_tasks.discard)
        return await asyncio.shield(task)

    @app.post("/train", dependencies=[Depends(authenticate)])
    async def train(block: Annotated[SupervisedBlock | PolicyBlock, Body(discriminator="algo")]):
        return await submit(block)

    @app.post("/save", dependencies=[Depends(authenticate)])
    async def save(request: SaveRequest | None = None):
        return await submit(request or SaveRequest())

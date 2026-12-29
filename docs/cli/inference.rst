:orphan:

Inference CLI reference
=======================

``areno serve``

Start an OpenAI-compatible HTTP server backed by the native AReno runtime.
The server exposes ``/v1/chat/completions``, accepts standard chat-completion
``tools`` fields, and normally keeps one rollout session open for the process lifetime
so rollout and scheduler state can be reused across requests. Linux selects
CUDA; Apple Silicon selects MLX.

.. code-block:: bash

   areno serve \
     --model-path /path/to/hf/checkpoint \
     --tp-size 1 \
     --world-size 1 \
     --host 0.0.0.0 \
     --port 8000

areno serve
-----------

Serve chat completions or generate one text reply.

Options:

``--run-once``
   Generate one text reply from ``--prompt``, print the reply, and exit.
   This mode uses the serving runtime in the same process.

``--prompt TEXT``
   User message for ``--run-once``. AReno applies the model's chat template.

``--temperature FLOAT``, ``--top-p FLOAT``, ``--top-k INTEGER``
   Sampling options for ``--run-once``. Defaults are ``1.0``, ``1.0``, and
   ``-1``, respectively.

``--sgl-jev``
   Serve SGLang-compatible typed decisions through the existing LM head on
   CUDA or MLX. Cannot be combined with the scalar-head
   ``--decision-checkpoint`` option. See :doc:`../concepts/jev`
   for the distinction from scalar-head JEV.

``--bi-attn / --no-bi-attn``
   With ``--sgl-jev``, enable bidirectional full attention on CUDA or MLX.
   By default, restore the checkpoint's attention mode; explicitly disabling
   it for a bidirectional checkpoint is rejected. Label scoring uses only
   the prompt, without appending candidate answers.

``--model-path TEXT``
   Local checkpoint/tokenizer path or remote model repo ID. Required.

``--model-hub [hf|modelscope]``
   Remote hub used when ``--model-path`` is not a local path. Use
   ``--model-hub hf`` for Hugging Face and ``--model-hub modelscope`` for
   ModelScope. Default: ``modelscope``.

``--tp-size INTEGER``
   Tensor parallel size. Default: ``1``. MLX requires ``1``.

``--world-size INTEGER``
   Total number of local worker ranks. Default: ``1``. MLX requires ``1``.

``--host TEXT``
   HTTP bind host. Default: ``0.0.0.0``.

``--port INTEGER``
   HTTP bind port. Default: ``8000``.

``--max-running-prompts INTEGER``
   Maximum concurrent rollout prompts per request chunk. Default: ``16``.

``--default-max-tokens INTEGER``
   Max generated tokens in ``--run-once`` mode and the default for HTTP
   requests that omit a token budget. Default: ``1024``.

``--decode-progress-interval-s FLOAT``
   Worker decode progress log interval. Default: ``0.0``.

``--eager-decode``
   Disable decode CUDA graph and run rollout decode eagerly. CUDA only; MLX
   does not use this setting.

``--attn-backend [flash|native]``
   Attention backend. Default: ``flash``. Use ``native`` to run without
   ``flash-attn`` on the areno_accel native compatibility path. AReno
   automatically falls back to ``native`` on flash-attn-unsupported GPUs such
   as Tesla T4 and prints a warning. ``native`` is slower than ``flash`` on
   supported GPUs.
   This setting is CUDA only; MLX uses the attention implementation supplied
   by the loaded MLX model.

``--speculative-draft-tokens INTEGER``
   Speculative decoding: draft this many tokens per step with the checkpoint's
   MTP layer and verify them in one target forward. Default: ``0`` (off).
   Requires the CUDA backend, ``--attn-backend flash``, and a checkpoint that
   ships MTP layers (``num_nextn_predict_layers > 0``, currently the bailing_v3
   family); serve rejects the flag otherwise. ``2`` is the practical setting for
   a single-layer MTP head.

``--disable-thinking``
   Pass ``enable_thinking=False`` to tokenizer chat templates when supported.
   Use this when serving a model whose chat template supports a thinking-mode
   switch and you want normal responses without reasoning spans. Tokenizers
   that do not accept ``enable_thinking`` automatically fall back to their
   normal chat-template call.

``world-size`` must be divisible by ``tp-size``.

Examples
--------

Single reply
~~~~~~~~~~~~

.. code-block:: bash

   areno serve --run-once \
     --model-path /path/to/model \
     --lora-adapter-path /path/to/adapter \
     --prompt 'Continue the sequence: 1, 1, 2, 3, 5, 8,' \
     --temperature 0.7 --top-p 0.8 --top-k 20

Single-rank server
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   areno serve \
     --model-path /path/to/model \
     --tp-size 1 \
     --world-size 1 \
     --port 8000

TP4 server
~~~~~~~~~~

.. code-block:: bash

   areno serve \
     --model-path /path/to/model \
     --tp-size 4 \
     --world-size 4 \
     --port 8000

Chat completion request
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   curl http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "areno",
       "messages": [
         {"role": "user", "content": "Solve 12 * 13."}
       ],
       "max_tokens": 128,
       "temperature": 0.0
     }'

Request fields
--------------

``POST /v1/chat/completions``

.. list-table::
   :header-rows: 1
   :widths: 24 26 50

   * - Field
     - Type
     - Description
   * - ``model``
     - ``str | None``
     - Optional model name echoed by the client.
   * - ``messages``
     - ``list[ChatMessage]``
     - Required chat messages.
   * - ``max_tokens``
     - ``int | None``
     - Generated token budget.
   * - ``max_completion_tokens``
     - ``int | None``
     - Alternative generated token budget.
   * - ``temperature``
     - ``float``
     - Sampling temperature. Defaults to ``1.0``; use ``0.0`` for greedy
       decoding.
   * - ``top_p``
     - ``float``
     - Nucleus sampling threshold.
   * - ``top_k``
     - ``int``
     - Top-k sampling threshold. Defaults to ``-1``; non-positive values
       disable top-k filtering.
   * - ``n``
     - ``int``
     - Number of completions per prompt.
   * - ``stream``
     - ``bool``
     - Streaming flag. ``true`` is not supported.
   * - ``stop``
     - ``str | list[str] | None``
     - Stop string or list of stop strings.
   * - ``seed``
     - ``int | None``
     - Deterministic sampling seed when sampling is enabled.
   * - ``tools``
     - ``list[Tool] | None``
     - OpenAI-compatible function tools. The same model-native tool-call
       parser used by agentic rollout converts generated tool-call text into
       ``message.tool_calls`` for supported model families.
   * - ``tool_choice``
     - ``str | dict | None``
     - Optional tool-choice directive, including a forced function name.

``ChatMessage`` fields:

``role``
   Usually ``system``, ``user``, ``assistant``, or ``tool``.

``content``
   Message content as ``str | list | None``.

Multimodal content
------------------

For a checkpoint with a compatible processor, ``content`` may be a list of
text, image, audio, and video parts. AReno accepts OpenAI-style ``*_url``
parts and forwards normalized media references to the checkpoint processor:

.. code-block:: json

   {
     "role": "user",
     "content": [
       {"type": "video_url", "video_url": {"url": "/data/clip.mp4"}},
       {"type": "audio_url", "audio_url": {"url": "/data/clip.wav"}},
       {"type": "text", "text": "Describe the synchronized event."}
     ]
   }

Supported part types are ``image_url``, ``audio_url``, ``video_url``, and
``input_audio``. The direct processor forms ``image``, ``audio``, and
``video`` are also accepted. ``input_audio`` contains base64 data and a format
such as ``wav`` or ``mp3``. Local paths are resolved on the server, not on the
client, so the media files must be visible to the serving process. Data URLs
can be used when the client and server do not share a filesystem.

Media support depends on the loaded model processor. See
:doc:`../concepts/multimodal-inputs` for serving and training guidance.

Continuous batching behavior
----------------------------

The server runs inside a long-lived rollout session. Compatible requests can be
admitted into an active worker decode loop through continuous batching; requests
with different generation settings are scheduled separately. Requests are
compatible when these fields match:

* generated token budget
* temperature
* top-p
* top-k
* seed
* stop token ids
* EOS token id

Requests with different generation settings are scheduled separately.

On MLX, the long-lived scheduler is in process and uses one model on unified
memory. Continuous batching is not established merely by sending concurrent
HTTP requests: a black-box test should submit short probes while earlier long
requests are active and verify that a probe completes before the earlier group
has drained.

Decode progress logs
--------------------

Set ``--decode-progress-interval-s`` to a positive value to print worker decode
progress:

.. code-block:: text

   rollout decode progress: dp=0/4 active=32 cuda_graph=True tokens_per_second=2810.7

``tokens_per_second`` is the scheduled decode throughput for that DP worker in
the reporting window. It excludes prefill and is not the same as end-to-end
request throughput. ``cuda_graph=True`` means the worker used CUDA graph replay
for at least one decode step in that window; ``False`` means the window ran
eagerly.

The ``cuda_graph`` field and DP-worker interpretation apply to CUDA logs. MLX
does not report CUDA graph state.

Tool calls
----------

``areno serve`` supports the Chat Completions tool-call shape and reuses the
same tool-call parser as agentic rollout:

.. code-block:: python

   from openai import OpenAI

   client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
   response = client.chat.completions.create(
       model="areno",
       messages=[{"role": "user", "content": "Choose a move: left or right."}],
       tools=[
           {
               "type": "function",
               "function": {
                   "name": "choose_move",
                   "parameters": {
                       "type": "object",
                       "properties": {
                           "direction": {"type": "string", "enum": ["left", "right"]},
                       },
                       "required": ["direction"],
                   },
               },
           }
       ],
       tool_choice={"type": "function", "function": {"name": "choose_move"}},
   )

   print(response.choices[0].message.tool_calls)

Tool-call parsing is selected from the model/tokenizer family. Current parsers
cover Qwen/Qwen3.5/MiniCPM-style ``<tool_call>`` blocks, Gemma4 tool-call
blocks, and generic JSON tool-call output.

Help
----

.. code-block:: bash

   areno serve --help

.. _rsi-blocking-updates:

Blocking updates on a live chat server
--------------------------------------

Set a secret ``ARENO_TRAIN_TOKEN`` before starting the process to register
``POST /train``, ``POST /train/rollout``, ``POST /save`` and ``GET /train/status``.
Without it these routes are absent. Bind to loopback and send
``Authorization: Bearer <token>`` on each of these routes. Ordinary chat stays
unauthenticated. Keep the credential out of prompts and share it only with trusted clients.

.. code-block:: bash

   export ARENO_TRAIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
   ARENO_TRAIN_LR=1e-5 ARENO_TRAIN_DIR=./checkpoints \
     areno serve --model-path "$MODEL" --host 127.0.0.1 --port 8000 \
       --world-size 1 --tp-size 1 --attn-backend native --lora-rank 8

The server uses one trainable Trainer for chat and training. Allow room for
gradients, optimizer state and activations. On CUDA, the number of
data-parallel replicas is ``world_size / tp_size``. MLX requires a single
device. Speculative decoding, JEV serving, MLX
Q4 and MLX QLoRA are excluded. Without a LoRA rank or adapter, the server
performs full training. The learning rate defaults to 1e-5.

A training block queues for exclusive access. Earlier generations finish,
including those whose clients disconnected. Later generations wait. The
server closes the rollout session, accumulates all microbatches into one
optimizer update, optionally saves, reopens the session and returns the
version, algorithm, row count and metrics. Concurrent blocks run serially.
Health checks remain available. No judge, tool or nested generation runs
inside the exclusive phase.

For supervised text, submit one to 64 prompt/response pairs to ``POST /train``.

.. code-block:: json

   {"algo":"sft","examples":[{"prompt":"What is 3 + 4?","response":"7"}],"mini_bs":1,"save":true}

An SFT example can replace ``prompt`` with OpenAI ``messages`` and optional
function ``tools``. Provide the verified assistant ``response`` as text in
the model's native format. Earlier messages are masked as context.

For GRPO or GSPO, call ``POST /train/rollout`` first.
This samples 2 to 16 completions and keeps token IDs
and behavior log probabilities on the server.

.. code-block:: json

   {"prompt":"Draw a red circle in SVG.","n":3,"max_tokens":512}

The response contains ``group_id``, ``version`` and ordered ``completions``.
Score them externally, then send ``POST /train`` with one finite reward per
completion in the original order. Replace the example ID with the real ID.

.. code-block:: json

   {"algo":"grpo","groups":[{"group_id":"returned-id","rewards":[0.9,0.5,0.0]}]}

Use ``gspo`` for sequence-level ratios. Only the latest 16 groups are retained.
All expire when an update starts. HTTP 409 means sample again. A group
with identical scores is skipped. An entirely flat block returns HTTP 422.
Both modes default to ``mini_bs=1`` and ``save=false``. Saved checkpoints
use unique paths under the server's ``ARENO_TRAIN_DIR``. A
``checkpoint_error`` means the in-memory update succeeded but saving failed.

Agentic rollouts
~~~~~~~~~~~~~~~~

For a tool task, start a group with ``POST /train/rollout`` using chat
``messages``, optional function ``tools`` and ``tool_choice``. The model must
have a chat template. This path accepts text messages and tool calls.

.. code-block:: json

   {
     "messages": [{"role": "user", "content": "Look up the result of game 7."}],
     "tools": [{"type": "function", "function": {
       "name": "lookup", "parameters": {"type": "object",
       "properties": {"id": {"type": "integer"}}, "required": ["id"]}
     }}],
     "tool_choice": "required", "n": 2
   }

To inspect one inference response in an RSI session, put a chat request
on the first line of a JSONL file. Include the function definitions in
the top-level ``tools`` array. Naming a tool in a prompt alone does not
expose it to the model.

.. code-block:: bash

   python3 "$ARENO_EVAL_SCRIPT" --infer cases.jsonl

The helper sends just that case to ``POST /v1/chat/completions`` and
returns ``tools_sent`` and the full ``choice``. Inspect
``choice.message.tool_calls`` even when ``content`` is null. This does
not create a rollout group or record an evaluation.

For training, ``POST /train/rollout`` returns ``group_id``, ``version`` and OpenAI-style ``choices``.
Each choice contains its original ``index``, a one-based ``turn`` and a
``message``. For single-action tasks such as Bash Game, score the returned
tool calls and submit the group as above.

For another turn, execute the allowed tools in the caller's environment.
Post only the new observations to ``/train/rollout`` with the choice's
``group_id``, ``index`` and latest ``turn``. Replace the placeholder IDs
with those returned by the server. Match every tool call in order.
After a text reply, supply user feedback as a ``user`` message.

.. code-block:: json

   {"group_id":"returned-id","index":0,"turn":1,
    "messages":[{"role":"tool","tool_call_id":"returned-call-id","content":"Draw"}]}

The server retains the conversation and tools for that choice and returns
one new choice with an incremented ``turn``. A stale turn returns HTTP 409.
When finished, submit one reward per trajectory to ``POST /train`` in
original choice order. Include the final turn counts for multi-turn groups.

.. code-block:: json

   {"algo":"gspo","groups":[{"group_id":"returned-id","turn_counts":[2,1],"rewards":[1,0]}]}

Each model call contributes a separate row with its sampled tokens,
behavior log probabilities and original context. Previous messages and
tool observations are masked. Turns share one trajectory advantage.
``mini_bs`` counts whole trajectories and ``rows`` counts model calls.

Saving the current weights
~~~~~~~~~~~~~~~~~~~~~~~~~~

To save the current weights after evaluation or retry a failed checkpoint,
send ``POST /save`` with an empty body or ``{}``. To save only the version you
evaluated, include its number in the request.

.. code-block:: json

   {"expected_version": 3}

Saving waits in the same queue as training. If the version has changed
by the time the request runs, the server returns HTTP 409. A successful
save returns ``version`` and ``checkpoint`` and updates ``GET /train/status``.
It preserves the version, update budget and sampled groups. The server
chooses a fresh path under ``ARENO_TRAIN_DIR`` and writes a PEFT adapter
for LoRA or a native checkpoint for full training.

Updates take effect immediately. Versions and unsaved weights are local
to this process. There is no automatic rollback. Disconnecting does not
abort a running update. Inspect the server before retrying an interrupted
request or HTTP 500. If the rollout session cannot restart, the server
stops admitting work and requires a restart.


.. _rsi-launcher:

Running Pi with areno-rsi
-------------------------

See :doc:`../concepts/rsi` for how Pi uses feedback to train and evaluate
the model serving its own requests.

From this checkout, use a trusted tool-calling model and a concrete goal.
The launcher needs Bash, Git, Python 3.10+, curl and a CUDA or Apple Silicon host.
It checks for a compatible Pi on PATH, in the Pi agent directory, and in
the launcher cache. If needed, it
runs the `official Pi installer <https://pi.dev/>`_ non-interactively to
install the latest release. Private Pi and Node installations live under
``ARENO_RSI_HOME`` (default ``~/.cache/areno-rsi``).

The launcher checks the latest commit on the AReno ``main`` branch.
It skips pip when that commit matches the editable checkout's HEAD or the
Git commit recorded by pip for ``PYTHON`` (default ``python3``). When needed,
the launcher clones the target commit into its cache and leaves your
checkout untouched.

If the installed commit is missing, unknown, or different, the launcher
runs ``python -m pip install -e . --no-build-isolation`` in the target
checkout using the current Python environment. Pip can install or update
dependencies if the environment does not satisfy AReno's requirements.
Use ``--dry-run`` to check the remote commit and preview the decision.
Use ``--offline`` to skip Git checks and both installations. Supply a local
checkpoint directory or a model ID already cached by the selected hub.
Use ``--no-install`` to skip the same setup steps while allowing model downloads.
For a standalone script, set ``ARENO_RSI_SOURCE`` to an existing checkout.

.. code-block:: bash

   ./areno-rsi --ckpt Qwen/Qwen3.5-4B \
     --prompt 'Train yourself on high-precision floating-point division, then save your checkpoint.'

Pass a local directory or a model ID. Remote checkpoints come from
ModelScope by default. Use ``--model-hub hf`` for Hugging Face.
To start an interactive session with the default provider, run

.. code-block:: bash

   ./areno-rsi --ckpt Qwen/Qwen3.5-4B

The terminal shows the selected provider, download progress from its SDK,
and the resolved checkpoint directory. A cached model may need no download.

In a terminal, Pi opens its interactive interface. You can watch tool calls,
read their results, and send follow-up messages. Use ``--prompt`` or
``--prompt-file goal.txt`` to send the first message automatically, or type it
in Pi. Press Ctrl+D on an empty input line to exit. Specify any judge,
training schedule and stopping criteria in the prompt.

Goal mode is on by default. ``--goal TEXT`` is an alias for ``--prompt TEXT``.
The launcher loads ``scripts/rsi-goal.mjs`` from the selected AReno checkout,
including in offline mode. No extra Pi package is needed. Use ``--no-goal``
to disable automatic checks and continuations.

Pi records the criteria once with the ``rsi_goal`` tool. For a training
goal, the extension verifies that the live version advanced. If the user
requests a minimum score, it checks the latest measurement of the current
version in the judge's units. No intermediate measurements are required.
If evidence is missing, Pi gets another turn. A repeated check without
progress, a blocker or an interruption pauses automatic continuation.
Pi handles qualitative criteria and any budget in the prompt.

In the terminal, use ``/goal`` to inspect the current goal, ``/goal pause``
to pause automatic continuation, ``/goal resume`` to resume in the same
session, or ``/goal TEXT`` to set a new objective while idle. Pausing
does not cancel an update already submitted to the server.

``areno-rsi`` adds instructions for the dataset preparation, evaluation,
training and saving skills to your first user message. Pi keeps its
standard system prompt. A leading ``/skill:`` command still selects a
skill, and follow-up messages pass through unchanged.

Use ``--print`` to run one prompt and exit. The launcher selects this mode
automatically when standard input or output is redirected. This mode
requires a prompt and copies Pi's output to ``pi.log``. In goal mode an
unfinished goal returns a nonzero exit code. Inspect ``goal.json`` in
the run directory for the recorded plan and latest status.

Pass ``--disable-thinking`` to ``areno-rsi`` or set ``ARENO_DISABLE_THINKING=1``
before launch. The server applies ``enable_thinking=False`` to supported chat
templates for Pi, evaluation, rollout turns and SFT prompts. Pi and its
skills inherit the setting. Requests need no extra fields and cannot
override the server setting. With thinking disabled, a training ``prompt``
is one user message even when it contains chat markers. Use ``messages``
for multi-turn context. SFT targets stay unchanged.

Check ``disable_thinking`` in ``GET /train/status`` to verify the session
setting. By default, the template chooses its thinking mode. Pi's own
``--thinking off`` setting stays unchanged.

The launcher forwards ``--tp-size``, ``--world-size`` and
``--max-running-prompts`` to the local LoRA server. Tensor parallelism
defaults to one device and the prompt limit defaults to two.
``--world-size`` defaults to ``--tp-size`` and must be divisible by it.
On CUDA, ``--world-size 8 --tp-size 1`` runs eight data-parallel replicas.

After an authenticated ``GET /train/status`` succeeds, Pi starts in a
fresh run directory. Both interactive and
``--print`` sessions load the skills from the AReno checkout's
``.agents/skills`` directory. In an interactive session, send these two
messages in order. Wait for the training result before sending the second.

.. code-block:: text

   /skill:areno-serve-train Train yourself on high-precision floating-point division.

.. code-block:: text

   /skill:areno-serve-save Save the updated checkpoint.

The skills can run independently in any order. Provide your own cases or
use ``areno-rsi-dataset-prepare`` to write training data, evaluation data
or both. The helper's ``init`` action replaces the supplied splits and
``extend`` appends to them. The default files are ``train.jsonl`` and
``eval.jsonl``.

Training sends one block to the live server. For self-improvement, Pi
calls ``areno-serve-eval`` separately before training and after updates.
Use ``/skill:areno-serve-eval`` to request an evaluation at any time.
For exact match, each case needs a ``prompt`` and an ``expected`` string.
A custom Python judge can score other tasks. Each call scores the supplied
cases afresh. The launcher records individual scores and category averages
in ``eval-results.jsonl``. Compare results from the same cases and judge.

The save command writes a separate copy of the trained LoRA adapter.
Use ``/skill:areno-debug-runtime`` to investigate a failure.

Chat requests with ``stream=true`` get buffered
OpenAI-compatible SSE events after generation, including tool calls.
Pi has local shell access. The private configuration and work directory
do not sandbox filesystem or network access. Run untrusted tasks in an
isolated environment.

The launcher enables autosave and leaves the update count open by default.
Pi can finish successfully without training. If weights changed, the launcher
checks the saved PEFT files before stopping its server.
Check ``result.json`` and ``serve.log`` under ``runs/rsi/run.*/``.
A saved update does not establish a quality gain. Use ``--adapter PATH``
with the same base model to continue from a saved adapter.

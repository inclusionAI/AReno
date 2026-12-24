:orphan:

Training CLI reference
======================

``areno train``

Run SFT, DPO, GSPO, GRPO, or PPO training with the local Areno backend. The
command owns the full loop: dataset loading, optional normalization, rollout,
reward scoring, loss computation, optimizer steps, metrics, and checkpoint
saving.

The command selects CUDA on Linux and MLX on native Apple Silicon. It has no
backend flag and does not fall back between runtimes. See
:doc:`../getting-started/mlx` for the MLX installation and execution model.

.. code-block:: bash

   areno train \
     --ckpt Qwen/Qwen3-0.6B \
     --dataset-path gsm8k:main \
     --dataset-loader-fn examples/math/dataset_loader.py \
     --reward-fn-path examples/math/math_verify_reward.py \
     --algo gspo \
     --tp-size 1 \
     --world-size 1 \
     --batch-size 2 \
     --n-samples 2 \
     --mini-bs 1

areno train
-----------

Start a training run.

Options are grouped into sections that match ``areno train --help``, following
the RL training loop: **Basic** (what to run plus devices), **Rollout**
(generate and score completions), **Train** (consume rollouts and update
weights), **Checkpoint** (produced artifacts), and **Observability** (logs).

Basic
~~~~~

Inputs, dataset loader, the algorithm and run length, and device counts.

``--sgl-jev``
   Train SGLang-compatible LM-label JEV on CUDA or MLX, equivalent to
   ``--algo label_jev``. Uses the existing LM head without a scalar decision
   head. See :doc:`../concepts/jev`.

``--algo rlcd``
   Run two-stage `OpenJev-RLCD <https://arxiv.org/abs/2609.38850>`_ on CUDA.
   Both stages sample rationales on-policy using the thinking template.
   The first half of updates minimizes the candidate Brier score after each
   rationale. The second half adds a leave-one-out policy gradient (weight
   0.3) with a frozen stage-one KL anchor (0.04). ``--batch-size`` counts
   questions. ``--mini-bs`` counts traces and must be a multiple of
   ``--n-samples`` (at least two). Use temperature 1 without top-k or top-p
   filtering. Allow space for the prompt, rationale and closing ``</think>``.
   Serving with the direct JEV endpoint skips the reasoning used in training.

``--algo sgl-jev-dense``
   Train CUDA LM-label JEV with teacher cross-entropy and Brier supervision, plus
   a differentiable Capability proxy. Each question supplies
   ``capability: {"tier": "standard", "gold": "<candidate name>"}``.
   Other tiers are ``easy``, ``hard`` and ``judge``. Choice questions may
   also provide a ``gold_probs`` map. The proxy uses chance-adjusted correct-label
   probability for choice, a smooth 80% decision gate for noul, and normalized
   expected-grade error for score. It also rewards probability quality through
   Brier-style and ranked probability terms. The official score is computed
   separately by the evaluator.

``--dense-reward-weight FLOAT``
   For ``--algo sgl-jev-dense``, multiply the proxy reward by this value before
   subtracting it from teacher cross-entropy plus half the teacher Brier loss.
   Defaults to 0.1.

``--bi-attn / --no-bi-attn``
   With ``--sgl-jev``, ``--algo label_jev``, or CUDA ``--algo sgl-jev-dense``,
   enable bidirectional full attention. Linear, recurrent, and sliding-window
   layers keep their attention behavior. The checkpoint records this mode and restores it on resume.
   Existing checkpoints default to causal attention.

``--ckpt TEXT``
   Actor model/tokenizer checkpoint path or remote model repo ID.

``--dataset-path TEXT``
   Training dataset path, Hugging Face ``save_to_disk`` directory, or remote
   dataset reference.

``--model-hub [hf|modelscope]``
   Remote hub used when ``--ckpt``, role checkpoints, or ``--dataset-path`` are
   not local paths. Use ``--model-hub hf`` for Hugging Face and
   ``--model-hub modelscope`` for ModelScope. Default: ``modelscope``.

Dataset references use ``repo/name``, ``repo/name:config``, or
``repo/name:config:split``. Examples: ``gsm8k:main`` and
``AI-MO/NuminaMath-TIR``.

With ``--model-hub hf``, models and datasets are downloaded automatically and
reuse the Hugging Face cache. ``repo/name::split`` selects a split without
specifying a configuration. For example, Ling payment SFT uses
``--ckpt inclusionAI/Ling-3.0-tiny``,
``--dataset-path AsystemAReno/Ling-Ting-SFT-Augment::train``, and
``--validation-dataset-path AsystemAReno/Ling-Ting-SFT-Augment::validation``.

``--dataset-path`` also accepts JSON/JSONL, Parquet, CSV/TSV, Arrow, and
``datasets.save_to_disk(...)`` directories.

``--dataset-loader-fn TEXT``
   Optional Python dataset loader function as ``file.py`` or
   ``file.py:function``.

Use ``--dataset-loader-fn`` when the raw dataset does not already match the
trainer schema. Without a loader, Areno passes dataset rows through unchanged,
except for SFT where a loader is required. See :doc:`dataset_loaders` for the
per-algorithm loader contracts.

``--validation-dataset-path TEXT``
   Optional held-out SFT dataset. AReno loads it separately and never uses it
   for optimizer updates.

``--validation-dataset-loader-fn TEXT``
   Optional validation loader. Defaults to the training dataset loader.

``--eval-interval INTEGER``, ``--eval-batches INTEGER``
   SFT validation runs every ``50`` optimizer updates by default. Limit each
   evaluation to this many batches, or omit ``--eval-batches`` to use all
   accepted validation rows. Loss is weighted by supervised target tokens.
   Results are saved as ``validation/*`` TensorBoard scalars and
   ``validation_metrics.jsonl`` in the metrics directory.

``--eval-before-step``
   Opt in to evaluating before scheduled SFT updates, including the initial
   update and the last update selected by ``--max-steps``. For an interval of
   50 and 500 steps, validation occurs before updates 1, 50, 100, ..., 500.
   Without this flag, evaluation occurs after scheduled updates.

``--shuffle / --no-shuffle``, ``--seed INTEGER``
   SFT shuffling is disabled by default. When enabled, training and validation
   consume the same seeded NumPy sampler. The seed also controls MLX model and
   LoRA initialization; it does not change CUDA model initialization.

``--algo TEXT``
   Training algorithm registered in ``areno.api``. Default: ``gspo``.

Built-in algorithms: ``sft``, ``dpo``, ``gspo``, ``grpo``, ``ppo``, ``opd``.

``--epochs INTEGER``
   Number of dataset epochs to train. Default: ``10``.

``--max-steps INTEGER``
   Optional global trainer step cap. Training stops after this many step
   indices have completed, even if the current epoch still has more batches.

``--world-size INTEGER``
   Total training device count. Default: ``8``. When ``--train-devices`` is
   provided, AReno infers this value from the expanded device list.
   MLX is single-process and normalizes the CLI default to ``1``; explicitly
   supplied MLX values must be ``1``.

``--tp-size INTEGER``, ``--train-tp-size INTEGER``
   Tensor parallel size for training. The two option names are aliases.
   Default: ``4``.

   Tensor parallelism is CUDA-only. MLX normalizes the CLI default to ``1``;
   explicitly supplied MLX values must be ``1``.

``world-size`` must be divisible by ``tp-size``.

``--sequence-parallel / --no-sequence-parallel``
   Explicitly enable or disable sequence parallelism for CUDA training. When
   neither flag is passed, AReno uses ``sequence_parallel`` from the loaded
   checkpoint's model configuration. The CLI value takes precedence over the
   model configuration. Sequence parallelism is inactive when ``tp-size`` is
   ``1`` even if it is requested.

``--train-devices TEXT``
   Comma-separated logical CUDA device indices or inclusive ranges used by
   training. For example, ``0..8,11..29`` includes both endpoints. AReno
   derives ``world-size`` from the expanded count. When omitted, AReno uses
   ``0`` through ``world-size - 1``.
   CUDA only; MLX rejects device lists.

Rollout
~~~~~~~

Everything that generates and scores completions: batch volume, sequence
limits, sampling, decode runtime, the agentic-rollout hooks, and the reward
signal.

``--rollout-devices TEXT``
   Comma-separated logical CUDA device indices or inclusive ranges for an
   independent rollout engine. They may overlap ``--train-devices`` when the
   GPU has enough memory for both worker processes. This option is valid only
   for online algorithms that generate rollouts.
   CUDA only; MLX uses the same in-process model for rollout and training.

``--rollout-tp-size INTEGER``
   Tensor parallel size of the independent rollout engine. It defaults to the
   training ``tp-size``. The rollout device count must be divisible by this
   value.
   CUDA only.

``--policy-sync-bucket-mb INTEGER``
   Maximum reusable GPU buffer used while streaming policy weights from the
   training engine to the rollout engine. Default: ``64`` MiB.
   CUDA only. MLX does not copy policy weights to a second rollout model.

With the native CUDA attention backend, all model families use the same
uncompiled model operators during rollout and training by default. Decode
still uses CUDA Graphs. SDK callers can override the model compilation policy
with the runtime setting ``compile_model``.

``--rollout-routing-replay``
   Enable routing replay (R3) for sparse MoE rollout training on CUDA.
   By default each forward selects its own experts. With R3 enabled, the policy
   training forward uses the expert IDs recorded during rollout and weights
   them using the current router logits.

For example, the following uses four visible GPUs for training and two
different visible GPUs for rollout:

.. code-block:: bash

   areno train \
     --algo gspo \
     --ckpt Qwen/Qwen3-8B \
     --dataset-path ... \
     --reward-fn-path ... \
     --world-size 4 \
     --tp-size 4 \
     --train-devices 0,1,2,3 \
     --rollout-devices 4,5 \
     --rollout-tp-size 2

``--batch-size INTEGER``
   Prompt or pair batch size. Default: ``32``.

``--n-samples INTEGER``
   Rollout samples per prompt for RL algorithms. Default: ``8``.

``--max-running-prompts INTEGER``
   Override global concurrent rollout prompts. Defaults to
   ``batch-size * n-samples`` for rollout algorithms.

``--max-prompt-tokens INTEGER``
   Maximum tokenized prompt length. Default: ``1024``.

``--max-new-tokens INTEGER``
   Maximum generated or supervised response tokens. Default: ``3071``.

``--max-context-len INTEGER``
   Maximum total context tokens for agentic rollout trajectories. This counts
   the original prompt plus all generated assistant turns concatenated into
   the training row. Defaults to the model context limit.

``--temperature FLOAT``
   Rollout sampling temperature. Default: ``1.0``.

``--top-k INTEGER``
   Rollout top-k; ``-1`` disables top-k filtering. Default: ``-1``.

``--top-p FLOAT``
   Rollout top-p. Default: ``1.0``.

``--greedy``
   Use greedy rollout decoding.

``--eager-decode``
   Disable decode CUDA graph and run rollout decode eagerly. CUDA only.

``--drop-rollout-state``
   CUDA reuses KV caches and decode graphs within a rollout session and
   releases them when the session ends. MLX uses this flag to drop its
   reusable rollout state after each step.

``--attn-backend [flash|native]``
   Training and rollout default to ``native``. Select ``flash`` to use
   FlashAttention on a supported GPU and model. MLX uses its own attention
   implementation.

``--disable-thinking``
   Pass ``enable_thinking=False`` to tokenizer chat templates when supported.
   This is useful for models whose tokenizer template exposes an explicit
   thinking-mode switch, such as some reasoning/chat checkpoints. Tokenizers
   that do not accept ``enable_thinking`` automatically fall back to their
   normal chat-template call.

Training rollouts run inside a rollout session. The session owns actor
lifecycle, rollout cache state, backend-native decode state, and cleanup
between rollout and train phases. Direct prompt rollout and agentic rollout
both use the same session lifecycle. CUDA may additionally own onload/offload
and CUDA graph state; MLX retains one in-process model.

``--agent-fn TEXT``
   Python file defining ``async def run_agent(ctx, batch)``. When provided,
   online RL algorithms use agentic rollout mode instead of direct prompt
   completion. The agent receives a local OpenAI-compatible base URL from
   ``ctx.get_base_url()`` and can call ``/v1/chat/completions`` with tools.
   Use ``batch.iter_samples()`` to iterate the expanded
   ``batch-size * n-samples`` agent tasks. The function returns explicit
   trajectories: one ``AgentTrajectoryTurn``, one ``AgentTrajectory``, or an
   iterable of either. Each turn must carry its ``AgentItem``, message list,
   and OpenAI response.

``--train-tool-results``
   Include tool-result spans in policy loss. Disabled by default because tool
   results are environment observations rather than policy actions. Assistant
   text and assistant tool-call spans are trainable by default.

Agentic trajectories can contain multiple chat-completion turns for the same
prompt/sample pair. The agent owns the OpenAI-style message list and returns
trajectory turns with the model response; Areno converts those turns into token
rows, rollout logprobs, parsed assistant tool calls, reward records, and loss
masks.
Tool-result/context spans are included in the token row for correct scoring
but are masked from policy loss unless ``--train-tool-results`` is set.
When ``--max-context-len`` is set, filtering uses the full concatenated token
row for the whole agentic trajectory, not only the latest chat-completion turn.

``--reward-fn-path TEXT``
   Python file defining ``reward_fn(record)``.

Reward files should expose:

.. code-block:: python

   def reward_fn(record):
       return 0.0

``--reward-ckpt TEXT``
   Optional PPO reward model checkpoint path or remote model repo ID.

Parameter tuning
~~~~~~~~~~~~~~~~

``--tune-params``
   Probe rollout and training memory before starting the real run, then fill
   safe values for ``--max-running-prompts``, ``--batch-size`` and
   ``--mini-bs``. This is intended for rollout-based algorithms such as GSPO,
   GRPO and PPO, including agentic rollouts where the right concurrency is
   hard to estimate by hand.

The tuner uses dummy-loaded model weights and synthetic token rows, so it
measures the selected model architecture, ``--world-size``/``--tp-size``,
sequence lengths, CUDA graph setup, optimizer state, and train microbatch
memory without consuming a real dataset row or writing checkpoints. It keeps
the user-provided ``--tp-size``, ``--n-samples``, ``--adam-8bit``, sequence
limits, model path, algorithm, and backend settings.

Search is deliberately conservative:

* rollout candidates are tried from larger to smaller
  ``--max-running-prompts`` values;
* if ``--max-running-prompts`` is explicitly provided, rollout probing is
  skipped and that concurrency is used directly for training-parameter tuning;
* training uses the rollout-selected concurrency to derive a batch size, then
  tries larger to smaller ``--mini-bs`` values;
* ``--drop-rollout-state`` is enabled for the tuned run so rollout memory does
  not remain resident during the training probe or optimizer step.

``--mem-frac FLOAT``
   Target maximum GPU memory fraction for tuning. Default: ``0.9``. Lower this
   when sharing a node or when the real reward/agent path has additional GPU
   users.

``--tune-max-samples INTEGER``
   Upper bound for sampled rollout/train rows considered during tuning.
   Default: ``256``. The rollout search does not try
   ``--max-running-prompts`` above this value, and the derived train batch size
   is capped by ``tune-max-samples / n-samples``.

Example:

.. code-block:: bash

   areno train \
     --ckpt /path/to/Qwen3.5-4B \
     --dataset-path examples/agentic/coding/dataset.jsonl \
     --dataset-loader-fn examples/agentic/coding/dataset_loader.py \
     --reward-fn-path examples/agentic/coding/reward.py \
     --agent-fn examples/agentic/coding/run_agent.py \
     --algo gspo \
     --world-size 8 \
     --tp-size 4 \
     --n-samples 8 \
     --max-new-tokens 2048 \
     --max-context-len 32768 \
     --tune-params \
     --mem-frac 0.9 \
     --tune-max-samples 256

Train
~~~~~

Everything that consumes rollouts and updates weights: training batching and
memory, the policy optimizer, reference/critic models, and the per-algorithm
loss knobs. Each algorithm-specific flag applies only to the algorithms named
in its description; flags for other algorithms are ignored.

``--mini-bs INTEGER``
   Number of training rows in one backend gradient microbatch. Default:
   ``16``. The meaning is identical on CUDA and MLX; reducing it limits
   activation memory but does not change ``batch-size`` or ``n-samples``.

``--gradient-accumulation-steps INTEGER``
   Optimizer step interval in microbatches. Defaults to accumulating all
   mini-batches in one train call.

``--activation-checkpointing / --no-activation-checkpointing``
   Enable decoder-layer activation recompute during training. Default:
   enabled.

   Supported CUDA training paths use fixed MST recomputation chunks of 256
   tokens by default. Chunk sizes do not adapt to memory pressure.

``--recompute-modules TEXT``, ``--recompute-layers TEXT``
   Select CUDA Ling v3 decoder modules and zero-based layer indices or
   inclusive ranges. Both selectors must match for a module to be recomputed.
   See :doc:`/concepts/selective-recompute` for accepted values.

``--sft-output-recompute / --no-sft-output-recompute``
   Control CUDA SFT output checkpointing independently from decoder recompute.
   Either explicit setting uses chunked scoring; omitting the option preserves
   the existing output path.

``--mlx-compile-train-step / --no-mlx-compile-train-step``
   Enable compilation of the MLX loss/gradient function. Default: enabled.
   Disabling this option requires the MLX backend.

``--lora-dropout FLOAT``
   LoRA branch dropout in ``[0, 1)``. Default: ``0``. Nonzero dropout is
   supported by MLX dense and routed-expert LoRA. CUDA/NPU native LoRA still
   requires zero dropout. MLX scoring disables dropout and restores the
   previous model mode afterwards.

``--optimizer-state-offload [none|cpu|disk]``
   Select CUDA optimizer-state residency during training. ``none`` loads
   state on the device for the optimizer step and moves it to the host
   at the end of the train call. ``cpu`` uses host-backed state. ``disk``
   stages a bounded bucket group through host memory and stores the state in
   persistent writable raw-mmap files, copying each bucket back only when the
   next optimizer step needs it. Default: ``none``. This option is supported
   only by the CUDA backend and applies to both FP32-master AdamW and
   ``--adam-8bit`` or ``--adam-4bit``.

``--optimizer-state-offload-dir DIRECTORY``
   Required when ``--optimizer-state-offload disk`` is selected. Use a fast
   local NVMe filesystem with enough free capacity for the optimizer state.
   AReno creates a process-private subdirectory and removes it on normal
   optimizer onload or teardown. The mmap files are runtime scratch state,
   not restartable checkpoints; use ``--save-path`` for checkpointing.

``--optimizer-state-offload-batch-size INTEGER``
   Number of optimizer buckets assigned to each persistent mmap and flushed
   together. Default: ``1``. A smaller value bounds CPU staging memory more
   tightly; a larger value creates fewer files and flush calls. This setting
   is used only by disk offload.

``--lr FLOAT``
   Policy optimizer learning rate. Default: ``1.0e-6``.

``--head-lr FLOAT``
   Independent JEV decision-head learning rate. Only valid with ``--algo jev``;
   must be finite and positive. Default: ``2e-4``. To continue fine-tuning a
   pretrained head more conservatively, use e.g. ``--head-lr 2e-5`` alongside
   ``--lr`` for the backbone or LoRA adapters.

``--min-lr FLOAT``
   Policy optimizer minimum learning rate. Default: ``1.0e-7``.

``--lr-decay-steps INTEGER``
   Policy LR decay steps. Default: ``1000``.

``--lr-decay-style TEXT``
   Policy LR decay style. Default: ``cosine``.

``--adam-beta1 FLOAT``
   Policy optimizer Adam beta1. Default: ``0.9``.

``--adam-beta2 FLOAT``
   Policy optimizer Adam beta2. Default: ``0.999``.

``--adam-bias-correction / --no-adam-bias-correction``
   Adam moment bias correction. Default: enabled. Disabling is supported by
   MLX FP32 and 8-bit AdamW; CUDA/NPU optimizer behavior is unchanged.

``--adam-8bit``
   Use block-wise 8-bit Adam moment states instead of FP32 Adam states.
   CUDA and MLX use the signed dynamic-tree codebook for the first moment and
   the unsigned dynamic codebook for the second moment from *8-Bit Optimizers
   via Block-wise Quantization*. Token-embedding weights and gradients retain
   their normal model precision, while their optimizer moments remain FP32 to
   avoid quantizing embedding-gradient outliers. Other initialized moment
   state uses two bytes per parameter plus FP32 block scales.
   CUDA training metrics expose ``adam8_quantized_state_bytes``,
   ``adam8_fp32_exempt_bytes``, ``adam8_block_metadata_bytes``, and
   ``adam8_total_bytes`` for initialized DP-local optimizer state.

   This option does not insert a normalization layer or reinitialize a loaded
   embedding. The paper's Stable Embedding forward architecture is not enabled
   for AReno's current RoPE-only language models because they do not expose the
   compatible additive-position-embedding boundary. Supported by both native
   backends; validate convergence when changing optimizer precision. See
   :doc:`../concepts/adamw-8bit` for the state representation and usage examples.

``--adam-4bit``
   Use packed 4-bit first moments, factored row/column second moments for
   tensors of rank two or greater, B128 fallback for vectors, and BF16 streamed
   DP gradient shards. This option is CUDA-only and cannot be combined with
   ``--adam-8bit``. See
   :doc:`../concepts/adamw-4bit` for complete usage examples.

``--unfreeze-mm-tower``
   Train recognized vision/audio encoder tower parameters. Towers are frozen
   by default.

``--unfreeze-mm-projector``, ``--unfreeze-mm-merger``
   Train recognized multimodal projector, merger, resampler, or embedder
   parameters. The two option names are aliases.

``--mm-tower-lr FLOAT``, ``--mm-projector-lr FLOAT``
   Optional learning rates for unfrozen tower and projector/merger parameter
   groups. Each defaults to the policy ``--lr``. The corresponding
   ``--mm-*-min-lr``, ``--mm-*-lr-steps``, and ``--mm-*-lr-style`` options
   control each group's schedule independently.

``--weight-decay FLOAT``
   Policy optimizer weight decay. Default: ``1.0e-2``.

``--grad-clip-norm FLOAT``
   Policy gradient clipping norm. Default: ``1.0``. Must be positive.

``--grad-clip / --no-grad-clip``
   Apply gradient clipping. Default: enabled. Disabling clipping currently
   requires MLX; use ``--no-grad-clip`` instead of changing the norm to zero.

``--ref-ckpt TEXT``
   Optional PPO/DPO reference model checkpoint path or remote model repo ID.

``--critic-ckpt TEXT``
   Optional PPO critic model checkpoint path or remote model repo ID.

``--critic-lr FLOAT``
   PPO critic optimizer learning rate. Default: ``1.0e-5``.

``--critic-warmup-steps INTEGER``
   PPO critic-only warmup steps before actor updates. Default: ``20``.

``--gspo-clip-eps FLOAT``
   GSPO sequence-ratio clipping epsilon. Default: ``3.0e-4``.

``--grpo-clip-eps FLOAT``
   GRPO token-ratio clipping epsilon. Default: ``0.2``.

``--dpo-beta FLOAT``
   DPO preference margin temperature. Default: ``0.1``.

``--use-kl-loss / --no-use-kl-loss``
   Enable PPO actor KL loss. Default: enabled.

``--kl-loss-coef FLOAT``
   PPO actor KL loss coefficient. Default: ``0.001``.

``--kl-loss-type TEXT``
   PPO actor KL loss type. Default: ``low_var_kl``.

``--clip-eps FLOAT``
   PPO policy clipping epsilon. Default: ``0.2``.

``--clip-ratio-c FLOAT``
   PPO lower policy clipping bound multiplier. Default: ``3.0``.

``--value-clip-eps FLOAT``
   PPO value clipping epsilon. Default: ``0.5``.

``--value-loss-coef FLOAT``
   PPO value loss coefficient. Default: ``0.5``.

``--gamma FLOAT``
   PPO GAE discount. Default: ``1.0``.

``--lam FLOAT``
   PPO GAE lambda. Default: ``0.95``.

``--teacher-ckpt TEXT``
   OPD frozen teacher checkpoint. Must share the student tokenizer.

``--opd-coef FLOAT``
   OPD distillation loss scale. Default: ``1.0``.

``--opd-loss-type [pg|k3]``
   OPD objective: clipped dense advantage or low-variance KL. Default: ``pg``.

``--opd-clip FLOAT``
   OPD dense-advantage clipping range for ``pg``. Default: ``5.0``.

``--opd-teacher-micro-bs INTEGER``
   OPD teacher scoring microbatch size. Defaults to ``--score-micro-bs``.

Checkpoint
~~~~~~~~~~

``--save-path TEXT``
   Optional checkpoint output directory.

``--save-interval INTEGER``
   Save checkpoint every N train steps. Default: ``100``.

``--save-training-state``
   In addition to the usual model or adapter export, save a complete SFT
   training snapshot at each save interval. The snapshot is a separate
   directory named ``step_000100.training-state``. Requires ``--save-path``.

``--resume-from DIRECTORY``
   Restore a complete SFT snapshot. Model weights alone cannot restore the
   optimizer or data cursor. Keep the training configuration, model files,
   loader source, tokenizer, AReno runtime source and extension, relevant
   dependency versions, and dataset content and order unchanged. The output
   directory may differ. ``--epochs`` and ``--max-steps`` remain the total
   limits for the original task. Add ``--save-training-state`` when subsequent
   snapshots should also be saved.

   Training snapshots currently support one CUDA worker, standard FP32-master
   AdamW, the built-in SFT loss, and JSON-serializable text rows in a list or
   Hugging Face Dataset.
   Multimodal data, QLoRA, quantized optimizers, NPU, MLX and multi-worker
   training are not supported. Snapshot checks read the model files and data
   to fingerprint them, which can take time. Output must be outside the base
   model directory. A failed training call must restart from a complete earlier
   snapshot; it is not rolled back in the current process. LoRA snapshots
   currently include the full model state and can require substantial storage.
   Snapshots are complete only when their final directory contains a valid
   ``manifest.json``; a crash during publication may leave an incomplete
   directory that cannot be resumed. If that directory blocks a later save at
   the same step, resume into a new ``--save-path`` or remove the incomplete
   directory after inspecting it. Publication uses same-filesystem rename and
   file/directory synchronization; durability depends on filesystem and storage
   behavior.

``--export-gguf DIRECTORY``
   Export the final live policy directly to a new GGUF/Ollama package after
   successful training, including a normal stop at ``--max-steps``. Currently
   supports registered text architectures on CUDA: Llama, OLMo2, Qwen3
   (dense/MoE), Qwen3.5 (dense/MoE), Gemma4 (dense/MoE), and Bailing V3
   (Ling 3). Export is disabled by default. Packed QLoRA, multimodal models,
   and unsupported architecture variants fail explicitly. Produces
   ``model.gguf``, ``Modelfile``, and ``export.json`` without an intermediate
   checkpoint or an external converter. Independent of ``--save-path``.

``--gguf-file-type [f16|q8_0]``
   Weight encoding for ``--export-gguf``. Default: ``f16``. Vectors remain F32.

For example, append the following options to an existing training command to
perform one trainer step and export the updated policy:

.. code-block:: bash

   --max-steps 1 --export-gguf ./exports/qwen3 --gguf-file-type f16

Then import and run the package with Ollama:

.. code-block:: bash

   ollama create areno-qwen3 -f ./exports/qwen3/Modelfile
   ollama run areno-qwen3

Observability
~~~~~~~~~~~~~~

``--metrics-log-dir TEXT``
   TensorBoard metrics log directory. See :doc:`observability` for the
   ``rollout/*``, ``train/*``, and ``time/*`` metric namespaces and debugging
   log examples.

Examples
--------

Tiny training smoke test
~~~~~~~~~~~~~~~~~~~~~~~~

Use this command when you only want to check that a machine can run one small
official training task end to end:

.. code-block:: bash

   areno train \
     --ckpt Qwen/Qwen3-0.6B \
     --dataset-path gsm8k:main \
     --dataset-loader-fn examples/math/dataset_loader.py \
     --reward-fn-path examples/math/math_verify_reward.py \
     --algo gspo \
     --tp-size 1 \
     --world-size 1 \
     --batch-size 1

This verifies the training wiring; it is not intended to measure final model
quality.

GSPO math training
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   areno train \
     --ckpt Qwen/Qwen3-0.6B \
     --dataset-path gsm8k:main \
     --dataset-loader-fn examples/math/dataset_loader.py \
     --reward-fn-path examples/math/math_verify_reward.py \
     --algo gspo \
     --tp-size 1 \
     --world-size 1 \
     --batch-size 2 \
     --n-samples 2 \
     --mini-bs 1

SFT instruction tuning
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   areno train \
     --ckpt Qwen/Qwen3-0.6B \
     --dataset-path yahma/alpaca-cleaned \
     --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
     --algo sft \
     --tp-size 1 \
     --world-size 1 \
     --batch-size 2 \
     --mini-bs 1

SFT loaders must normalize raw rows to ``prompt`` and ``response`` dictionaries.
The trainer performs tokenization and trains on the response suffix.

DPO preference training
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   areno train \
     --ckpt /path/to/policy \
     --ref-ckpt /path/to/reference \
     --dataset-path /path/to/dpo.jsonl \
     --dataset-loader-fn /path/to/dpo_dataset_loader.py \
     --algo dpo \
     --tp-size 1 \
     --world-size 1

The DPO loader should normalize each row to ``prompt``, ``chosen``, and
``rejected``.

PPO with reward and critic roles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   areno train \
     --ckpt /path/to/policy \
     --ref-ckpt /path/to/reference \
     --reward-ckpt /path/to/reward-model \
     --critic-ckpt /path/to/critic \
     --dataset-path /path/to/data \
     --dataset-loader-fn examples/math/dataset_loader.py \
     --algo ppo \
     --tp-size 4 \
     --world-size 8

Agentic Tic-Tac-Toe
~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python examples/agentic/tictactoe/dataset_generator.py \
     --output /tmp/areno-tictactoe.jsonl \
     --count 256 \
     --seed 2026

   areno train \
     --ckpt Qwen/Qwen3-0.6B \
     --dataset-path /tmp/areno-tictactoe.jsonl \
     --dataset-loader-fn examples/agentic/tictactoe/dataset_loader.py \
     --reward-fn-path examples/agentic/tictactoe/reward.py \
     --agent-fn examples/agentic/tictactoe/run_agent.py \
     --algo gspo \
     --tp-size 1 \
     --world-size 1 \
     --batch-size 32 \
     --n-samples 8 \
     --max-new-tokens 32

The agent function can use the OpenAI Python client against
``ctx.get_base_url()`` and returns explicit ``AgentTrajectory`` or
``AgentTrajectoryTurn`` objects. Areno converts them to tokens, rollout
logprobs, parsed ``tool_calls``, rewards, and loss masks, then feeds the
resulting batch to the same policy trainer used by non-agentic rollouts.

Agentic DuelGrid
~~~~~~~~~~~~~~~~

DuelGrid is a turn-based grid tactics example for agentic RLVR. The user
controls ``U`` and the LLM controls ``A`` with JSON action sequences such as
``MOVE``, ``ATTACK``, ``RANGED_ATTACK``, ``PICKUP``, and ``SHIELD``.

.. code-block:: bash

   python examples/agentic/duelgrid/dataset_generator.py \
     --count 256 \
     --output /tmp/areno-duelgrid.jsonl

   areno train \
     --ckpt Qwen/Qwen3-0.6B \
     --dataset-path /tmp/areno-duelgrid.jsonl \
     --dataset-loader-fn examples/agentic/duelgrid/dataset_loader.py \
     --reward-fn-path examples/agentic/duelgrid/reward.py \
     --agent-fn examples/agentic/duelgrid/run_agent.py \
     --algo gspo \
     --tp-size 1 \
     --world-size 1

The browser UI can replay the same rule engine:

.. code-block:: bash

   python examples/agentic/duelgrid/web_ui.py \
     --base-url http://127.0.0.1:8000/v1 \
     --api-key EMPTY \
     --model policy

Before GSPO/RLVR post-training, Gemma-E2B-it performs poorly in DuelGrid and
often oscillates between nearby tiles. After training, it learns to collect
health and energy pickups, chase the user, attack when it has position, and
avoid trap tiles while spending its turn energy. The reward curve improves
quickly early in training and then stabilizes after the policy has learned the
game loop.

.. list-table::
   :header-rows: 1
   :widths: 1 1 1

   * - Train before
     - Reward
     - Train after
   * - .. image:: ../../examples/agentic/duelgrid/images/train_before.gif
          :alt: Gemma-E2B-it before DuelGrid training
          :width: 260px
     - .. image:: ../../examples/agentic/duelgrid/images/train_reward.jpg
          :alt: DuelGrid training reward curve
          :width: 260px
     - .. image:: ../../examples/agentic/duelgrid/images/train_after.gif
          :alt: Gemma-E2B-it after DuelGrid training
          :width: 260px

OPD
~~~

On-Policy Distillation samples with the student and scores those exact tokens
with a frozen teacher. No reward function is required for training:

.. code-block:: bash

   areno train \
     --algo opd \
     --ckpt Qwen/Qwen3-0.6B-Base \
     --teacher-ckpt Qwen/Qwen3-0.6B \
     --dataset-path gsm8k:main \
     --dataset-loader-fn examples/math/dataset_loader.py \
     --tp-size 1 \
     --world-size 1 \
     --batch-size 1 --n-samples 2 --mini-bs 1 \
     --max-prompt-tokens 256 --max-new-tokens 256 \
     --max-steps 20

Help
----

.. code-block:: bash

   areno train --help

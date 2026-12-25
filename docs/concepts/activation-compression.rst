Adaptive saved-activation compression
=====================================

CUDA training can opt in to storing the floating activations autograd saves
for backward in a low-bit, GACT-style encoding instead of BF16/FP16/FP32. The
default ``none`` leaves the existing save path untouched; ``adaptive`` picks a
per-tensor ``(bit width, outlier divisor)`` option from gradient-sensitivity
calibration under an error budget and falls back to uncompressed tensors when
the budget cannot be met.
The forward math and the parameters being optimized are unchanged.

This first version targets **one GPU, a dense text-only model and
full-parameter training**. Weights, KV cache, integer metadata and adapter
updates are never compressed.

CLI
---

``areno train`` exposes three options:

``--activation-compression [none|adaptive]`` (default ``none``)
   Enable compression of floating activations saved for backward. ``adaptive``
   calibrates bit widths and outlier divisors on the first training step.

``--activation-compression-error-budget FLOAT`` (default ``0.01``)
   Maximum relative L2 gradient error for ``adaptive``.

``--activation-compression-outlier-divisors INTS`` (default ``64``)
   Comma-separated candidate outlier divisors. ``64`` keeps 1/64 of the hidden
   channels exact, ``32`` keeps 1/32, ``0`` disables exact outlier channels, and
   ``1`` is rejected (it would keep every channel exact while still paying for
   codes, scales and indices). For example ``0,64,32`` enables a
   two-dimensional search over bit width and outlier divisor.

Example, Qwen3-0.6B SFT on a single GPU::

    areno train \
      --algo sft \
      --ckpt Qwen/Qwen3-0.6B \
      --dataset-path yahma/alpaca-cleaned \
      --dataset-loader-fn examples/sft/alpaca/dataset_loader.py \
      --tp-size 1 --world-size 1 \
      --batch-size 2 --mini-bs 1 \
      --activation-compression adaptive \
      --activation-compression-error-budget 0.01

SDK and runtime configuration
-----------------------------

``TrainerConfig`` accepts ``activation_compression="adaptive"``,
``activation_compression_error_budget`` and
``activation_compression_outlier_divisors``; all are also passed into the engine
runtime by ``cuda_config()``. ``RuntimeConfig`` carries the same fields plus
``activation_compression_candidate_bits`` (default ``(8, 4, 2)``) and
``activation_compression_check_interval`` (default ``50`` training steps;
``0`` disables periodic re-checks). The default outlier divisor candidate is
``(64,)``, which keeps the original fixed 1/64 behavior.

Configuration validation rejects:

- modes other than ``none`` / ``adaptive``, budgets outside ``(0, 1]``,
  empty or unsupported candidate bits, an empty outlier-divisor candidate or
  values other than ``0`` / integers ``>= 2`` (including ``1`` and booleans),
  or negative check intervals;
- ``adaptive`` without ``backend=cuda`` / on non-CUDA devices;
- more than one GPU (``tp_size != 1`` or ``dp_size != 1``);
- LoRA/adapter training and MoE models (``model.num_experts`` set);
- the JEV decision-head training path (raises at the first train step).

Encoding
--------

When a capture is active, :class:`~areno.engine.runtime.activation_compression.ActivationCompressor`
installs ``torch.autograd.graph.saved_tensors_hooks`` around the actor forward.
Each saved tensor goes through one of two paths:

* **Eligible tensors** are contiguous floating tensors (FP32/FP16/BF16) with at
  least 2 dimensions and ``min_numel`` (default 4096) elements, excluding
  parameters and buffers (matched by storage), leaf tensors that require grad,
  and anything inside a :func:`saved_uncompressed` region. The training
  attention backend wraps its forward in ``saved_uncompressed()`` so q/k/v/out
  copies kept for the custom attention backward are not compressed.
* Everything else is kept as is.

An eligible tensor is flattened and cut into groups of 64 elements (zero
padded). Each group stores an FP32 minimum and step, and every element is
stored as an 8-, 4- or 2-bit unsigned code. Codes are produced with unbiased
stochastic rounding from a counter-based integer hash seeded by the compressor
seed and the slot index, so packing is deterministic and reproducible without
saving an RNG state. With an ``outlier_divisor >= 2`` (default 64), the
``1 / outlier_divisor`` channels with the largest absolute value
(``channels // outlier_divisor`` columns when the last dimension is a multiple
of 64) are treated as outliers and stored exactly in the original dtype; they
are excluded from the group ranges. ``outlier_divisor=0`` disables outlier
extraction and quantizes every channel; ``outlier_divisor=1`` is rejected
because storing all channels exactly while also emitting codes/scales/indices
is strictly larger than the uncompressed tensor. Reconstruction returns the
original shape and dtype.

Byte accounting counts the packed code bytes, FP32 scale/step bytes, outlier
values plus their int32 indices, and the FP32 working buffer (``workspace``)
materialized while unpacking one tensor:

.. list-table:: CPU round-trip fidelity and stored bytes (32x1024 tensor, 1/64 channels kept exact)
   :header-rows: 1

   * - dtype
     - bits
     - rel L2
     - raw B
     - stored B
     - stored/raw
     - codes B
     - scales B
     - outliers B
     - workspace B
   * - bf16
     - 8
     - 0.0011
     - 65536
     - 37952
     - 0.579
     - 32768
     - 4096
     - 1088
     - 131072
   * - bf16
     - 4
     - 0.0183
     - 65536
     - 21568
     - 0.329
     - 16384
     - 4096
     - 1088
     - 131072
   * - bf16
     - 2
     - 0.0909
     - 65536
     - 13376
     - 0.204
     - 8192
     - 4096
     - 1088
     - 131072
   * - fp16
     - 8
     - 0.0011
     - 65536
     - 37952
     - 0.579
     - 32768
     - 4096
     - 1088
     - 131072
   * - fp16
     - 4
     - 0.0183
     - 65536
     - 21568
     - 0.329
     - 16384
     - 4096
     - 1088
     - 131072
   * - fp32
     - 8
     - 0.0011
     - 131072
     - 38976
     - 0.297
     - 32768
     - 4096
     - 2112
     - 131072
   * - fp32
     - 4
     - 0.0183
     - 131072
     - 22592
     - 0.172
     - 16384
     - 4096
     - 2112
     - 131072

Stored bytes stay below the original BF16/FP16/FP32 size once metadata is
included. ``workspace`` is reported separately: it is transient per unpack and
is not part of the stored bytes.

Calibration and plan
--------------------

On the first training step the trainer runs
:func:`~areno.engine.runtime.activation_compression.calibrate_plan` on the
first microbatch, with the RNG state saved and restored around every trial:

1. Run the trial forward/backward once with all tensors uncompressed to get the
   reference parameter gradients.
2. Compress each slot alone with every candidate ``(bit width, outlier
   divisor)`` option (by default 8/4/2 bits at 1/64), run a trial and record
   the relative L2 error of all parameter gradients against the reference. This
   gives a measured sensitivity curve per slot instead of a heuristic.
3. Greedily downgrade ``(bit width, outlier divisor)`` option per slot with a
   monotonic byte-saving rule: every accepted move must strictly reduce stored
   bytes (``saved > 0``) and maximizes saved bytes per squared error while the
   summed squared error stays inside the budget. It is not a general 2-D
   multiple-choice knapsack and does not perform non-monotonic multi-step
   exchanges such as first moving ``(8, 64) -> (8, 32)`` (spending bytes on
   outlier channels) to later downgrade another slot from 16 to 8 bits.
4. Run the assembled plan on the calibration batch and, when the payload has a
   second microbatch, on that held-out batch. If either error exceeds the
   budget, the internal target is tightened and selection repeats, up to six
   rounds. The all-uncompressed plan is always valid and is the final fallback.
5. Re-check the plan every ``activation_compression_check_interval`` steps: if
   both calibration and held-out errors stay inside budget the plan is kept
   (its step is refreshed); otherwise the plan is recalibrated from scratch.

The resulting :class:`CompressionPlan` records the bit width, outlier divisor
and ``(shape, dtype)`` signature of every slot, the budget, both measured errors
and the calibration step. Legacy version-1 plan files without per-slot
``outlier_divisor`` fields load with ``64``; the default constructor uses the
same 1/64 divisor. Save it with ``ActivationCompressor.save_plan`` /
``load_plan``; ``ArenoWorker.save_checkpoint`` writes
``activation_compression_plan.json`` next to the saved weights whenever a plan
exists, and a resumed worker loads it from the checkpoint directory. A saved
plan is refused when the current run asks for a strictly tighter budget. Slot
compatibility is checked at runtime: dtype, rank and the trailing (hidden)
dimension must match the calibrated signature, while leading batch, sequence
or token dimensions may vary across microbatches (as in variable-length SFT).
A true architecture mismatch falls back to uncompressed storage for that slot
and increments the mismatch counter reported in training metrics.

Training logs include a line such as ``actc calibrated step=0 slots=...`` with
the selected bits, outlier divisors and calibration/held-out errors. Per-step metrics are merged
into the native training metrics as ``train/actc_slots``,
``train/actc_slots_compressed``, ``train/actc_raw_bytes``,
``train/actc_stored_bytes``, ``train/actc_codes_bytes``,
``train/actc_scale_bytes``, ``train/actc_outlier_bytes``,
``train/actc_workspace_bytes``, ``train/actc_offloaded_bytes`` and
``train/actc_ratio``.

Recompute, backward and release
-------------------------------

The hooks compose with the existing recompute paths:

- With ``torch.utils.checkpoint(..., use_reentrant=False)``, inner checkpoint
  hooks hide tensors saved inside a recomputed block, so the capture only sees
  the checkpoint boundary inputs and other outer saves. Backward unpacks the
  boundary inputs, recomputes the block, and produces gradients that match the
  uncompressed run up to the configured budget.
- When decoder activation offload is enabled
  (``decoder_activation_offload``), ``torch.autograd.graph.save_on_cpu()``
  would install its own saved-tensor hooks and shadow the capture. While a
  capture is active it returns ``offload_region()`` instead: the capture
  compresses first and itself moves packed payloads, kept non-weight saves and
  uncompressed tensors in offload regions to pinned host memory, restoring
  them on the original device during unpack. Weights and buffers are never
  offloaded.
- Repeated saves of the same live tensor (same Python object) share one slot
  and one payload. Deduplication uses a weak reference to the tensor rather
  than its storage address, so a freed tensor's address being reused by a later
  save cannot alias another slot. Only the autograd graph keeps the packed
  payload alive; after backward the payload and its packed codes are released
  (verified with weak references in the CPU suite).

Verification status
-------------------

CPU tests (no GPU, no compiled extension) live in
``tests/test_activation_compression_cpu.py`` (53 tests) and
``tests/test_trainer_api_cpu.py`` (13 configuration/API tests), and cover
quantization and an independent bit-level reference decoder, byte accounting,
stochastic-rounding unbiasedness, hook capture/exclusion rules, recompute
boundaries, deduplication, payload release, offload-region switching,
calibration/fallback/hold-out behaviour, two-dimensional option selection,
legacy plan loading, configuration/CLI validation and trainer wiring. Run::

    pytest tests/test_activation_compression_cpu.py tests/test_trainer_api_cpu.py

CUDA regression tests (33 tests) in ``tests/test_activation_compression_cuda.py``
check quantize/dequantize against a CPU reference decoder across BF16/FP16/FP32,
8/4/2 bits and outlier divisors 0/32/64, byte/outlier counting, determinism,
plan fallback and zero-gradient calibration::

    pytest tests/test_activation_compression_cuda.py

``examples/activation_compression/verify_cpu.py`` prints the tables above and a
small-MLP calibration check: on three seeds with a 1% budget, four of five slots
were placed at 8 bits, calibration error was 0.699-0.706% and held-out error
0.697-0.710% (stored/raw 0.385).

**GPU verification has passed smoke-scale and 3-seed acceptance runs.** On
2026-12-25, a WSL2 environment (RTX 5060 Ti 8 GB, CUDA 13.2, torch
2.16.0+cu132, extension built for sm_120) ran 14-step SFT on
``openai-community/gpt2`` (124M, BF16, batch 2, local 64-row JSONL, 2 warmup +
12 measured steps). Both baseline and adaptive (1% budget, 13/13 slots
compressed, stored/raw 0.561, calibration error 0.4269%, held-out error
0.3590%) exited 0 with 0.676 s vs 0.681 s mean step time and identical peak
allocated/reserved (2.274/2.402 GiB, dominated by model and optimizer state at
this short sequence length). Qwen3-0.6B (``--adam-4bit`` on the 8 GiB card)
also passed baseline/adaptive 14-step smoke with identical peak
allocated/reserved (5.77/5.88 GiB), stored/raw 0.942, and calibration /
held-out errors 0.7839% / 0.7737%; a 3-seed 48-train/16-held-out SFT validation
check gave mean final validation loss delta +0.0092% vs baseline (per-seed
within +/-0.26%), stored/raw 0.913-0.927, and gradient errors 0.75-0.84%. A
3-seed Qwen3-0.6B GSPO check (16-row local prompts, bounded synthetic smoke
reward, 2 warmup + 12 measured steps, ``--adam-4bit``) exited 0 for baseline
and adaptive with the same peak allocated/reserved (6,194,323,968 /
6,291,456,000 B); adaptive compressed 5/29 slots at 8-bit (stored/raw 0.9274,
calibration/held-out errors 0.69-0.84%), mean measured reward over steps 2-13
was 0.092743 baseline vs 0.095000 adaptive (last-4-step delta +0.011667), and
the native ``train/logp_abs_diff_mean`` scalar was 0.0 on every step of every
run. Public Trainer save/resume passed for both GSPO and SFT: a saved
``activation_compression_plan.json`` was reused on resume with no new
calibration line and the same stored/raw ratio. A degenerate zero-gradient
calibration batch (a tied GSPO group) was found during acceptance; calibration
now skips it, returns an all-uncompressed plan and retries on the next step at
most once rather than trusting ``0/0 === 0`` sensitivity. These are smoke-scale
local datasets: longer Alpaca-scale training and Qwen3-1.7B peaks have not been
measured. No GPU peak-memory reduction is claimed at these short sequence
lengths. ``examples/activation_compression/README.md``,
``examples/activation_compression/REPORT.md`` and
``examples/activation_compression/results/baseline_acceptance_2026-12-25/``
contain the exact commands, tables and summary JSON. TensorBoard event files,
live agent event streams, dashboard state and duplicate JSON run configs are
not committed (ignored by ``results/.gitignore``); plain-text logs, plans and
validation metrics are retained.

Outlier-divisor ablation (2026-12-25) extended the candidate space to
``(bits, outlier divisor)`` and ran 3-seed Qwen3-0.6B SFT ablation (48 train /
16 held-out local rows, 14 steps, ``--adam-4bit``) comparing fixed 1/64 with
adaptive ``{0, 1/64, 1/32}``. Both modes stayed within the 1% gradient-error
budget; mean final validation loss was 7.426685 (fixed) vs 7.449825 (adaptive,
+0.31%), mean stored/raw improved from 0.9178 to 0.9132 (s0 compressed 6 slots
instead of 5, reaching 0.9275 -> 0.9141), and mean wall time was 172 s vs 402 s
dominated by the one-time step-0 calibration (9 vs 3 options per slot). Raw
logs, plans, commands and tables are under
``examples/activation_compression/results/ablation_outlier_2026-12-25/``;
TensorBoard events, agent event streams and dashboard state are omitted and
ignored by ``results/.gitignore``.
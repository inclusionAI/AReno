:orphan:

Environment variables
=====================

AReno uses a small number of environment variables for build and runtime
control.

``ARENO_BUILD_EXT``
   Set ``ARENO_BUILD_EXT=0`` to skip CUDA/NPU extension compilation for
   metadata-only installs, docs builds, or CPU-only packaging checks.
   Dependency selection still detects the installed torch_npu package. Use
   ``--no-build-isolation`` so source installs see the existing PyTorch environment.

``TORCH_CUDA_ARCH_LIST``
   Set this when narrowing CUDA extension builds to a target GPU architecture,
   for example ``TORCH_CUDA_ARCH_LIST="9.0"`` for H100/H200-only builds.

``MAX_JOBS``
   Set this to control parallel compilation jobs during editable installs.

For Ascend, the installed ``torch_npu`` selects NPU dependencies and the native
NPU extension build. Keep the existing PyTorch/torch_npu/CANN versions and use
``--no-build-isolation``. CANN's ``set_env.sh`` supplies the compiler paths.

``ARENO_NPU_SOC``
   Optional exact Ascend SoC override for cross-compilation. With visible NPU
   hardware, CANN detects the SoC automatically; no override is required.

``ARENO_SHARE_PROMPT_KV``
   Set ``ARENO_SHARE_PROMPT_KV=1`` to share prompt KV between contiguous duplicate
   prompts in a synchronous rollout. The supported families are Qwen3 dense,
   Llama, OLMo 2, Qwen3.5 dense, Gemma4, MiniCPM-V 4.6 and Phi-4 Multimodal
   in BF16 on one CUDA GPU with TP=1, DP=1 and the base policy. Qwen3.5 and
   Gemma4 also support image and video inputs. MiniCPM-V and Phi-4 support
   image inputs. Media contents,
   grids, positions and ordering must match for prompts to share a prefill.
   Each rollout owns its cache namespace. Complete prompt pages use
   reference counts, partial tail pages use copy-on-write, and response pages
   belong to individual samples. Qwen3.5 and MiniCPM-V copy convolution and
   recurrent state into private slots before samples decode independently.
   Phi-4 also copies the per-request vision-LoRA mode. At its LongRoPE boundary,
   sibling cache rebuilds run sequentially to avoid concurrent writes to shared
   pages.
   OLMo 2, Qwen3.5 dense, Gemma4, MiniCPM-V and Phi-4 use the row-count-invariant linear
   kernel for both independent and shared single-GPU BF16 prefill to preserve
   numerical agreement through residual blocks and recurrent state updates.
   Duplicate prompts use compact BF16 prefill with a row-count-invariant CUDA
   linear kernel. Attention and vocabulary projection run once per shared
   prompt, and vocabulary projection runs only for each unique prompt's final
   token. Sharing requires the whole request to fit the active-sequence
   capacity and prefill-token budget. Unsupported requests use independent
   caches. The default is ``0``.

``ARENO_PROFILE_ROLLOUT``
   Set ``ARENO_PROFILE_ROLLOUT=1`` to collect CUDA allocated/reserved peaks,
   prefill/decode times and token counts in synchronous ``RolloutOutput.metrics``.
   Profiled requests complete as one bounded rollout. Stage timing is disabled
   by default.

For environment inspection, use :doc:`/cli/diagnostics`.

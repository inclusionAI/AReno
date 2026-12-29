Supported models
================

areno currently supports the following checkpoint families:

The table describes CUDA model adapters. Apple Silicon support is determined
by the installed ``mlx-lm`` or ``mlx-vlm`` version and the checkpoint's model
type; consult :doc:`../getting-started/mlx` before assuming that the same
family is available on both backends.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Family
     - Notes
   * - Llama-style dense decoder models
     - Dense causal decoder checkpoints with Llama-compatible layouts.
   * - Qwen3 dense
     - Qwen3 text checkpoints.
   * - Qwen3-MoE
     - Routed expert checkpoints with Areno MoE kernels.
   * - GPT-OSS
     - GPT-OSS-20B checkpoints.
   * - GPT-2
     - Text completion and training with GPT-2 safetensors checkpoints.
       GPT-2 uses learned positions and a 1,024-token context for the
       original OpenAI checkpoints. The original vocabulary uses TP=1.
   * - Qwen3.5
     - Dense text and Qwen3.5-VL image checkpoints.
   * - Qwen3.5-MoE
     - Qwen3.5 routed expert text and VL checkpoints, including
       ``qwen3_5_moe`` layouts, with Areno MoE kernels.
   * - Qwen4-MoE
     - Text training and rollout for ``Qwen/Qwen4-35B-A3B`` on CUDA with
       TP=1, native attention, LoRA or NF4 QLoRA, and mini-sequence training.
   * - Bailing MoE Linear v2
     - Local model adapter for Bailing MoE Linear v2 checkpoints.
   * - Ling / Bailing MoE V3
     - ``bailing_hybrid`` checkpoints with softmax/KDA attention, sparse MoE,
       and activation checkpointing.
   * - Gemma4
     - Gemma4 text and conditional-generation checkpoints. Native Gemma4 and
       Gemma4 Unified processors support image, audio, and video inputs for
       serving and training.
   * - MiniCPM-family adapters
     - MiniCPM-family text and vision adapters used by the local training
       stack, including dense MiniCPM-V 4.7 with image and video inputs and
       canvas M-RoPE. Multimodal training freezes the vision tower and merger by
       default.
   * - Phi-4 Multimodal
     - Native text, image, audio, and combined image/audio support for
       ``phi4mm`` checkpoints, including the SigLIP vision tower, Conformer
       audio encoder, modality projectors, and vision/speech LoRA weights. See
       :doc:`phi4mm` for serving, training, and checkpoint details.

.. important::

   Model support means the checkpoint can be loaded through an Areno model
   adapter. Some model families may support inference before every training or
   save path is fully optimized.

   On MLX, AReno delegates model construction and weight sanitization to
   ``mlx-lm``/``mlx-vlm`` and saves a native MLX checkpoint. Backend support
   must be validated independently, especially for quantized and multimodal
   checkpoints.

For the common media message format and runtime behavior, see
:doc:`../concepts/multimodal-inputs`.

MiniCPM-V 4.7 1B validation
---------------------------

The original BF16 checkpoint was tested in Docker on one NVIDIA GB10 with
native CUDA attention and CUDA graph decoding. Text, image, and video
inference passed smoke tests before and after checkpoint reload.
Canvas M-RoPE positions matched Transformers for image, video, and mixed
image/video inputs.

Three GSPO optimizer steps, one per input type, each reported
``logp_abs_diff_mean = 0.0`` between rollout and training. With the vision
tower and merger frozen, all 459 visual weight tensors remained byte-for-byte
identical in the saved checkpoint. Text-side gradients were nonzero, and
24 text MLP weight tensors changed.

Qwen4-35B-A3B text adapters
----------------------------

Use the original ModelScope checkpoint with ``--model-hub modelscope``,
``--attn-backend native``, ``--tp-size 1`` and ``--no-sequence-parallel``.
The checkpoint tokenizer uses ``tiktoken``. Some Transformers versions also
check for ``xgrammar`` when importing the tokenizer. Keep the model directory
available during training and inference. The frozen n-gram table is read
from memory-mapped shards on demand.

Set ``--lora-rank 8`` for LoRA and add ``--qlora`` for NF4. To adapt both
attention types and the routed and shared experts, use these targets::

   --lora-target-modules q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj,gate_proj,up_proj,down_proj

MST reuses the router's decisions when recomputing expert chunks.
``ARENO_MST_CHUNK_SIZE`` defaults to 256 tokens on this topology.
The real-checkpoint regression uses 64-token chunks and checks rollout
logprobs against training before and after an optimizer step. Set
``ARENO_E2E_QWEN4_MODEL`` to the downloaded checkpoint directory and run
``python -m pytest -qs tests/test_qwen4_e2e.py``.

On a 128 GB GB10, the two-step regression used rank 8, a 150-token
prompt and 16 generated tokens per step. Both BF16 LoRA and NF4 QLoRA
reported ``logp_abs_diff_mean = 0.0`` on both steps. This checks the
agreement of rollout and packed training for each policy separately.

The run set ``ARENO_OFFLOAD_ACTIVATIONS=0`` and
``ARENO_QLORA_HOST_STAGING=0`` to avoid redundant copies on unified memory.
The second setting requires enough memory to load the original BF16
projections before NF4 conversion. Keep host staging enabled on smaller
GPUs. The sparse attention path selects full groups and the causal tail
after the dense prefix. It still computes the dense attention output first,
so long contexts can incur substantial additional work.

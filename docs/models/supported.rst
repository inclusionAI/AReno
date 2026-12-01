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

Auditing selected log probabilities
===================================

A close loss can hide a wrong gradient. For example, take a one-dimensional
hidden state of 1, a linear head with 127 zero rows followed by 20 and 32,
and select the last row. The true target derivative is about 6e-6. In FP32,
adding the log denominator to 32 before subtracting it from the target
can change that residual appreciably. In BF16, rounding the target
probability before subtracting it from one can erase the gradient.

For a single unsharded matrix, the dense fallback uses the native FP32
row reduction in a reusable buffer of at most 16 MiB. At a row maximum,
the negative log probability gives the shifted log denominator directly.
Summing separate vocabulary tiles can round that denominator differently,
which matters when the target probability is close to one. The buffer
must fit at least one row. Wider rows, explicit vocabulary chunks and
sharded inputs still use tiled sums. Backward recomputes probabilities
in tiles. This path already has logits and is a correctness control for
a tiled projection.

Run the comparison
------------------

From an AReno checkout with a BF16-capable CUDA GPU, compare the native
scorer to a materialized linear projection followed by FP32
``log_softmax`` and ``gather``. The projection uses the input dtype.

.. code-block:: bash

   python -m pytest -q tests/test_logprobs_cpu.py tests/test_projection_audit_cpu.py
   PYTHONPATH=. python scripts/audit_projection.py > native.jsonl

To check a tiled implementation, put its checkout on the Python path.
Replace ``my_head:score`` with the importable module and function name.

.. code-block:: bash

   PYTHONPATH=../candidate python scripts/audit_projection.py --tiled my_head:score > tiled.jsonl

The function takes hidden states ``[N, H]``, head weights ``[V, H]`` and
int64 labels ``[N]``. Return differentiable FP32 log probabilities ``[N]``.
Keep TF32 disabled for the FP32 comparison. Both commands emit JSON Lines
and exit nonzero on a failed check.

Read the results
----------------

* Check ``logp_max_abs`` and ``loss_max_abs`` alongside the input and weight
  gradients. Loss is negative mean log probability over unmasked positions,
  or zero for an empty mask. Backward uses signed upstream weights including
  zeros. The tied case adds an embedding lookup from the same weight so both
  gradient contributions must reach that parameter.
* FP32 uses absolute and relative tolerances of 1e-5 on values and a
  relative L2 limit of 1e-4 on each gradient. BF16 uses 1e-2 and 2%,
  respectively. A zero reference gradient requires exact zeros and has
  a null relative error. Compare the absolute L2 error and reference norm
  when interpreting a large ratio for a nearly saturated target.
* In the 4096-token cases, ``ms`` contains ten synchronized forward and
  backward timings after two warmups. ``allocated`` and ``reserved`` are
  peak PyTorch CUDA bytes. ``extra`` subtracts the pre-run live allocation.
  For ``--tiled``, this increase must be below both the reference increase
  and one dense ``[N, V]`` tensor in the input dtype. This conservative
  check includes gradients and cannot see allocations outside PyTorch.

Measure full Trainer updates separately. Check the selected scorer actually
ran and compare each option with its own disabled control. Weight sharing
alone can change resident memory even if the projection is unchanged.

Recursive Self-Improvement (RSI)
================================

In AReno, an agent can train the model that generates its own actions.
Pi uses a local AReno server for inference. When Pi submits a training
block, AReno updates that same model in memory. Pi's next request uses the
new weights. This closes the :doc:`training-loop` within one session.

Start with a checkpoint and a prompt
------------------------------------

From the repository root, choose a model that can call tools. For example,
give Pi a task with an answer it can check independently.

.. code-block:: bash

   ./areno-rsi --ckpt Qwen/Qwen3-4B \
     --prompt 'Improve at fraction addition. Check answers with Python, train on verified corrections, and compare held-out accuracy before and after.'

``areno-rsi`` checks for Pi and installs it if needed. It sets up AReno,
resolves the checkpoint, starts a local LoRA server, and passes your
prompt to Pi. The ``areno-serve-train`` skill
gives Pi access to the training API. You can specify the judge, number of
updates, and stopping rule in the prompt. The launcher adds no training
instructions. A session can finish without changing any weights.

Pi can run shell commands on the host. Use trusted models and prompts.
See :ref:`rsi-launcher` for prerequisites, local checkpoints, and prompt files.

Decide which examples to train on
---------------------------------

For the fraction task, first reserve a fixed set of unseen questions.
Record the model's answers before training. Keep these questions and
their answers out of the training blocks. On a separate set of exercises,
use Python's ``fractions.Fraction`` to check each candidate.

.. list-table:: Example feedback for 1/3 + 1/4
   :header-rows: 1
   :widths: 22 78

   * - Candidate
     - Training decision
   * - ``7/12``
     - Verified correct. Use it as a supervised target or give it a positive reward.
   * - ``2/7``
     - Verified wrong. Give it a lower reward. For supervised learning, pair
       the question with the verified correction ``7/12``.
   * - Checker failed
     - Leave the example unscored. Skip the group if any score is missing.

For **SFT**, Pi sends verified prompt and response pairs to ``POST /train``.
For **GRPO or GSPO**, Pi first requests several answers to the same question
from ``POST /train/rollout``. It scores every answer, then sends the group ID
and rewards in the original order to ``POST /train``. If every answer receives
the same score, the group provides no relative learning signal.

For a visual task such as SVG generation, specify how Pi should render each
candidate and which accessible judge to use. For example, score whether the
rendered image contains the requested shapes in the correct positions.
Keep the rubric fixed across the baseline and follow-up evaluation.

What happens during an update
-----------------------------

1. AReno queues the training block. Earlier generations finish and later
   requests wait. Pi must finish judging before submitting the block.
2. AReno runs one optimizer step, saves the adapter when autosave is enabled,
   and resumes inference. The blocking request returns the model version
   and training metrics.
3. Pi can evaluate the updated model on the reserved questions. For another
   round of scored training, sample fresh groups from the updated policy.
   Prior group IDs expire when training starts.

Check the outcome
-----------------

Compare the number of correct answers on the same held-out questions with
the same decoding settings. Review both newly correct answers and regressions.
A higher model version confirms an update. Only the evaluation tells you
whether performance improved on that task.

The launcher records the final version and checkpoint path in
``runs/rsi/run.*/result.json``. Updates take effect immediately and there
is no automatic rollback. To return to an earlier adapter, start a new
session with the same base checkpoint and ``--adapter PATH``. For request
formats and failure handling, see :ref:`rsi-blocking-updates`.

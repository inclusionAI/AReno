Recursive Self-Improvement (RSI)
================================

In AReno, an agent can train the model that generates its own actions.
Pi uses a local AReno server for inference. When Pi submits a training
block, AReno updates that same model in memory. Pi's next request uses the
new weights. This closes the :doc:`training-loop` within one session.

The live model
--------------

``areno-rsi`` loads the base checkpoint, starts a local LoRA server and
connects Pi to it. The launcher tells Pi to use the existing server for
training and saving. Updates change the live adapter while the base
checkpoint stays unchanged.

Your prompt sets the goal and can specify the judge, update budget and
stopping rule. Pi records the acceptance criteria with the bundled
``rsi_goal`` tool. The goal extension checks any minimum score in the
plan against the measured result. Pi judges qualitative criteria and
reports its evidence. A session can finish without changing any weights.
Pi can run shell commands on the host. Use trusted models and prompts.
See :ref:`rsi-launcher` for setup and usage.

Feedback and evaluation
-----------------------

For training requests, Pi starts with ``areno-rsi-dataset-prepare``. It
chooses the amount and mix of data based on the task, coverage and budget.
It keeps related cases together when splitting the data into a training
set and a fixed held-out set.

Pi runs ``areno-serve-eval`` to establish a baseline. The skill sends each
held-out prompt to the live model in a fresh conversation, scores the
response and checks that the model version stayed fixed during evaluation.
The RSI training helper checks for a baseline and repeats the evaluation
after each successful update. Direct requests to ``POST /train`` bypass
these checks.

Pi compares overall and per-category scores with the baseline and previous
version. If results fall short, Pi can generate fresh training cases for
weak categories. The held-out set and judge stay fixed across updates.
If evaluation fails, Pi should pause training and retry evaluation alone.
At exit, the launcher reports scores and flags missing evaluations.

The ``areno-serve-train`` skill submits feedback to ``POST /train`` in two forms.

* **SFT** uses verified prompt and response pairs as supervised targets.
* **GRPO and GSPO** use groups of responses sampled by ``POST /train/rollout``.
  Pi scores each group and submits its ID and rewards in the original order.
  Skip groups with missing scores or identical rewards.

What happens during an update
-----------------------------

1. Pi finishes judging and submits a training block. AReno lets active
   generations finish and queues later requests.
2. AReno runs one optimizer step, saves the adapter and resumes inference.
   The request returns the new model version and training metrics.
3. Pi evaluates the updated model. For another round of scored training,
   Pi samples fresh groups because prior group IDs expire when training starts.

Saving and recovery
-------------------

The launcher enables autosave after each update. To keep a separate copy
of an evaluated adapter, Pi can use ``areno-serve-save`` to submit the
evaluated version as ``expected_version`` to ``POST /save``. If the live version
has changed, the server rejects the save. Saving leaves the version and
weights unchanged.

The launcher records the final version and checkpoint path in
``runs/rsi/run.*/result.json``. There is no automatic rollback. To return
to an earlier adapter, start a new session with the same base checkpoint
and ``--adapter PATH``. For request formats and failure handling, see
:ref:`rsi-blocking-updates`.

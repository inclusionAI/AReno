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

The RSI skills are stateless. Pi decides which ones to call and in what
order. Each call uses its inputs and, for server operations, the current
live model. The model weights, rollout groups and checkpoints belong to
the server. The skills need no history of earlier calls.

Pi can use existing data or call ``areno-rsi-dataset-prepare`` to write or
append training cases, evaluation cases or both. Pi chooses the amount
and mix based on the task, coverage and budget.

For self-improvement, Pi normally calls ``areno-serve-eval`` before training
and again after each update. Each invocation sends the prompts to the live
model in fresh conversations and checks that the version stayed fixed.
The measured v0 score is the pre-training baseline, even if it is zero.
Pi can repeat an evaluation at any version or change the cases or judge.

Pi compares results from matching cases and judges. It can use category
scores to identify weak areas and generate more training data. Keeping
held-out cases and related variants out of training makes these
comparisons more informative.

The ``areno-serve-train`` skill submits feedback to ``POST /train`` in two forms.

* **SFT** uses verified prompt and response pairs as supervised targets.
* **GRPO and GSPO** use groups of responses sampled by ``POST /train/rollout``.
  Pi scores each group and submits its ID and rewards in the original order.
  Skip groups with missing scores or identical rewards.

For agentic tasks, Pi can sample tool calls, execute them in the task
environment and return observations to the same trajectory. It gives
each trajectory one reward. The model learns from its own actions while
conditioning on earlier turns and tool results. See
:ref:`rsi-blocking-updates` for the request format.

What happens during an update
-----------------------------

1. Pi finishes judging and submits a training block. AReno lets active
   generations finish and queues later requests.
2. AReno runs one optimizer step, saves the adapter and resumes inference.
   The request returns the new model version and training metrics.
3. Pi can evaluate the updated model in a separate call. For another round
   of scored training, Pi samples fresh groups because prior group IDs
   expire when training starts.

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

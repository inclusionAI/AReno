Gymnasium rollout
=================

Issue #669 adds a shared rollout factory for existing Gymnasium environments.
It accepts an environment factory, an observation encoder, and an action
decoder, then returns an async run_agent(ctx, batch) function and an
episode-return reward_fn.

.. code-block:: python

   import gymnasium as gym

   from areno.integrations.gymnasium import make_gymnasium_rollout

   def encode_observation(observation):
       position, velocity, angle, angular_velocity = observation
       return (
           "position={:.3f}, velocity={:.3f}, "
           "angle={:.3f}, angular_velocity={:.3f}. "
           "Reply with 0 or 1."
       ).format(position, velocity, angle, angular_velocity)

   def decode_action(model_text):
       return int(model_text.strip())

   run_agent, reward_fn = make_gymnasium_rollout(
       make_env=lambda: gym.make("CartPole-v1"),
       encode_observation=encode_observation,
       decode_action=decode_action,
       max_episode_steps=128,
   )

The factory creates one environment per prompt/sample, keeps each environment
state isolated, and records the complete episode return for reward scoring.
An observation encoder can return OpenAI content parts for RGB or other
multimodal environments.

Use the returned functions with the existing training hooks:

.. code-block:: bash

   areno train \
     --agent-fn examples/gymnasium/cartpole_task.py \
     --reward-fn-path examples/gymnasium/cartpole_task.py \
     --algo gspo

The first rollout request includes the dataset prompt and encoded observation.
Later requests include the previous assistant response and the next
observation. Termination, truncation, the local episode-step limit, invalid
actions, and environment cleanup are recorded in the source record used by
reward_fn.

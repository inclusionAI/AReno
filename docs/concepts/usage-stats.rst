Usage Statistics
================

AReno collects session-level usage statistics from training and serving runs
to understand which backends, models, and features are used. Reporting is on
by default (``ARENO_USAGE_STATS=1``). AReno attempts to send a report at
startup, every 20 minutes, and on normal shutdown. Training and serving
continue if the reporting endpoint is unreachable.

Reports use a random session ID and include AReno and runtime versions,
backend and hardware information, and counts of training steps, rollout
batches, or serving requests. When available, reports include the model and
checkpoint size, quantization, training algorithm, and selected settings
such as batch size and learning rate. The collector can derive coarse
location from the source IP and stores only the country and region for
geolocation.

Disable reporting
-----------------

Set this environment variable before starting AReno:

.. code-block:: bash

   export ARENO_USAGE_STATS=0

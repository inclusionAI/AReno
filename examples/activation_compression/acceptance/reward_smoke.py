"""Tiny bounded reward for the local GSPO smoke acceptance runs.

The reward is deliberately simple and only used to exercise the native RL
training path (including ``train/logp_abs_diff_mean`` and reward logging) on a
small local dataset. It returns a value in [0, 1].
"""

from __future__ import annotations

import re


def reward_fn(record) -> float:
    solutions = getattr(record, "answer", None)
    if solutions is None:
        return 0.0
    target = str(solutions[0] if isinstance(solutions, list) else solutions).strip()
    completion = str(getattr(record, "completion", "") or "")
    numbers = re.findall(r"-?\d+", completion)
    if numbers and numbers[-1] == target:
        return 1.0
    if target in completion:
        return 0.5
    if completion.strip():
        # Prefer concise attempts while staying bounded in [0, 1]; the small
        # length-dependent variation keeps group advantages non-zero for this
        # synthetic smoke task.
        return max(0.05, min(0.35, 0.35 - len(completion) / 200.0))
    return 0.0

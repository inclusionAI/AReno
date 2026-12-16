"""Convert FineTome text conversations to Qwen3 SFT prompt/response rows."""

from __future__ import annotations

_ROLES = {"system": "system", "human": "user", "gpt": "assistant"}


def load_training_dataset(dataset_path: str, *, default_loader, **_: object) -> list[dict[str, str]]:
    """Use preceding turns as context and supervise each assistant answer."""
    records = []
    for row in default_loader(dataset_path):
        turns = row["conversations"]
        if any(turn["from"] not in _ROLES or not isinstance(turn["value"], str) for turn in turns):
            continue

        history: list[str] = []
        for turn in turns:
            role = _ROLES[turn["from"]]
            content = turn["value"]
            prefix = f"<|im_start|>{role}\n"
            if role == "assistant" and history and content.strip():
                records.append({"prompt": "".join(history) + prefix, "response": content})
            history.append(f"{prefix}{content}<|im_end|>\n")
    return records

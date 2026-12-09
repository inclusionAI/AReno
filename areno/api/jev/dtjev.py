"""LingDT single-choice protocol and fixed pointer-head adapter training."""

import json
import math
from functools import lru_cache
from pathlib import Path

from areno.api.jev.labels.trainer import LabelJevTrainer
from areno.api.models import TrainSequence


def choice_row(state, question, target, tokenizer, max_seq_len):
    criteria = question["criteria"]
    if question["type"] != "choice" or not isinstance(criteria, dict) or len(criteria) < 2:
        raise ValueError("dtjev requires a choice with at least two named options")
    if isinstance(target, dict):
        if set(target) != set(criteria):
            raise ValueError("dtjev target keys must match options")
        distribution = [float(target[name]) for name in criteria]
    else:
        if target not in criteria:
            raise ValueError("dtjev target must name an option")
        distribution = [float(name == target) for name in criteria]
    if any(p < 0 or not math.isfinite(p) for p in distribution) or not math.isclose(sum(distribution), 1, abs_tol=1e-5):
        raise ValueError("invalid dtjev choice target")
    instructions = question.get("instructions") or ""
    if instructions and not state.endswith("\n"):
        instructions = "\n\n" + instructions
    tokens = tokenizer.encode(state + instructions, add_special_tokens=False)
    positions = []
    for name, desc in criteria.items():
        tokens.append(157156)
        tokens.extend(tokenizer.encode(f"{name} - {desc}" if desc else name, add_special_tokens=False))
        tokens.append(157157)
        positions.append(len(tokens) - 1)
    tokens.append(157153)
    if len(tokens) > max_seq_len:
        raise ValueError(f"dtjev choice has {len(tokens)} tokens, exceeds {max_seq_len}")
    return TrainSequence(tokens=tokens, features={"label_jev": {"option_positions": positions, "target": distribution}})


@lru_cache(maxsize=1)
def _load_pointer(model_path, device):
    from safetensors.torch import load_file

    root = Path(model_path)
    meta = json.loads((root / "decision_head.json").read_text())
    weights = load_file(str(root / meta["primary_file"]), device=str(device))
    scale = int(meta["head_dim"]) ** -0.5 / float(meta["temperature"])
    return {name: tensor.float() for name, tensor in weights.items()}, scale


def packed_pointer_scores(hidden, pack, model_path):
    import torch
    from torch.nn.functional import linear

    weights, scale = _load_pointer(model_path, hidden.device)
    questions = pack["_label_questions"]
    bounds = pack["train_cu_seqlens"].long()
    sizes = [len(question["option_positions"]) for question in questions]
    offsets = torch.tensor([i for q in questions for i in q["option_positions"]], device=hidden.device)
    repeats = torch.tensor(sizes, device=hidden.device)
    rows = torch.arange(len(sizes), device=hidden.device).repeat_interleave(repeats, output_size=len(offsets))
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        query = linear(hidden[bounds[1 : len(sizes) + 1] - 1].float(), weights["query.weight"], weights["query.bias"])
        key = linear(hidden[bounds[rows] + offsets].float(), weights["key.weight"], weights["key.bias"])
        return ((query[rows] * key).sum(-1) * scale).split(sizes)


def choice_loss(pack, scores):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    losses, correct = [], []
    for question, logits in zip(pack["_label_questions"], scores, strict=True):
        target = logits.new_tensor(question["target"])
        losses.append(binary_cross_entropy_with_logits(logits, target))
        correct.append((logits.argmax() == target.argmax()).float())
    loss = torch.stack(losses).mean()
    return loss * pack.get("_label_weight", 1.0), {
        "pointer_bce": loss.detach(),
        "choice_accuracy": torch.stack(correct).mean(),
    }


class DtJevTrainer(LabelJevTrainer):
    def _encode_question(self, question, tokenizer):
        return choice_row(*question, tokenizer, self.config.max_seq_len)

    def _save_protocol(self, path, tokenizer):
        (Path(path) / "dtjev_config.json").write_text(
            json.dumps(
                {
                    "format": "lingdt-choice-v1",
                    "objective": "one_hot_bce",
                    "pointer_head": "frozen_base",
                    "max_seq_len": self.config.max_seq_len,
                },
                indent=2,
            )
            + "\n"
        )

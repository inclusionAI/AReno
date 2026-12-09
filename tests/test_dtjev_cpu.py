import json

import pytest
import torch
from safetensors.torch import save_file

from areno.api.jev.dtjev import choice_loss, choice_row, packed_pointer_scores


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


def test_choice_format_and_order():
    question = {"type": "choice", "instructions": "i", "criteria": {"z": "Z", "a": ""}}
    row = choice_row("s", question, "a", Tokenizer(), 32)
    assert row.tokens == [115, 10, 10, 105, 157156, 122, 32, 45, 32, 90, 157157, 157156, 97, 157157, 157153]
    assert row.features["label_jev"] == {"option_positions": [10, 13], "target": [0, 1]}
    with pytest.raises(ValueError, match="exceeds"):
        choice_row("s", question, "a", Tokenizer(), 3)


def test_packed_scores_and_backprop_match_individual_reference(tmp_path):
    torch.manual_seed(3)
    query, key = torch.nn.Linear(5, 3), torch.nn.Linear(5, 3)
    weights = {
        f"{name}.{k}": v for name, layer in [("query", query), ("key", key)] for k, v in layer.state_dict().items()
    }
    save_file(weights, tmp_path / "head.safetensors")
    (tmp_path / "decision_head.json").write_text(
        json.dumps({"head_dim": 3, "temperature": 2, "primary_file": "head.safetensors"})
    )
    h = torch.randn(12, 5, requires_grad=True)
    questions = [{"option_positions": [0, 2], "target": [0, 1]}, {"option_positions": [1, 3, 5], "target": [0, 0, 1]}]
    pack = {"_label_questions": questions, "train_cu_seqlens": torch.tensor([0, 4, 12])}
    scores = packed_pointer_scores(h, pack, str(tmp_path))
    for result, decide, opts in zip(scores, [3, 11], [[0, 2], [5, 7, 9]], strict=True):
        torch.testing.assert_close(result, (key(h[opts]) * query(h[decide])).sum(-1) / (3**0.5 * 2))
    loss, _ = choice_loss(pack, scores)
    loss.backward()
    assert loss.isfinite() and h.grad.abs().sum() > 0

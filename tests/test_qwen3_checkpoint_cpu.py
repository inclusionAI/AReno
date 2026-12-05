import pytest
import torch
import torch.nn.functional as F

from areno.engine.checkpoints.common import load_checkpoint_weights, save_checkpoint_weights
from areno.engine.config import ModelConfig
from areno.engine.parallel.context import TPContext, get_tp_context, set_tp_context
from areno.models.qwen3.checkpoint import CHECKPOINT_SPEC
from areno.models.qwen3.model import Qwen3ForCausalLM


@pytest.fixture(autouse=True)
def single_rank_context():
    previous = get_tp_context()
    set_tp_context(TPContext(rank=0, world_size=1, device=torch.device("cpu"), group=None))
    try:
        yield
    finally:
        set_tp_context(previous)


@pytest.mark.parametrize("tied", [False, True])
def test_qwen3_checkpoint_preserves_updated_embedding_and_head(tmp_path, tied):
    config = ModelConfig(
        vocab_size=16,
        hidden_size=8,
        num_hidden_layers=0,
        tie_word_embeddings=tied,
        dtype=torch.float32,
    )
    model = Qwen3ForCausalLM(config)
    assert (model.lm_head.weight is model.embed_tokens.weight) == tied
    model.to(dtype=torch.float64)
    assert (model.lm_head.weight is model.embed_tokens.weight) == tied

    tokens = torch.tensor([[1, 2, 3]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    initial_embedding = model.embed_tokens.weight.detach().clone()
    initial_head = model.lm_head.weight.detach().clone()
    logits = F.linear(F.embedding(tokens, model.embed_tokens.weight), model.lm_head.weight)
    logits.square().sum().backward()
    optimizer.step()
    assert not torch.equal(model.embed_tokens.weight, initial_embedding)
    assert not torch.equal(model.lm_head.weight, initial_head)

    saved = save_checkpoint_weights(model, str(tmp_path / "checkpoint"), None, CHECKPOINT_SPEC)
    restored = Qwen3ForCausalLM(config).to(dtype=torch.float64)
    load_checkpoint_weights(restored, saved, CHECKPOINT_SPEC)
    assert (restored.lm_head.weight is restored.embed_tokens.weight) == tied
    torch.testing.assert_close(restored.embed_tokens.weight, model.embed_tokens.weight, atol=0, rtol=0)
    torch.testing.assert_close(restored.lm_head.weight, model.lm_head.weight, atol=0, rtol=0)

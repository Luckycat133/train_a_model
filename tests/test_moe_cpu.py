"""Real CPU expert-index balancing and checkpoint equivalence."""
from copy import deepcopy

import pytest
import torch
import torch.utils.checkpoint

from src.model import MoELayer, SimpleTransformer


@pytest.mark.parametrize('experts,top_k', [(4, 1), (4, 2), (8, 2), (4, 4)])
def test_auxiliary_loss_counts_selected_experts_and_backpropagates(experts, top_k):
    torch.manual_seed(57)
    layer = MoELayer(8, 16, num_experts=experts, top_k=top_k, aux_loss_coef=0.02).train()
    x = torch.randn(2, 7, 8, requires_grad=True)
    probabilities = layer.router(x.reshape(-1, 8)).softmax(-1)
    selections = probabilities.topk(top_k, dim=-1).indices
    counts = [sum(int(expert == index) for token in selections.tolist() for expert in token)
              for index in range(experts)]
    frequencies = torch.tensor(counts, dtype=x.dtype) / selections.numel()
    expected = experts * (probabilities.mean(0) * frequencies).sum() * 0.02
    output, aux = layer(x)
    torch.testing.assert_close(aux, expected, rtol=1e-6, atol=1e-8)
    assert torch.isfinite(aux) and aux >= 0
    _, duplicated_aux = layer(x.repeat(2, 1, 1))
    torch.testing.assert_close(duplicated_aux, aux, rtol=1e-6, atol=1e-8)
    (output.square().sum() + aux).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.router.weight.grad is not None
    assert torch.isfinite(layer.router.weight.grad).all()
    assert torch.count_nonzero(layer.router.weight.grad) > 0
    for expert in selections.unique().tolist():
        for parameter in layer.experts[expert].parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0


def small_model():
    return SimpleTransformer(37, d_model=16, nhead=4, num_layers=2,
                             dim_feedforward=32, dropout=0.1, max_len=16,
                             use_moe=True, num_experts=4, top_k=2).train()


def test_moe_checkpoint_preserves_logits_aux_gradients_and_latest_execution_monitor():
    torch.manual_seed(99)
    ordinary = small_model()
    checkpointed = deepcopy(ordinary)
    checkpointed.enable_gradient_checkpointing()
    tokens = torch.randint(0, 37, (2, 7))
    torch.manual_seed(91)
    expected, _, expected_aux = ordinary(tokens, return_aux_loss=True)
    (expected.square().mean() + expected_aux).backward()
    torch.manual_seed(91)
    # Also exercise full recomputation, where monitoring writes run again.
    with torch.utils.checkpoint.set_checkpoint_early_stop(False):
        actual, _, actual_aux = checkpointed(tokens, return_aux_loss=True)
    (actual.square().mean() + actual_aux).backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_aux, expected_aux, rtol=0, atol=0)
    for (name, first), (other_name, second) in zip(ordinary.named_parameters(), checkpointed.named_parameters()):
        assert name == other_name
        assert (first.grad is None) == (second.grad is None)
        if first.grad is not None:
            assert torch.isfinite(second.grad).all()
            torch.testing.assert_close(second.grad, first.grad, rtol=1e-5, atol=1e-6)
    for first, second in zip(ordinary.transformer_blocks, checkpointed.transformer_blocks):
        torch.testing.assert_close(first.feed_forward.expert_load, second.feed_forward.expert_load, rtol=0, atol=0)


def test_compile_eager_backend_accepts_moe_with_checkpointing():
    torch.manual_seed(319)
    model = small_model()
    model.enable_gradient_checkpointing()
    model.compile(backend='eager')
    logits, _, aux = model(torch.randint(0, 37, (2, 7)), return_aux_loss=True)
    loss = logits.square().mean() + aux
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embedding.weight.grad is not None
    assert torch.isfinite(model.embedding.weight.grad).all()

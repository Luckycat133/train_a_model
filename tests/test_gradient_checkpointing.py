"""Real CPU output/gradient equivalence and activation-checkpoint routing."""
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.utils.checkpoint

from src.model import SimpleTransformer
from src.training.base_trainer import BaseTrainer


def model_for(mode='modern', **options):
    return SimpleTransformer(37, d_model=16, nhead=4, num_layers=2,
                             dim_feedforward=32, dropout=0.1, max_len=32,
                             mode=mode, **options)


@pytest.mark.parametrize('mode,options', [
    ('legacy', {}), ('modern', {}), ('modern', {'use_weight_tying': True}),
    ('modern', {'use_sliding_window': True, 'window_size': 4}),
    ('modern', {'use_mla': True, 'mla_latent_dim': 8, 'mla_num_latent_heads': 2}),
])
@pytest.mark.parametrize('flag', ['use_checkpoint', 'gradient_checkpointing'])
def test_checkpoint_recomputes_without_changing_outputs_or_gradients(mode, options, flag):
    torch.manual_seed(17)
    ordinary = model_for(mode, **options).train()
    checkpointed = model_for(mode, **options, **{flag: True}).train()
    checkpointed.load_state_dict(ordinary.state_dict())
    tokens = torch.randint(0, 37, (2, 7))
    torch.manual_seed(71)
    expected = ordinary(tokens)
    expected.square().mean().backward()
    torch.manual_seed(71)
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        actual = checkpointed(tokens)
        actual.square().mean().backward()
    assert checkpoint.call_count == (1 if mode == 'legacy' else 2)
    assert all(call.kwargs['use_reentrant'] is False for call in checkpoint.call_args_list)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for (name, parameter), (other_name, other) in zip(ordinary.named_parameters(), checkpointed.named_parameters()):
        assert name == other_name
        assert parameter.grad is not None and other.grad is not None, name
        assert torch.isfinite(other.grad).all(), name
        torch.testing.assert_close(other.grad, parameter.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('mode', ['legacy', 'modern'])
def test_checkpoint_is_bypassed_in_eval_and_no_grad(mode):
    model = model_for(mode, use_checkpoint=True)
    tokens = torch.randint(0, 37, (2, 7))
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        model.eval()(tokens)
        with torch.no_grad():
            model.train()(tokens)
    checkpoint.assert_not_called()


def test_cache_and_partial_prefix_bypass_activation_checkpointing():
    model = model_for(use_checkpoint=True).train()
    tokens = torch.randint(0, 37, (2, 7))
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        _, cache = model(tokens[:, :3], use_cache=True)
        logits, cache = model(tokens[:, 3:], use_cache=True, past_key_values=cache)
        assert logits.shape == (2, 4, 37)
    checkpoint.assert_not_called()


@pytest.mark.parametrize('ratio,expected', [(0.0, 0), (0.5, 1), (1.0, 2)])
def test_ratio_and_enable_disable_control_actual_checkpoint_calls(ratio, expected):
    model = model_for(gradient_checkpointing=True, gradient_checkpointing_ratio=ratio)
    tokens = torch.randint(0, 37, (2, 7))
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        model(tokens).sum().backward()
    assert checkpoint.call_count == expected
    model.disable_gradient_checkpointing()
    assert not model.use_checkpoint and not model.gradient_checkpointing
    model.enable_gradient_checkpointing()
    assert model.use_checkpoint and model.gradient_checkpointing
    model.use_checkpoint = False
    assert not model.gradient_checkpointing
    model.gradient_checkpointing = True
    assert model.use_checkpoint
    model.set_gradient_checkpointing_ratio(1.0)
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        model(tokens).sum().backward()
    assert checkpoint.call_count == 2


@pytest.mark.parametrize('ratio', [-0.1, 1.1, float('nan')])
def test_invalid_ratio_is_rejected(ratio):
    with pytest.raises(ValueError, match='ratio'):
        model_for(gradient_checkpointing_ratio=ratio)


def test_legacy_rejects_unsupported_partial_layer_ratio():
    with pytest.raises(ValueError, match='legacy'):
        model_for('legacy', gradient_checkpointing_ratio=0.5)


def test_base_trainer_applies_requested_ratio_to_real_model():
    model = model_for()
    harness = SimpleNamespace(model=model, config=SimpleNamespace(
        use_gradient_checkpointing=True, gradient_checkpointing_ratio=0.5))
    BaseTrainer._apply_gradient_checkpointing(harness)
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        model(torch.randint(0, 37, (2, 7))).sum().backward()
    assert checkpoint.call_count == 1


@pytest.mark.parametrize('flag', ['use_checkpoint', 'use_gradient_checkpointing'])
def test_public_training_entry_enables_real_checkpointing(tmp_path, flag):
    from src.trainer import train_model

    root = Path(__file__).resolve().parents[1]
    with patch('torch.utils.checkpoint.checkpoint', wraps=torch.utils.checkpoint.checkpoint) as checkpoint:
        trained = train_model(
            train_file=str(root / 'examples/quick_train.jsonl'),
            tokenizer_path=str(root / 'tokenizer.json'),
            model_save_dir=str(tmp_path), device=torch.device('cpu'),
            context_length=16, batch_size=2, d_model=16, nhead=4, num_layers=1,
            dim_feedforward=32, dropout=0.0, epochs=1, num_workers=0,
            use_amp=False, use_compile=False, night_mode=False, auto_resume=False,
            **{flag: True},
        )
    assert trained.gradient_checkpointing is True
    assert checkpoint.call_count > 0
    assert (tmp_path / 'model_epoch_1.pt').is_file()

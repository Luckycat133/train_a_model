"""Real CPU tiny-tensor update semantics; no corpus or production-model training."""
from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from inkcat.trainer_t4 import T4TrainConfig, T4Trainer


class _TinyObjective(torch.nn.Module):
    """Three scalar logits, so reference gradients can be checked exactly."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64))

    def forward(self, input_ids, labels, chunk_size):
        targets = labels[:, 1:].reshape(-1)
        valid = targets != -100
        if not valid.any():
            return self.weight.sum() * 0.0, None
        logits = self.weight.expand(int(valid.sum()), -1)
        return F.cross_entropy(logits, targets[valid]), None


def _batch(labels):
    target = torch.tensor(labels, dtype=torch.long)
    return {"input_ids": torch.zeros_like(target), "labels": target}


def _trainer(*, accum=2, optimizer_class=torch.optim.SGD, weight_decay=0.0):
    model = _TinyObjective()
    optimizer = optimizer_class(model.parameters(), lr=0.2, weight_decay=weight_decay)
    config = T4TrainConfig(model_preset="inkcat-0.2-t4-500m", stage="sft", optimizer="sgd",
                           lr=0.2, min_lr=0.2, warmup_steps=0, max_steps=10,
                           micro_batch_size=1, grad_accum_steps=accum, seq_len=4, max_grad_norm=100.0)
    return model, T4Trainer(config, model, optimizer=optimizer, device="cpu")


def _reference(model, batches):
    reference = deepcopy(model)
    optimizer = torch.optim.SGD(reference.parameters(), lr=.2)
    labels = torch.cat([batch["labels"] for batch in batches], dim=0)
    loss, _ = reference(torch.zeros_like(labels), labels, 256)
    loss.backward()
    optimizer.step()
    return reference.weight.detach(), float(loss.detach())


def test_accumulation_matches_combined_target_weighted_gradient():
    model, trainer = _trainer(accum=2)
    a = _batch([[-100, 0, -100, -100]])
    b = _batch([[-100, 1, 1, 2]])
    expected, expected_loss = _reference(model, [a, b])
    first = trainer.train_step(a)
    second = trainer.train_step(b)
    assert not first["stepped"] and second["stepped"]
    assert torch.allclose(model.weight, expected, atol=1e-12, rtol=1e-12)
    assert second["loss"] == pytest.approx(expected_loss)
    assert second["applied_tokens"] == 4 and trainer.global_step == 1
    assert all(param.grad is None for param in model.parameters())


def test_partial_final_window_flush_matches_actual_targets(tmp_path):
    model, trainer = _trainer(accum=4)
    a = _batch([[-100, 0, -100, -100]])
    b = _batch([[-100, 1, 1, 2]])
    expected, _ = _reference(model, [a, b])
    trainer.train_step(a)
    with pytest.raises(RuntimeError, match="accumulation"):
        trainer.save_checkpoint(tmp_path / "partial.pt")
    result = trainer.train_step(b, flush=True)
    assert result["boundary"] and result["stepped"] and result["applied_tokens"] == 4
    assert torch.allclose(model.weight, expected, atol=1e-12, rtol=1e-12)
    assert trainer.save_checkpoint(tmp_path / "finished.pt").exists()


def test_all_ignored_window_does_not_apply_weight_decay_or_step():
    model, trainer = _trainer(accum=1, weight_decay=.5)
    before = model.weight.detach().clone()
    result = trainer.train_step(_batch([[-100, -100, -100, -100]]))
    assert result["boundary"] and not result["stepped"]
    assert result["skip_reason"] == "no_targets" and result["applied_tokens"] == 0
    assert trainer.global_step == 0
    assert torch.equal(model.weight, before)


def test_mixed_empty_microbatch_does_not_dilute_nonempty_gradient():
    model, trainer = _trainer(accum=2)
    empty = _batch([[-100, -100, -100, -100]])
    actual = _batch([[-100, 1, 1, 2]])
    expected, expected_loss = _reference(model, [actual])
    trainer.train_step(empty)
    result = trainer.train_step(actual)
    assert result["stepped"] and result["applied_tokens"] == 3
    assert torch.allclose(model.weight, expected, atol=1e-12, rtol=1e-12)
    assert result["loss"] == pytest.approx(expected_loss)


def test_cpu_grad_scaler_overflow_does_not_advance_step_and_can_retry():
    model, trainer = _trainer(accum=1)
    if not hasattr(torch, "amp") or not hasattr(torch.amp, "GradScaler"):
        pytest.skip("public CPU GradScaler requires newer torch")
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=1000)
    batch = _batch([[-100, 1, 1, 2]])
    before = model.weight.detach().clone()
    expected, _ = _reference(model, [batch])
    hook = model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    skipped = trainer.train_step(batch)
    hook.remove()
    assert skipped["boundary"] and not skipped["stepped"]
    assert skipped["skip_reason"] == "amp_overflow" and skipped["applied_tokens"] == 0
    assert trainer.global_step == 0 and torch.equal(model.weight, before)
    assert trainer.scaler.get_scale() == 4.
    recovered = trainer.train_step(batch)
    assert recovered["stepped"] and trainer.global_step == 1
    assert torch.allclose(model.weight, expected, atol=1e-12, rtol=1e-12)


def test_nonamp_nonfinite_gradient_failure_blocks_until_checkpoint_reload(tmp_path):
    model, trainer = _trainer(accum=1)
    checkpoint = trainer.save_checkpoint(tmp_path / "checkpoint_step_000000.pt")
    before = model.weight.detach().clone()
    batch = _batch([[-100, 1, 1, 2]])
    hook = model.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train_step(batch)
    hook.remove()
    assert trainer.global_step == 0 and torch.equal(model.weight, before)
    with pytest.raises(RuntimeError, match="failed"):
        trainer.train_step(batch)
    with pytest.raises(RuntimeError, match="failed"):
        trainer.save_checkpoint(tmp_path / "invalid.pt")
    trainer.load_checkpoint(checkpoint)
    assert trainer.train_step(batch)["stepped"] and trainer.global_step == 1


def test_partial_optimizer_failure_cannot_publish_or_continue(tmp_path):
    class FaultySGD(torch.optim.SGD):
        fail = True

        @torch.no_grad()
        def step(self, closure=None):
            if self.fail:
                self.param_groups[0]["params"][0].add_(10)
                raise RuntimeError("injected optimizer failure")
            return super().step(closure)

    model, trainer = _trainer(accum=1, optimizer_class=FaultySGD)
    checkpoint = trainer.save_checkpoint(tmp_path / "checkpoint_step_000000.pt")
    before = model.weight.detach().clone()
    batch = _batch([[-100, 1, 1, 2]])
    with pytest.raises(RuntimeError, match="injected optimizer failure"):
        trainer.train_step(batch)
    assert not torch.equal(model.weight, before)  # real partial mutation
    with pytest.raises(RuntimeError, match="failed"):
        trainer.save_checkpoint(tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match="failed"):
        trainer.train_step(batch)
    trainer.load_checkpoint(checkpoint)
    assert torch.equal(model.weight, before)
    trainer.optimizer.fail = False
    assert trainer.train_step(batch)["stepped"]


def test_failed_cpu_amp_step_recreates_scaler_and_restores_checkpoint(tmp_path):
    if not hasattr(torch, "amp") or not hasattr(torch.amp, "GradScaler"):
        pytest.skip("public CPU GradScaler requires newer torch")

    class FaultySGD(torch.optim.SGD):
        fail = True

        def step(self, closure=None):
            if self.fail:
                raise RuntimeError("injected scaled optimizer failure")
            return super().step(closure)

    _, trainer = _trainer(accum=1, optimizer_class=FaultySGD)
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.)
    previous_scaler = trainer.scaler
    checkpoint = trainer.save_checkpoint(tmp_path / "checkpoint_step_000000.pt")
    batch = _batch([[-100, 1, 1, 2]])
    with pytest.raises(RuntimeError, match="injected scaled optimizer failure"):
        trainer.train_step(batch)
    trainer.load_checkpoint(checkpoint)
    assert trainer.scaler is not previous_scaler and trainer.scaler.get_scale() == 8.
    trainer.optimizer.fail = False
    assert trainer.train_step(batch)["stepped"]


def test_checkpoint_reload_can_replace_corrupt_live_optimizer_state(tmp_path):
    _, trainer = _trainer(accum=1)
    checkpoint = trainer.save_checkpoint(tmp_path / "checkpoint_step_000000.pt")
    # An interrupted optimizer is not a trusted source of moment metadata.
    trainer.optimizer.state[999] = {"momentum_buffer": torch.ones(5)}
    trainer._training_step_failed = True
    trainer.load_checkpoint(checkpoint)
    assert 999 not in trainer.optimizer.state
    assert trainer.train_step(_batch([[-100, 1, 1, 2]]))["stepped"]


def test_cannot_change_update_boundary_inside_pending_window_even_with_same_normalizer():
    _, trainer = _trainer(accum=2)
    batch = _batch([[-100, 1, 1, 2]])
    trainer.train_step(batch)
    trainer.config.grad_accum_steps = 1
    trainer.config.micro_batch_size = 2
    with pytest.raises(RuntimeError, match="accumulation configuration"):
        trainer.train_step(batch)

"""Real single-process CPU optimizer/accumulation contracts, with optional Accelerate."""

import copy
import math
import json
import random
import shutil
from pathlib import Path

import numpy as np
import signal

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.base_trainer import ACCELERATE_AVAILABLE, BaseTrainer, TrainingConfig


@pytest.fixture(autouse=True)
def isolate_training_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    previous_flags = (BaseTrainer.TERMINATE_TRAINING, BaseTrainer.SAVE_CHECKPOINT_SIGNAL)
    BaseTrainer.TERMINATE_TRAINING = BaseTrainer.SAVE_CHECKPOINT_SIGNAL = False
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(731)
        yield
    BaseTrainer.TERMINATE_TRAINING, BaseTrainer.SAVE_CHECKPOINT_SIGNAL = previous_flags
    random.setstate(python_rng)
    np.random.set_state(numpy_rng)
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


class LinearTrainer(BaseTrainer):
    """A real mean-squared-error objective with an explicit optional denominator."""

    def __init__(self, *args, weight_key=None, **kwargs):
        self.weight_key = weight_key
        self.updates = []
        super().__init__(*args, **kwargs)

    def build_model(self):
        return nn.Linear(2, 1).double()

    def build_optimizer(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.config.learning_rate, momentum=0.2)
        optimizer.register_step_post_hook(lambda opt, args, kwargs: self.updates.append({
            "lr": opt.param_groups[0]["lr"],
            "weights": [p.detach().clone() for p in self.model.parameters()],
        }))
        return optimizer

    def build_scheduler(self):
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.8)

    def compute_loss(self, batch, **kwargs):
        predicted = self.model(batch["input_ids"])
        target = batch["target_ids"]
        valid = target != -100
        loss = (predicted[valid] - target[valid]).square().mean()
        metrics = {"mse": loss.item()}
        if self.weight_key:
            metrics[self.weight_key] = valid.sum().item()
        return loss, metrics


def dataset(count, masked=False):
    inputs = torch.linspace(-0.7, 0.9, count * 2, dtype=torch.float64).reshape(count, 2)
    targets = inputs[:, :1] * 0.6 - inputs[:, 1:] * 0.4 + 0.2
    if masked:
        targets[1] = -100
        targets[7] = -100
    return TensorDataset(inputs, targets)


def config(tmp_path, accumulation=1, epochs=2):
    return TrainingConfig(
        use_amp=False, accumulation_steps=accumulation, epochs=epochs,
        learning_rate=0.05, max_grad_norm=0.0, auto_resume=False,
        log_interval=1, eval_interval=100, checkpoint_every=1,
        model_save_dir=str(tmp_path / "checkpoints"),
    )


def reference_updates(model, data, batch_size, epochs):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    updates = []
    for _ in range(epochs):
        for inputs, targets in DataLoader(data, batch_size=batch_size, shuffle=False):
            optimizer.zero_grad(set_to_none=True)
            valid = targets != -100
            loss = (model(inputs)[valid] - targets[valid]).square().mean()
            loss.backward()
            updates.append({"lr": optimizer.param_groups[0]["lr"]})
            optimizer.step()
            scheduler.step()
            updates[-1]["weights"] = [p.detach().clone() for p in model.parameters()]
    return updates, scheduler


@pytest.mark.parametrize("use_accelerate", [False, True], ids=["legacy", "accelerate"])
@pytest.mark.parametrize("weight_key,count,accumulation,masked", [
    (None, 10, 3, False),  # Equal-sized microbatches; incomplete accumulation window.
    ("loss_weight", 13, 3, False),  # A final microbatch of one example.
    ("num_tokens", 13, 2, True),  # Explicit valid-target counts vary across microbatches.
])
def test_fit_matches_merged_batches_and_scheduler(
    tmp_path, use_accelerate, weight_key, count, accumulation, masked
):
    if use_accelerate and not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise the real optional CPU integration")
    data = dataset(count, masked)
    model = nn.Linear(2, 1).double()
    expected, expected_scheduler = reference_updates(copy.deepcopy(model), data, 2 * accumulation, 2)
    trainer = LinearTrainer(
        config(tmp_path, accumulation), model=model,
        train_loader=DataLoader(data, batch_size=2, shuffle=False),
        device=torch.device("cpu"), use_accelerate=use_accelerate, weight_key=weight_key,
    )
    assert trainer.device.type == "cpu"
    trainer.fit()
    assert len(trainer.updates) == len(expected) == 2 * math.ceil(math.ceil(count / 2) / accumulation)
    for actual, reference in zip(trainer.updates, expected):
        assert actual["lr"] == pytest.approx(reference["lr"])
        for actual_weight, reference_weight in zip(actual["weights"], reference["weights"]):
            torch.testing.assert_close(actual_weight, reference_weight, rtol=1e-10, atol=1e-12)
    assert trainer.stats.current_step == 2 * math.ceil(count / 2)  # Existing microbatch meaning.
    assert trainer.stats.optimizer_updates == len(expected)
    assert trainer.scheduler.get_last_lr() == expected_scheduler.get_last_lr()
    assert trainer.scheduler.state_dict()["last_epoch"] == len(expected)
    assert all(parameter.grad is None for parameter in trainer.model.parameters())
    if use_accelerate:
        assert trainer.accelerator.num_processes == 1
        assert trainer.accelerator.device.type == "cpu"
        assert list((tmp_path / "checkpoints" / "final").glob("scheduler*"))
    else:
        assert trainer.accelerator is None
        assert list((tmp_path / "checkpoints").glob("checkpoint_epoch_*.pt"))


@pytest.mark.parametrize("use_accelerate", [False, True], ids=["legacy", "accelerate"])
def test_missing_loader_and_uninitialized_model_fail_explicitly(tmp_path, use_accelerate):
    if use_accelerate and not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise the real optional CPU integration")
    trainer = LinearTrainer(config(tmp_path), device=torch.device("cpu"), use_accelerate=use_accelerate)
    with pytest.raises(RuntimeError, match="Model not initialized"):
        trainer.training_step({})
    with pytest.raises(RuntimeError, match="Train loader not provided"):
        trainer.fit()


@pytest.mark.parametrize("invalid_weight", [0, -1, float("nan"), float("inf"), True])
def test_invalid_explicit_loss_weights_fail_before_backward(tmp_path, invalid_weight):
    class InvalidWeightTrainer(LinearTrainer):
        def compute_loss(self, batch, **kwargs):
            loss, metrics = super().compute_loss(batch, **kwargs)
            return loss, {**metrics, "loss_weight": invalid_weight}

    trainer = InvalidWeightTrainer(
        config(tmp_path), train_loader=DataLoader(dataset(2), batch_size=2),
        device=torch.device("cpu"), use_accelerate=False,
    )
    with pytest.raises(ValueError, match="loss weight"):
        trainer.fit()
    assert trainer.updates == []
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


class StochasticTrainer(LinearTrainer):
    def compute_loss(self, batch, **kwargs):
        loss, metrics = super().compute_loss(batch, **kwargs)
        return loss * (1 + 0.01 * (random.random() + np.random.random())), metrics


def seeded(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def assert_same_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same_state(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for item, reference in zip(actual, expected):
            assert_same_state(item, reference)
    else:
        assert actual == expected


def stochastic_trainer(path, epochs, *, resume_from=None, auto_resume=False):
    settings = config(path, accumulation=3, epochs=epochs)
    settings.resume_from = str(resume_from) if resume_from else None
    settings.auto_resume = auto_resume
    model = nn.Sequential(nn.Linear(2, 4), nn.Dropout(0.25), nn.Linear(4, 1)).double()
    return StochasticTrainer(
        settings, model=model,
        train_loader=DataLoader(dataset(13), batch_size=2, shuffle=True,
                                generator=torch.Generator().manual_seed(88)),
        device=torch.device("cpu"), use_accelerate=True, weight_key="loss_weight",
    )


@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "auto"])
def test_accelerate_epoch_resume_matches_uninterrupted_optimizer_scheduler_and_rng(tmp_path, automatic):
    if not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real checkpoint restore")
    seeded(123)
    continuous = stochastic_trainer(tmp_path / "continuous", 3)
    continuous.fit()
    expected_model = copy.deepcopy(continuous.model.state_dict())
    expected_optimizer = copy.deepcopy(continuous.optimizer.state_dict())
    expected_scheduler = copy.deepcopy(continuous.scheduler.state_dict())
    expected_rng = (torch.rand(4), random.random(), np.random.random())

    seeded(123)
    first = stochastic_trainer(tmp_path / "split", 1)
    first.fit()
    owned = tmp_path / "split" / "checkpoints"
    noise = owned / "epoch_999_step_999"
    noise.mkdir()
    (noise / "trainer-manifest.json").write_text("{}")
    seeded(999)  # Restore must replace unrelated process and loader RNG state.
    resumed = stochastic_trainer(tmp_path / "split", 3,
                                 resume_from=None if automatic else owned / "final",
                                 auto_resume=automatic)
    resumed.fit()
    assert_same_state(resumed.model.state_dict(), expected_model)
    assert_same_state(resumed.optimizer.state_dict(), expected_optimizer)
    assert_same_state(resumed.scheduler.state_dict(), expected_scheduler)
    assert_same_state((torch.rand(4), random.random(), np.random.random()), expected_rng)
    assert resumed.stats.current_epoch == 2
    assert resumed.stats.current_step == continuous.stats.current_step == 21
    assert resumed.stats.optimizer_updates == continuous.stats.optimizer_updates == 9
    assert resumed.stats.losses == continuous.stats.losses
    assert resumed.stats.learning_rates == continuous.stats.learning_rates
    assert len(resumed.updates) == 6  # Only the two remaining epochs ran.


@pytest.mark.parametrize("damage", ["missing_manifest", "corrupt_weights", "changed_config"])
def test_accelerate_rejects_unverified_resume_before_loading(tmp_path, damage):
    if not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real checkpoint validation")
    trainer = stochastic_trainer(tmp_path / "source", 1)
    trainer.fit()
    checkpoint = tmp_path / "candidate"
    shutil.copytree(tmp_path / "source" / "checkpoints" / "final", checkpoint)
    if damage == "missing_manifest":
        (checkpoint / "trainer-manifest.json").unlink()
    elif damage == "corrupt_weights":
        with (checkpoint / "model.safetensors").open("ab") as handle:
            handle.write(b"corrupt")
    resumed = stochastic_trainer(tmp_path / "destination", 2, resume_from=checkpoint)
    if damage == "changed_config":
        resumed.config.accumulation_steps = 2
    initial = copy.deepcopy(resumed.model.state_dict())
    files_before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    with pytest.raises(ValueError, match="manifest|integrity|contract"):
        resumed.fit()
    assert_same_state(resumed.model.state_dict(), initial)
    assert resumed.updates == []
    assert {p.name: p.read_bytes() for p in checkpoint.iterdir()} == files_before


@pytest.mark.parametrize("stop_after", [2, 9])
@pytest.mark.parametrize("use_accelerate", [False, True], ids=["legacy", "accelerate"])
def test_interrupt_does_not_publish_partial_epoch_as_resumable(tmp_path, stop_after, use_accelerate):
    if use_accelerate and not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real checkpoint boundaries")

    class InterruptTrainer(LinearTrainer):
        def _log_metrics(self, metrics, step_type="train"):
            if self.stats.current_step == stop_after:
                BaseTrainer.TERMINATE_TRAINING = True

    trainer = InterruptTrainer(
        config(tmp_path, accumulation=3, epochs=3),
        train_loader=DataLoader(dataset(13), batch_size=2),
        device=torch.device("cpu"), use_accelerate=use_accelerate, weight_key="loss_weight",
    )
    trainer.fit()
    assert trainer.stats.current_step == stop_after
    manifests = list((tmp_path / "checkpoints").glob("*/trainer-manifest.json"))
    assert len(manifests) == (1 if use_accelerate and stop_after == 9 else 0)
    if not use_accelerate:
        checkpoints = list((tmp_path / "checkpoints").glob("checkpoint_epoch_*.pt"))
        assert len(checkpoints) == (0 if stop_after == 2 else 1)
        if checkpoints:
            saved = torch.load(checkpoints[0], weights_only=True)
            assert saved["epoch"] == 0
            assert saved["step"] == 7
    if manifests:
        saved = json.loads(manifests[0].read_text())
        assert saved["completed_epoch"] == 0
        assert saved["current_step"] == 7
    assert not (tmp_path / "checkpoints" / "final").exists()


@pytest.mark.parametrize("use_accelerate", [False, True], ids=["legacy", "accelerate"])
def test_empty_loader_is_not_a_successful_epoch(tmp_path, use_accelerate):
    if use_accelerate and not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real empty-loader validation")
    trainer = LinearTrainer(
        config(tmp_path), train_loader=DataLoader(dataset(0), batch_size=2),
        device=torch.device("cpu"), use_accelerate=use_accelerate,
    )
    with pytest.raises(RuntimeError, match="Train loader is empty"):
        trainer.fit()
    assert not list((tmp_path / "checkpoints").iterdir())


@pytest.mark.parametrize("amp_dtype,enabled", [("fp16", True), ("bf16", False)])
def test_scaler_uses_supported_constructor_without_running_cuda(tmp_path, monkeypatch, amp_dtype, enabled):
    import src.training.base_trainer as module

    trainer = LinearTrainer(config(tmp_path), device=torch.device("cpu"), use_accelerate=False)
    trainer.config.use_amp = True
    trainer.config.amp_dtype = amp_dtype
    trainer.device = torch.device("cuda")  # Device descriptor only; no allocation or CUDA calls.
    calls = []
    marker = object()

    def record_scaler(*args, **kwargs):
        calls.append((args, kwargs))
        return marker

    monkeypatch.setattr(module, "GradScaler", record_scaler)
    assert trainer.build_scaler() is marker
    assert calls == [(("cuda",), {"enabled": enabled})]


def test_interrupted_resume_preserves_previous_completed_final(tmp_path):
    if not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real checkpoint boundaries")

    class InterruptTrainer(LinearTrainer):
        stop_after = None

        def _log_metrics(self, metrics, step_type="train"):
            if self.stats.current_step == self.stop_after:
                BaseTrainer.TERMINATE_TRAINING = True

    def trainer(epochs, resume=None):
        settings = config(tmp_path, accumulation=3, epochs=epochs)
        settings.resume_from = str(resume) if resume else None
        return InterruptTrainer(
            settings, train_loader=DataLoader(dataset(13), batch_size=2),
            device=torch.device("cpu"), use_accelerate=True, weight_key="loss_weight",
        )

    first = trainer(1)
    first.fit()
    directory = tmp_path / "checkpoints"
    before = {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    resumed = trainer(3, directory / "final")
    resumed.stop_after = 9
    resumed.fit()
    assert resumed.stats.current_step == 9
    assert {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("fault", ["optimizer", "manifest", "publish"])
def test_accelerate_final_rewrite_keeps_old_state_and_allows_retry(tmp_path, monkeypatch, fault):
    if not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real checkpoint boundaries")

    import accelerate.checkpointing as checkpointing

    first = stochastic_trainer(tmp_path, 1)
    first.fit()
    manager = first.checkpoint_manager
    final = manager.save_dir / "final"
    contract = first._resume_contract()
    previous = {p.name: p.read_bytes() for p in final.iterdir()}

    resumed = stochastic_trainer(tmp_path, 2, resume_from=final)
    save = checkpointing.save
    write_text = Path.write_text
    rename = Path.rename

    def fail_optimizer(state, path, **kwargs):
        if path.name == "optimizer.bin" and not path.parent.name.startswith("epoch_"):
            path.write_bytes(b"partial")
            raise OSError("interrupted optimizer")
        return save(state, path, **kwargs)

    def fail_manifest(path, *args, **kwargs):
        if path.name == ".trainer-manifest.tmp" and not path.parent.name.startswith("epoch_"):
            raise OSError("interrupted manifest")
        return write_text(path, *args, **kwargs)

    def fail_publish(path, target):
        if target.name.startswith("final"):
            raise OSError("interrupted publish")
        return rename(path, target)

    with monkeypatch.context() as patch:
        if fault == "optimizer":
            patch.setattr(checkpointing, "save", fail_optimizer)
        elif fault == "manifest":
            patch.setattr(Path, "write_text", fail_manifest)
        else:
            patch.setattr(Path, "rename", fail_publish)
        with pytest.raises(OSError, match=f"interrupted {fault}"):
            resumed.fit()

    assert {p.name: p.read_bytes() for p in final.iterdir()} == previous
    assert manager.validate_accelerate(final, contract)["current_step"] == 7
    epoch = manager.save_dir / "epoch_1_step_14"
    assert Path(manager.find_latest_accelerate(contract)) == epoch
    assert set(manager.save_dir.iterdir()) == {manager.save_dir / "epoch_0_step_7", epoch, final}

    retry = manager.save_accelerate(resumed.accelerator, "final", contract, resumed.stats)
    assert retry.parent == manager.save_dir and retry != final
    assert manager.validate_accelerate(retry, contract)["current_step"] == 14
    assert {p.name: p.read_bytes() for p in final.iterdir()} == previous
    assert Path(manager.find_latest_accelerate(contract)) == epoch
    reopened = stochastic_trainer(tmp_path / "reopen", 2, resume_from=retry)
    reopened.fit()
    assert not reopened.updates
    assert_same_state(reopened.model.state_dict(), resumed.model.state_dict())
    assert_same_state(reopened.optimizer.state_dict(), resumed.optimizer.state_dict())
    assert_same_state(reopened.scheduler.state_dict(), resumed.scheduler.state_dict())


def test_accelerate_failed_initial_final_does_not_block_retry(tmp_path, monkeypatch):
    if not ACCELERATE_AVAILABLE:
        pytest.skip("install accelerate to exercise real checkpoint boundaries")

    trainer = stochastic_trainer(tmp_path, 1)
    manager = trainer.checkpoint_manager
    save = trainer.accelerator.save_state

    def lose_optimizer(path):
        actual = save(path)
        if not Path(path).name.startswith("epoch_"):
            (Path(path) / "optimizer.bin").unlink()
        return actual

    with monkeypatch.context() as patch:
        patch.setattr(trainer.accelerator, "save_state", lose_optimizer)
        with pytest.raises(ValueError, match="missing required training state"):
            trainer.fit()
    contract = trainer._resume_contract()
    epoch = manager.save_dir / "epoch_0_step_7"
    assert set(manager.save_dir.iterdir()) == {epoch}
    assert Path(manager.find_latest_accelerate(contract)) == epoch

    final = manager.save_accelerate(trainer.accelerator, "final", contract, trainer.stats)
    assert final == manager.save_dir / "final"
    assert manager.validate_accelerate(final, contract)["current_step"] == 7

"""Numerical checkpoint integrity on real tiny CPU optimizers/scalers."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from inkcat import colab_runner as runner
from inkcat import model as model_module
from inkcat.config import ModelSpec
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer

SPEC = ModelSpec("optimizer-checkpoint-tiny", 32, 8, 1, 2, 1, 16, 32, True, False)


def _trainer(kind="adamw", *, amsgrad=False, dtype=torch.float32):
    model = torch.nn.Linear(3, 2).to(dtype)
    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=.01, amsgrad=amsgrad)
        if kind == "adamw" else torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    )
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer=kind, use_amp=False)
    return T4Trainer(config, model, optimizer=optimizer)


def _populate(trainer):
    for p in trainer.model.parameters():
        p.grad = torch.ones_like(p)
    trainer.optimizer.step()
    trainer.optimizer.zero_grad(set_to_none=True)


def _assert_same_model(trainer, before):
    assert all(torch.equal(t, before[k]) for k, t in trainer.model.state_dict().items())
    assert not trainer.optimizer.state
    assert not trainer._checkpoint_restore_failed


@pytest.mark.parametrize("corrupt", [
    "nan_first", "inf_second", "negative_second", "missing", "fractional_step",
    "nan_step", "negative_step", "bool_step", "saturated_float_step", "wrapped_integer_step",
    "integer_moment", "overflow_cast",
    "missing_amsgrad", "bad_betas", "bad_eps", "bad_decay", "bad_lr",
])
def test_adamw_rejects_semantically_corrupt_state_before_live_mutation(tmp_path, corrupt):
    original = _trainer(amsgrad=True)
    _populate(original)
    path = original.save_checkpoint(tmp_path / "adamw.pt")
    payload = torch.load(path, weights_only=True)
    saved = payload["optimizer_state_dict"]
    state = next(iter(saved["state"].values()))
    group = saved["param_groups"][0]
    if corrupt == "nan_first":
        state["exp_avg"].fill_(float("nan"))
    elif corrupt == "inf_second":
        state["exp_avg_sq"].fill_(float("inf"))
    elif corrupt == "negative_second":
        state["exp_avg_sq"].fill_(-.5)
    elif corrupt == "missing":
        state.pop("exp_avg")
    elif corrupt == "fractional_step":
        state["step"] = torch.tensor(1.5)
    elif corrupt == "nan_step":
        state["step"] = torch.tensor(float("nan"))
    elif corrupt == "negative_step":
        state["step"] = torch.tensor(-1.)
    elif corrupt == "bool_step":
        state["step"] = torch.tensor(True)
    elif corrupt == "saturated_float_step":
        state["step"] = torch.tensor(2**24, dtype=torch.float32)
    elif corrupt == "wrapped_integer_step":
        state["step"] = torch.tensor(255, dtype=torch.uint8)
    elif corrupt == "integer_moment":
        state["exp_avg"] = state["exp_avg"].to(torch.int64)
    elif corrupt == "overflow_cast":
        state["exp_avg"] = torch.full_like(state["exp_avg"], 1e100, dtype=torch.float64)
    elif corrupt == "missing_amsgrad":
        state.pop("max_exp_avg_sq")
    elif corrupt == "bad_betas":
        group["betas"] = (.9, 1.)
    elif corrupt == "bad_eps":
        group["eps"] = float("nan")
    elif corrupt == "bad_decay":
        group["weight_decay"] = -1.
    else:
        group["lr"] = float("inf")
    torch.save(payload, path)
    target = _trainer(amsgrad=True)
    before = deepcopy(target.model.state_dict())
    with pytest.raises(ValueError, match="optimizer|AdamW"):
        target.load_checkpoint(path)
    _assert_same_model(target, before)


@pytest.mark.parametrize("corrupt", ["momentum_nan", "momentum_dtype", "negative_momentum", "bad_nesterov"])
def test_sgd_invalid_state_is_not_applied(tmp_path, corrupt):
    original = _trainer("sgd")
    _populate(original)
    path = original.save_checkpoint(tmp_path / "sgd.pt")
    payload = torch.load(path, weights_only=True)
    saved = payload["optimizer_state_dict"]
    state = next(iter(saved["state"].values()))
    group = saved["param_groups"][0]
    if corrupt == "momentum_nan":
        state["momentum_buffer"].fill_(float("nan"))
    elif corrupt == "momentum_dtype":
        state["momentum_buffer"] = state["momentum_buffer"].to(torch.int64)
    elif corrupt == "negative_momentum":
        group["momentum"] = -1.
    else:
        group.update(nesterov=True, dampening=.1)
    torch.save(payload, path)
    target = _trainer("sgd")
    before = deepcopy(target.model.state_dict())
    with pytest.raises(ValueError, match="optimizer|SGD"):
        target.load_checkpoint(path)
    _assert_same_model(target, before)


@pytest.mark.parametrize("corrupt", [
    ("scale", 0.), ("scale", float("nan")), ("scale", 1e-100),
    ("scale", 1 / torch.finfo(torch.float32).max), ("growth_factor", 1.),
    ("backoff_factor", -1.), ("growth_interval", 0), ("_growth_tracker", -1),
    ("_growth_tracker", True), ("growth_interval", 2 ** 31), ("scale", None),
])
def test_grad_scaler_checkpoint_invalid_state_rejected_before_mutation(tmp_path, corrupt):
    original = _trainer()
    original.scaler = torch.amp.GradScaler("cpu", init_scale=8.)
    path = original.save_checkpoint(tmp_path / "amp.pt")
    payload = torch.load(path, weights_only=True)
    key, value = corrupt
    if value is None:
        payload["scaler_state_dict"].pop(key)
    else:
        payload["scaler_state_dict"][key] = value
    torch.save(payload, path)
    target = _trainer()
    target.scaler = torch.amp.GradScaler("cpu", init_scale=16.)
    before = deepcopy(target.model.state_dict())
    original_scaler = target.scaler
    with pytest.raises(ValueError, match="scaler"):
        target.load_checkpoint(path)
    _assert_same_model(target, before)
    assert target.scaler is original_scaler and target.scaler.get_scale() == 16.


@pytest.mark.parametrize("kind", ["adamw", "adafactor", "sgd", "scaler", "weights"])
def test_corrupt_runner_checkpoint_refuses_before_model_allocation(tmp_path, monkeypatch, kind):
    train_bin = tmp_path / "train.bin"
    train_bin.write_bytes(b"".join(i.to_bytes(2, "little") for i in [4, 5] * 8))
    ckpts, status = tmp_path / "ckpts", tmp_path / "status.json"
    optimizer = "adamw" if kind in ("scaler", "weights") else kind
    kwargs = dict(optimizer=optimizer, train_bin=train_bin, checkpoint_dir=ckpts,
                  status_file=status, micro_batch=1, grad_accum=1, seq_len=4,
                  val_windows=0, device="cpu", eval_every_steps=0, seed=7)
    result = runner.run_pretrain(SPEC, max_steps=1, **kwargs)
    path = Path(result["latest_checkpoint"])
    before = status.read_bytes()
    payload = torch.load(path, weights_only=True)
    saved = payload["optimizer_state_dict"]
    if kind == "adamw":
        next(iter(saved["state"].values()))["exp_avg"].fill_(float("nan"))
    elif kind == "adafactor":
        state = next(iter(saved["state"].values()))
        state[next(k for k in state if k != "step")].fill_(-1.)
    elif kind == "sgd":
        saved["param_groups"][0]["momentum"] = -1
    elif kind == "scaler":
        payload["scaler_state_dict"] = torch.amp.GradScaler("cpu").state_dict()
        payload["scaler_state_dict"]["scale"] = -1
    else:
        next(iter(payload["model_state_dict"].values())).fill_(float("nan"))
    torch.save(payload, path)
    monkeypatch.setattr(model_module, "InkcatForCausalLM",
                        lambda *a, **k: pytest.fail("corrupt checkpoint reached model allocation"))
    with pytest.raises(ValueError, match="optimizer|Adafactor|scaler|weight"):
        runner.run_pretrain(SPEC, max_steps=2, **kwargs)
    assert status.read_bytes() == before
    assert list(ckpts.glob("*.pt")) == [path]


@pytest.mark.parametrize("kind", ["adamw", "sgd", "adafactor", "scaler", "weights"])
def test_invalid_live_state_cannot_replace_last_good_checkpoint(tmp_path, kind):
    if kind in ("adafactor", "weights"):
        trainer = T4Trainer(T4TrainConfig(SPEC.name, model_spec=SPEC, optimizer="adafactor", use_amp=False),
                            model_module.InkcatForCausalLM(SPEC))
    else:
        trainer = _trainer("sgd" if kind == "sgd" else "adamw")
    _populate(trainer)
    if kind == "scaler":
        trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.)
    path = trainer.save_checkpoint(tmp_path / "latest.pt")
    before = path.read_bytes()
    if kind == "scaler":
        invalid = trainer.scaler.state_dict()
        invalid["scale"] = 0
        trainer.scaler.load_state_dict(invalid)
    elif kind == "weights":
        with torch.no_grad():
            next(trainer.model.parameters()).fill_(float("nan"))
    else:
        state = next(iter(trainer.optimizer.state.values()))
        key = next(k for k in state if k != "step")
        state[key].fill_(float("nan"))
    with pytest.raises(ValueError, match="optimizer|Adafactor|scaler|weight"):
        trainer.save_checkpoint(path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("kind", ["adamw", "sgd"])
def test_valid_legacy_optimizer_state_continues_exact_next_update(tmp_path, kind):
    original = _trainer(kind, amsgrad=True)
    _populate(original)
    path = original.save_checkpoint(tmp_path / "legacy.pt")
    payload = torch.load(path, weights_only=True)
    payload["config"].pop("optimizer_impl")
    payload.pop("optimizer_param_names")
    for group in payload["optimizer_state_dict"]["param_groups"]:
        for field in ("foreach", "fused", "capturable", "maximize", "differentiable", "decoupled_weight_decay"):
            group.pop(field, None)
    if kind == "adamw":
        for state in payload["optimizer_state_dict"]["state"].values():
            state["step"] = int(state["step"].item())
    torch.save(payload, path)
    target = _trainer(kind, amsgrad=True)
    with pytest.warns(RuntimeWarning, match="parameter-name"):
        target.load_checkpoint(path)
    _populate(original)
    _populate(target)
    assert all(torch.equal(a, b) for a, b in zip(original.model.parameters(), target.model.parameters()))

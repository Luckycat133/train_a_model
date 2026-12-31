"""Real CPU optimizer math, state, temporary allocations, and identity contracts."""
from __future__ import annotations

import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from inkcat import kernels
from inkcat.config import ModelSpec, estimate_parameter_count, estimate_training_memory_gb
from inkcat.model import InkcatForCausalLM
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(2, 3), (3,)])
def test_adafactor_resume_preserves_fp32_moments_and_next_update(dtype, shape):
    p = torch.nn.Parameter(torch.ones(shape, dtype=dtype))
    optimizer = kernels.MemoryEfficientAdafactor([p], lr=.01, weight_decay=.03)
    p.grad = torch.full_like(p, 1e-4)
    optimizer.step()
    state_dict = deepcopy(optimizer.state_dict())
    q = torch.nn.Parameter(p.detach().clone())
    resumed = kernels.MemoryEfficientAdafactor([q])
    resumed.load_state_dict(state_dict)
    for key, value in optimizer.state[p].items():
        actual = resumed.state[q][key]
        if torch.is_tensor(value):
            assert actual.dtype == torch.float32
            assert torch.equal(actual, value)
            assert actual.data_ptr() != state_dict["state"][0][key].data_ptr()
        else:
            assert actual == value
    p.grad = torch.linspace(-.002, .003, p.numel()).reshape(shape).to(dtype)
    q.grad = p.grad.clone()
    optimizer.step()
    resumed.step()
    assert torch.equal(p, q)
    for key, value in optimizer.state[p].items():
        if torch.is_tensor(value):
            assert torch.equal(value, resumed.state[q][key])
        else:
            assert value == resumed.state[q][key]


@pytest.mark.parametrize("shape", [(2, 3), (3,)])
def test_adafactor_tiny_gradient_square_underflow_is_not_amplified(shape):
    p = torch.nn.Parameter(torch.zeros(shape))
    p.grad = torch.full_like(p, 1e-23)
    optimizer = kernels.MemoryEfficientAdafactor([p], lr=.001, weight_decay=0)
    optimizer.step()
    # A second-moment floor of 1e-30 gives 1e-23 / sqrt(1e-30).
    assert torch.allclose(p, torch.full_like(p, -1e-11), atol=1e-14, rtol=1e-5)
    assert torch.isfinite(p).all()


@pytest.mark.parametrize("shape", [(5, 7), (5,), (2, 3, 4), ()])
def test_adafactor_ordinary_updates_match_previous_factored_reference(shape):
    generator = torch.Generator().manual_seed(73)
    p = torch.nn.Parameter(torch.randn(shape, generator=generator))
    reference = p.detach().clone()
    optimizer = kernels.MemoryEfficientAdafactor([p], lr=.013, weight_decay=.09)
    if len(shape) == 2:
        row = torch.zeros(shape[0]); col = torch.zeros(shape[1])
    else:
        moment = torch.zeros(shape)
    for step in range(1, 6):
        grad = torch.randn(shape, generator=generator) * .2
        p.grad = grad.clone()
        squared = grad.square()
        weight = step ** -.8
        if len(shape) == 2:
            row.lerp_(squared.mean(1), weight)
            col.lerp_(squared.mean(0), weight)
            update = grad * (row / row.mean().clamp_min(1e-30)).clamp_min(1e-30).rsqrt()[:, None] * col.clamp_min(1e-30).rsqrt()[None, :]
        else:
            moment.lerp_(squared, weight)
            update = grad / (moment.sqrt() + 1e-30)
        reference.add_(update + .09 * reference, alpha=-.013)
        optimizer.step()
        assert torch.equal(p.grad, grad)
        torch.testing.assert_close(p, reference, rtol=2e-6, atol=2e-7)
        if len(shape) == 2:
            torch.testing.assert_close(optimizer.state[p]["row"], row, rtol=0, atol=0)
            torch.testing.assert_close(optimizer.state[p]["col"], col, rtol=0, atol=0)
        else:
            torch.testing.assert_close(optimizer.state[p]["exp_avg_sq"], moment, rtol=0, atol=0)


def test_adafactor_matrix_workspace_does_not_allocate_multiple_full_matrices():
    p = torch.nn.Parameter(torch.rand(128, 256))
    p.grad = torch.rand_like(p)
    optimizer = kernels.MemoryEfficientAdafactor([p], lr=.001, weight_decay=.1)
    optimizer.step()  # initialize persistent row/column state before measurement
    matrix_bytes = p.numel() * p.element_size()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        optimizer.step()
    full_allocations = [event for event in profile.events() if event.self_cpu_memory_usage >= matrix_bytes]
    assert sum(event.self_cpu_memory_usage for event in full_allocations) <= matrix_bytes, [
        (event.name, event.self_cpu_memory_usage) for event in full_allocations
    ]


@pytest.mark.parametrize("kwargs", [{"lr": -1}, {"lr": float("nan")}, {"weight_decay": -1},
                                      {"eps": 0}, {"eps": 1e-100}, {"beta2_decay": .1}, {"beta2_decay": float("inf")}])
def test_adafactor_rejects_invalid_hyperparameters(kwargs):
    p = torch.nn.Parameter(torch.ones(3))
    with pytest.raises(ValueError):
        kernels.MemoryEfficientAdafactor([p], **kwargs)


def test_adafactor_validates_all_group_settings_before_first_update():
    p = torch.nn.Parameter(torch.ones(2))
    q = torch.nn.Parameter(torch.ones(3))
    optimizer = kernels.MemoryEfficientAdafactor([{"params": [p]}, {"params": [q]}])
    p.grad = torch.ones_like(p); q.grad = torch.ones_like(q)
    optimizer.param_groups[1]["lr"] = float("nan")
    with pytest.raises(ValueError, match="lr"):
        optimizer.step()
    assert torch.equal(p, torch.ones_like(p)) and torch.equal(q, torch.ones_like(q))
    assert not optimizer.state


@pytest.mark.parametrize("corruption", ["missing", "shape", "negative", "nan", "step", "unknown_id", "group"])
def test_adafactor_rejects_invalid_saved_state_before_replacing_existing_state(corruption):
    p = torch.nn.Parameter(torch.ones(2, 3)); p.grad = torch.ones_like(p)
    optimizer = kernels.MemoryEfficientAdafactor([p]); optimizer.step()
    original = deepcopy(optimizer.state_dict())
    damaged = deepcopy(original)
    state = damaged["state"][0]
    if corruption == "missing":
        state.pop("row")
    elif corruption == "shape":
        state["row"] = torch.ones(3)
    elif corruption == "negative":
        state["row"][0] = -1
    elif corruption == "nan":
        state["col"][0] = float("nan")
    elif corruption == "step":
        state["step"] = 1.5
    elif corruption == "unknown_id":
        damaged["state"][9] = {}
    else:
        damaged["param_groups"][0]["eps"] = 0
    with pytest.raises(ValueError):
        optimizer.load_state_dict(damaged)
    after = optimizer.state_dict()
    assert after["param_groups"] == original["param_groups"]
    for key, value in original["state"][0].items():
        if torch.is_tensor(value):
            assert torch.equal(after["state"][0][key], value)
        else:
            assert after["state"][0][key] == value


def test_optimizer_selection_rejects_typo_and_reports_dependency_fallback(monkeypatch):
    model = torch.nn.Linear(2, 3)
    with pytest.raises(ValueError, match="optimizer"):
        kernels.build_t4_optimizer(model, optimizer_name="adamww")
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    with pytest.warns(RuntimeWarning, match="Adafactor"):
        optimizer = kernels.build_t4_optimizer(model, optimizer_name="adamw8bit", is_cuda=True)
    assert isinstance(optimizer, kernels.MemoryEfficientAdafactor)
    groups = optimizer.param_groups
    assert groups[0]["params"][0] is model.weight and groups[0]["weight_decay"] == .1
    assert groups[1]["params"][0] is model.bias and groups[1]["weight_decay"] == 0


def test_optimizer_constructor_fault_is_not_mislabeled_as_missing_dependency(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("injected optimizer allocation failure")
    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace(optim=SimpleNamespace(AdamW8bit=fail)))
    with pytest.raises(RuntimeError, match="allocation failure"):
        kernels.build_t4_optimizer(torch.nn.Linear(2, 3), optimizer_name="adamw8bit", is_cuda=True)


def test_checkpoint_binds_optimizer_order_even_for_same_shape_parameters(tmp_path):
    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.ones(2))
            self.second = torch.nn.Parameter(torch.ones(2) * 2)
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="adafactor")
    old = Pair()
    old_optimizer = kernels.MemoryEfficientAdafactor(old.parameters())
    old.first.grad = torch.ones(2); old.second.grad = torch.ones(2) * 2
    old_optimizer.step()
    path = T4Trainer(config, old, optimizer=old_optimizer).save_checkpoint(tmp_path / "step.pt")
    new = Pair()
    new_optimizer = kernels.MemoryEfficientAdafactor([new.second, new.first])
    trainer = T4Trainer(config, new, optimizer=new_optimizer)
    original = deepcopy(new.state_dict())
    with pytest.raises(ValueError, match="optimizer parameter.*order"):
        trainer.load_checkpoint(path)
    assert not new_optimizer.state
    assert all(torch.equal(value, original[key]) for key, value in new.state_dict().items())


@pytest.mark.parametrize("name", ["adamw", "adafactor", "sgd"])
def test_planned_persistent_memory_matches_real_tiny_fp32_training_state(name):
    spec = ModelSpec("tiny", 41, 16, 2, 4, 2, 32, 64, True, False)
    model = InkcatForCausalLM(spec)
    model(torch.tensor([[1, 2, 3]]), labels=torch.tensor([[1, 2, 3]]))[0].backward()
    optimizer = kernels.build_t4_optimizer(model, optimizer_name=name)
    optimizer.step()
    report = estimate_training_memory_gb(spec, "colab-t4-16g", precision="fp16", optimizer=name, seq_len=3)
    actual = [
        sum(p.numel() * p.element_size() for p in model.parameters()),
        sum(p.grad.numel() * p.grad.element_size() for p in model.parameters()),
        sum(v.numel() * v.element_size() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v)),
    ]
    assert estimate_parameter_count(spec) == sum(p.numel() for p in model.parameters())
    for key, expected in zip(("weights_gb", "grads_gb", "optimizer_gb"), actual):
        assert report[key] * 1024 ** 3 == expected


def test_benchmark_reports_actual_optimizer_instead_of_only_requested_name():
    from inkcat.colab_runner import run_benchmark_entries
    spec = ModelSpec("tiny", 41, 16, 1, 4, 2, 32, 64, True, False)
    with pytest.warns(RuntimeWarning, match="Adafactor"):
        report = run_benchmark_entries([{ "spec": spec, "optimizer": "adamw8bit", "seq_len": 3, "micro_batch": 1}],
                                       steps=1, grad_accum=1, device="cpu")
    result = report["results"][0]
    assert result["finite"] and result["optimizer"] == "adamw8bit"
    assert result["optimizer_impl"] == "MemoryEfficientAdafactor"


def test_legacy_adafactor_checkpoint_without_names_still_restores(tmp_path):
    model = torch.nn.Linear(2, 3)
    optimizer = kernels.MemoryEfficientAdafactor(model.parameters())
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="adafactor")
    path = T4Trainer(config, model, optimizer=optimizer).save_checkpoint(tmp_path / "legacy.pt")
    payload = torch.load(path, weights_only=True)
    payload.pop("optimizer_param_names")
    torch.save(payload, path)
    restored = torch.nn.Linear(2, 3)
    restored_optimizer = kernels.MemoryEfficientAdafactor(restored.parameters())
    trainer = T4Trainer(config, restored, optimizer=restored_optimizer)
    with pytest.warns(RuntimeWarning, match="legacy checkpoint.*parameter-name"):
        trainer.load_checkpoint(path)
    for (name, p), (new_name, q) in zip(model.named_parameters(), restored.named_parameters()):
        assert name == new_name and torch.equal(p, q)
        for key, value in optimizer.state[p].items():
            if torch.is_tensor(value):
                assert torch.equal(restored_optimizer.state[q][key], value)
            else:
                assert restored_optimizer.state[q][key] == value


def test_corrupt_adafactor_checkpoint_moments_rejected_before_model_mutation(tmp_path):
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="adafactor")
    model = torch.nn.Linear(2, 3)
    optimizer = kernels.MemoryEfficientAdafactor(model.parameters())
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    path = T4Trainer(config, model, optimizer=optimizer).save_checkpoint(tmp_path / "corrupt.pt")
    payload = torch.load(path, weights_only=True)
    payload["optimizer_state_dict"]["state"][0]["row"][0] = float("nan")
    torch.save(payload, path)
    restored = torch.nn.Linear(2, 3)
    restored_optimizer = kernels.MemoryEfficientAdafactor(restored.parameters())
    trainer = T4Trainer(config, restored, optimizer=restored_optimizer)
    before = deepcopy(restored.state_dict())
    with pytest.raises(ValueError, match="finite and non-negative"):
        trainer.load_checkpoint(path)
    assert not restored_optimizer.state
    assert all(torch.equal(value, before[key]) for key, value in restored.state_dict().items())


def test_adafactor_load_post_hook_observes_fp32_state_not_half_cast():
    p = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.float16))
    optimizer = kernels.MemoryEfficientAdafactor([p])
    p.grad = torch.full_like(p, 1e-4)
    optimizer.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = kernels.MemoryEfficientAdafactor([q])
    seen = []
    handle = resumed.register_load_state_dict_post_hook(lambda opt: seen.append(opt.state[q]["row"].clone()))
    try:
        resumed.load_state_dict(optimizer.state_dict())
    finally:
        handle.remove()
    assert len(seen) == 1 and seen[0].dtype == torch.float32
    assert torch.equal(seen[0], optimizer.state[p]["row"])


def test_fused_adamw_fallback_is_visible(monkeypatch):
    original = torch.optim.AdamW
    def optimizer(*args, **kwargs):
        if kwargs["fused"]:
            raise TypeError("fused unsupported")
        return original(*args, **kwargs)
    monkeypatch.setattr(torch.optim, "AdamW", optimizer)
    with pytest.warns(RuntimeWarning, match="unfused AdamW"):
        actual = kernels.build_t4_optimizer(torch.nn.Linear(2, 3), optimizer_name="adamw", is_cuda=True)
    assert isinstance(actual, original)
    assert all(group["fused"] is False for group in actual.param_groups)


def test_adafactor_pre_hook_can_adapt_state_without_losing_fp32_precision():
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.float16))
    optimizer = kernels.MemoryEfficientAdafactor([p])
    p.grad = torch.full_like(p, 1e-4)
    optimizer.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = kernels.MemoryEfficientAdafactor([q])
    expected = optimizer.state[p]["exp_avg_sq"] * 3
    def adapt(_optimizer, state_dict):
        adapted = deepcopy(state_dict)
        adapted["state"][0]["exp_avg_sq"].mul_(3)
        adapted["param_groups"][0]["lr"] = .025
        return adapted
    handle = resumed.register_load_state_dict_pre_hook(adapt)
    try:
        resumed.load_state_dict(optimizer.state_dict())
    finally:
        handle.remove()
    assert resumed.param_groups[0]["lr"] == .025
    assert resumed.state[q]["exp_avg_sq"].dtype == torch.float32
    assert torch.equal(resumed.state[q]["exp_avg_sq"], expected)


def test_legacy_adamw8bit_checkpoint_cannot_switch_optimizer_implementation(tmp_path):
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="adamw8bit")
    old = torch.nn.Linear(2, 3)
    old_optimizer = torch.optim.AdamW(old.parameters())
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    old_optimizer.step()
    path = T4Trainer(config, old, optimizer=old_optimizer).save_checkpoint(tmp_path / "old.pt")
    payload = torch.load(path, weights_only=True)
    payload["config"].pop("optimizer_impl")
    torch.save(payload, path)
    current = torch.nn.Linear(2, 3)
    actual = kernels.MemoryEfficientAdafactor(current.parameters())
    before = deepcopy(current.state_dict())
    with pytest.raises(ValueError, match="implementation cannot be verified"):
        T4Trainer(config, current, optimizer=actual).load_checkpoint(path)
    assert not actual.state
    assert all(torch.equal(value, before[key]) for key, value in current.state_dict().items())

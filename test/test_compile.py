"""Offline CPU contracts for inherited nn.Module.compile and trainer wiring.

A counted backend executes the captured FX graph eagerly: these tests verify
capture, outputs and autograd, not Inductor kernels or GPU performance.
API: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.compile
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.model import SimpleTransformer
from src.training.base_trainer import BaseTrainer, TrainingConfig


@pytest.fixture(autouse=True)
def isolated_compile_state():
    # Dynamo caches code objects across model instances; isolate each contract.
    torch.compiler.reset()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261129)
        yield
    torch.compiler.reset()


def small_model(mode="modern"):
    return SimpleTransformer(
        vocab_size=32,
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        max_len=16,
        mode=mode,
        use_checkpoint=False,
        use_sliding_window=False,
    ).cpu()


class CountingEagerBackend:
    """Return the real FX callable and record capture/execution, without codegen."""

    def __init__(self):
        self.graphs = 0
        self.executions = 0

    def __call__(self, graph_module, example_inputs):
        self.graphs += 1

        def execute(*args):
            self.executions += 1
            return graph_module.forward(*args)

        return execute


def test_module_compile_is_in_place_and_preserves_optimizer_parameters():
    model = small_model()
    parameters = tuple(model.parameters())
    optimizer = torch.optim.SGD(parameters, lr=0.01)
    state_keys = tuple(model.state_dict())
    backend = CountingEagerBackend()

    assert model.compile(backend=backend, fullgraph=True) is None
    assert all(before is after for before, after in zip(parameters, model.parameters()))
    assert tuple(model.state_dict()) == state_keys
    assert all(before is after for before, after in zip(
        parameters, optimizer.param_groups[0]["params"]
    ))
    assert backend.graphs == 0  # Compilation is lazy until __call__.
    logits = model(torch.randint(0, 32, (2, 6)))
    assert logits.shape == (2, 6, 32)
    assert backend.graphs > 0
    assert backend.executions > 0


@pytest.mark.parametrize("mode", ["default", "reduce-overhead", "max-autotune"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_trainer_passes_compile_options_to_real_module(monkeypatch, mode, dynamic):
    model = small_model().eval()
    inputs = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        expected = model(inputs)
    calls = []
    real_compile = torch.compile

    def record_compile(function, **kwargs):
        calls.append(kwargs.copy())
        return real_compile(function, **kwargs)

    monkeypatch.setattr(torch, "compile", record_compile)
    config = TrainingConfig(
        compile_model=True, compile_mode=mode,
        compile_backend="eager", compile_dynamic=dynamic,
    )
    trainer = SimpleNamespace(model=model, config=config)
    BaseTrainer._apply_compile(trainer)

    assert calls == [{"mode": mode, "backend": "eager", "dynamic": dynamic}]
    assert trainer.model is model
    with torch.no_grad():
        torch.testing.assert_close(model(inputs), expected, rtol=1e-5, atol=1e-6)


def test_trainer_does_not_compile_when_disabled(monkeypatch):
    model = small_model()
    trainer = SimpleNamespace(model=model, config=TrainingConfig(compile_model=False))
    calls = []
    real_compile = torch.compile

    def record_compile(*args, **kwargs):
        calls.append(kwargs)
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(torch, "compile", record_compile)
    BaseTrainer._apply_compile(trainer)
    assert calls == []
    assert model(torch.randint(0, 32, (2, 6))).shape == (2, 6, 32)


@pytest.mark.parametrize("mode", ["modern", "legacy"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_compiled_outputs_match_same_weights_across_shapes(mode, dynamic):
    eager = small_model(mode).eval()
    compiled = small_model(mode).eval()
    compiled.load_state_dict(eager.state_dict())
    backend = CountingEagerBackend()
    compiled.compile(backend=backend, dynamic=dynamic, fullgraph=True)

    with torch.no_grad():
        for batch, length in [(2, 6), (1, 4), (3, 7)]:
            inputs = torch.randint(0, 32, (batch, length))
            expected = eager(inputs)
            actual = compiled(inputs)
            assert actual.shape == (batch, length, 32)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert backend.graphs > 0
    assert backend.executions == 3


@pytest.mark.parametrize("mode", ["modern", "legacy"])
def test_compiled_training_matches_gradients_and_optimizer_updates(mode):
    eager = small_model(mode).train()
    compiled = small_model(mode).train()
    compiled.load_state_dict(eager.state_dict())
    before = {name: parameter.detach().clone() for name, parameter in eager.named_parameters()}
    eager_optimizer = torch.optim.SGD(eager.parameters(), lr=0.01)
    compiled_optimizer = torch.optim.SGD(compiled.parameters(), lr=0.01)
    backend = CountingEagerBackend()
    compiled.compile(backend=backend, fullgraph=True)

    for _ in range(2):
        inputs = torch.randint(0, 32, (2, 6))
        losses = []
        # Modern attention has independent dropout even when residual dropout=0.
        # Replay the same CPU RNG state for an equivalent stochastic forward.
        rng_state = torch.get_rng_state()
        for model, optimizer in [(eager, eager_optimizer), (compiled, compiled_optimizer)]:
            optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(rng_state)
            logits = model(inputs)
            assert logits.requires_grad
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), inputs[:, 1:].reshape(-1))
            loss.backward()
            losses.append(loss.detach())
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-5, atol=1e-6)
        compiled_parameters = dict(compiled.named_parameters())
        for name, expected in eager.named_parameters():
            actual = compiled_parameters[name]
            assert expected.grad is not None, name
            assert actual.grad is not None, name
            assert torch.isfinite(actual.grad).all(), name
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-6)
        eager_optimizer.step()
        compiled_optimizer.step()
        for name, expected in eager.named_parameters():
            torch.testing.assert_close(compiled_parameters[name], expected, rtol=1e-5, atol=1e-6)

    assert any(not torch.equal(before[name], parameter) for name, parameter in eager.named_parameters())
    assert backend.graphs > 0
    assert backend.executions == 2

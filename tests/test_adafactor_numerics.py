"""Real FP32 moment- and destination-range contracts for Adafactor."""
from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from inkcat.kernels import MemoryEfficientAdafactor


@pytest.mark.parametrize("magnitude,sparse", [(1e19, False), (3e19, True)])
def test_finite_factored_means_survive_fp32_square_or_sum_overflow(magnitude, sparse):
    p = torch.nn.Parameter(torch.zeros(4, 4))
    grad = torch.zeros_like(p) if sparse else torch.full_like(p, magnitude)
    if sparse:
        grad[0, 0] = magnitude
    p.grad = grad.clone()
    opt = MemoryEfficientAdafactor([p], lr=.01, weight_decay=0)
    opt.step()
    squared = grad.double().square()
    row, col = squared.mean(1).float(), squared.mean(0).float()
    expected = grad.double() * (row.double().clamp_min(1e-30) / row.double().mean().clamp_min(1e-30)).clamp_min(1e-30).rsqrt()[:, None] * col.double().clamp_min(1e-30).rsqrt()[None, :]
    state = opt.state[p]
    assert state["step"] == 1
    assert torch.equal(state["row"], row) and torch.equal(state["col"], col)
    torch.testing.assert_close(p, (-.01 * expected).float(), rtol=2e-6, atol=1e-8)
    assert torch.equal(p.grad, grad)


def test_vector_weighted_moment_can_fit_even_when_raw_square_does_not():
    p = torch.nn.Parameter(torch.zeros(3))
    opt = MemoryEfficientAdafactor([p], lr=.01, weight_decay=0)
    opt.state[p].update(step=100, exp_avg_sq=torch.ones(3))
    p.grad = torch.full_like(p, 2e19)
    weight = 1 - (1 - 101 ** -.8)
    moment = torch.ones(3, dtype=torch.float64).lerp_(p.grad.double().square(), weight).float()
    expected = -.01 * p.grad.double() / (moment.double().sqrt() + 1e-30)
    opt.step()
    assert opt.state[p]["step"] == 101 and torch.equal(opt.state[p]["exp_avg_sq"], moment)
    torch.testing.assert_close(p, expected.float(), rtol=2e-6, atol=1e-7)


def test_restored_large_finite_row_moments_do_not_overflow_row_normalizer():
    p = torch.nn.Parameter(torch.zeros(4, 4))
    opt = MemoryEfficientAdafactor([p], lr=.01, weight_decay=0)
    opt.state[p].update(step=10, row=torch.full((4,), 1e38), col=torch.full((4,), 1e38))
    p.grad = torch.ones_like(p)
    opt.step()
    state = opt.state[p]
    expected = -.01 / state["col"].double().sqrt()[None, :]
    torch.testing.assert_close(p, expected.expand_as(p).float(), rtol=2e-6, atol=0)
    assert torch.isfinite(p).all() and p.count_nonzero() == p.numel()


@pytest.mark.parametrize("bad", ["nan", "inf", "unrepresentable_moment", "negative_state", "wrong_shape"])
def test_bad_later_parameter_is_refused_before_any_update(bad):
    p = torch.nn.Parameter(torch.ones(2)); q = torch.nn.Parameter(torch.ones(3))
    opt = MemoryEfficientAdafactor([{"params": [p]}, {"params": [q]}], weight_decay=0)
    p.grad = torch.ones_like(p); q.grad = torch.ones_like(q)
    if bad == "nan":
        q.grad[0] = float("nan")
    elif bad == "inf":
        q.grad[0] = float("inf")
    elif bad == "unrepresentable_moment":
        q.grad.fill_(3e19)
    elif bad == "negative_state":
        opt.state[q].update(exp_avg_sq=torch.tensor([1., -1., 1.]), step=4)
    else:
        opt.state[q].update(exp_avg_sq=torch.ones(2), step=4)
    before = deepcopy(opt.state_dict())
    with pytest.raises(ValueError, match="Adafactor"):
        opt.step()
    assert torch.equal(p, torch.ones_like(p)) and torch.equal(q, torch.ones_like(q))
    after = opt.state_dict()
    assert after["param_groups"] == before["param_groups"]
    assert set(after["state"]) == set(before["state"])
    for key, state in before["state"].items():
        for name, value in state.items():
            if torch.is_tensor(value):
                assert torch.equal(value, after["state"][key][name])
            else:
                assert value == after["state"][key][name]


def test_half_destination_overflow_rejected_before_earlier_parameter():
    p = torch.nn.Parameter(torch.ones(2))
    q = torch.nn.Parameter(torch.full((2,), 65504., dtype=torch.float16))
    opt = MemoryEfficientAdafactor([{"params": [p], "lr": .01}, {"params": [q], "lr": 1000.}],
                                   weight_decay=0)
    p.grad = torch.ones_like(p); q.grad = -torch.ones_like(q)
    with pytest.raises(ValueError, match="Adafactor.*finite.*range"):
        opt.step()
    assert torch.equal(p, torch.ones_like(p)) and torch.equal(q, torch.full_like(q, 65504.))
    assert not opt.state


def test_wide_decay_update_does_not_overflow_fp32_scratch_when_final_weight_fits():
    p = torch.nn.Parameter(torch.full((2,), 1e30))
    p.grad = torch.ones_like(p)
    opt = MemoryEfficientAdafactor([p], lr=1e-10, weight_decay=1e10)
    opt.step()
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p, torch.full_like(p, -1e-10), atol=1e-15, rtol=1e-5)


def test_unrepresentable_live_counter_rejected_before_mutating_state():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = MemoryEfficientAdafactor([p], lr=.01, weight_decay=0)
    old_step = 10**400
    opt.state[p].update(step=old_step, exp_avg_sq=torch.ones(2))
    p.grad = torch.ones_like(p)
    with pytest.raises(ValueError, match="Adafactor live step"):
        opt.step()
    assert opt.state[p]["step"] == old_step
    assert torch.equal(opt.state[p]["exp_avg_sq"], torch.ones(2))
    assert torch.equal(p, torch.zeros_like(p))


@pytest.mark.parametrize("name", ["lr", "weight_decay"])
def test_unrepresentable_fp32_scalar_options_are_rejected(name):
    p = torch.nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match=f"Adafactor {name}.*FP32"):
        MemoryEfficientAdafactor([p], **{name: 1e100})


def test_malformed_live_empty_state_does_not_mutate_earlier_parameter():
    p = torch.nn.Parameter(torch.ones(2)); q = torch.nn.Parameter(torch.ones(3))
    p.grad = torch.ones_like(p); q.grad = torch.ones_like(q)
    opt = MemoryEfficientAdafactor([p, q], weight_decay=0)
    opt.state[q] = None
    with pytest.raises(ValueError, match="Adafactor live state"):
        opt.step()
    assert torch.equal(p, torch.ones_like(p)) and torch.equal(q, torch.ones_like(q))
    assert p not in opt.state and opt.state[q] is None


def test_risky_factored_wide_workspace_is_bounded_and_preserves_live_moment_storage(monkeypatch):
    from inkcat import adafactor_runtime

    p = torch.nn.Parameter(torch.zeros(8, 16))
    opt = MemoryEfficientAdafactor([p], lr=.01, weight_decay=0)
    p.grad = torch.ones_like(p)
    opt.step()
    live = opt.state[p]
    pointers = live["row"].data_ptr(), live["col"].data_ptr()
    p.grad.fill_(1e19)
    monkeypatch.setattr(adafactor_runtime, "_WIDE_BLOCK_ELEMS", 13)
    sizes = []
    real_to = torch.Tensor.to
    def to(tensor, *args, **kwargs):
        if tensor.ndim == 2 and kwargs.get("dtype") == torch.float64 and kwargs.get("copy"):
            sizes.append(tensor.numel())
        return real_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", to)
    opt.step()
    assert sizes and max(sizes) <= 13
    assert torch.isfinite(p).all()
    assert live["row"].data_ptr() == pointers[0] and live["col"].data_ptr() == pointers[1]

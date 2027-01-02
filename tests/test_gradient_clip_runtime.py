"""Real finite-gradient overflow, stable clipping, and AMP update boundaries."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from inkcat.trainer_t4 import T4TrainConfig, T4Trainer


class HugeGradientObjective(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, dtype=dtype))

    def forward(self, input_ids, labels, chunk_size):
        return self.weight.sum() * 0 + 1, None


def _trainer(*, factor=1, amp=False, dtype=torch.float32, backoff=.5):
    model = HugeGradientObjective(dtype)
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="sgd", stage="sft",
                           lr=.1, min_lr=.1, warmup_steps=0, max_steps=1,
                           seq_len=factor, micro_batch_size=1, grad_accum_steps=1,
                           max_grad_norm=1., use_amp=False)
    trainer = T4Trainer(config, model, optimizer=torch.optim.SGD(model.parameters(), lr=.1), device="cpu")
    if amp:
        trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8., backoff_factor=backoff, growth_interval=1000)
    batch = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])}
    return model, trainer, batch


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("factor,magnitude", [(1, 1e20), (128, 1e38)])
def test_finite_huge_gradient_is_clipped_and_commits_real_update(amp, factor, magnitude):
    model, trainer, batch = _trainer(factor=factor, amp=amp)
    hook = model.weight.register_hook(
        lambda grad: torch.tensor([magnitude, -magnitude / 2], dtype=grad.dtype, device=grad.device))
    try:
        report = trainer.train_step(batch)
    finally:
        hook.remove()
    assert report["stepped"] and report["global_step"] == 1
    assert report["skip_reason"] is None and report["applied_tokens"] == 1
    expected = torch.tensor([-0.1 / math.sqrt(1.25), .05 / math.sqrt(1.25)])
    torch.testing.assert_close(model.weight, expected, rtol=2e-6, atol=1e-7)
    if amp:
        assert trainer.scaler.get_scale() == 8.


def test_genuine_nonfinite_amp_gradient_reduces_scale_then_replays():
    model, trainer, batch = _trainer(factor=128, amp=True)
    hook = model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    try:
        report = trainer.train_step(batch)
    finally:
        hook.remove()
    assert report["skip_reason"] == "amp_overflow" and not report["stepped"]
    assert trainer.global_step == 0 and trainer.scaler.get_scale() == 4.
    assert torch.equal(model.weight, torch.zeros_like(model.weight))
    assert trainer.train_step(batch)["stepped"]


def test_amp_overflow_with_nonreducing_scale_is_not_reported_as_retryable():
    model, trainer, batch = _trainer(amp=True, backoff=1 - 1e-10)
    hook = model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    try:
        with pytest.raises(RuntimeError, match="overflow.*reduce.*scale"):
            trainer.train_step(batch)
    finally:
        hook.remove()
    assert trainer.global_step == 0 and torch.equal(model.weight, torch.zeros_like(model.weight))
    assert trainer._training_step_failed


@pytest.mark.parametrize("factor", [.5, 1., 4.])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normal_gradients_keep_previous_native_clip_order_exact(factor, dtype):
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    generator = torch.Generator().manual_seed(37)
    a = [torch.nn.Parameter(torch.zeros(shape, dtype=dtype)) for shape in [(4, 3), (5,)]]
    b = [torch.nn.Parameter(torch.zeros_like(p)) for p in a]
    for target, reference in zip(a, b):
        grad = torch.randn(target.shape, dtype=dtype, generator=generator)
        target.grad = grad.clone()
        reference.grad = grad.clone()
        reference.grad.mul_(factor)
    torch.nn.utils.clip_grad_norm_(b, .7)
    assert normalize_and_clip_gradients(a, factor, .7, torch)
    assert all(torch.equal(actual.grad, expected.grad) for actual, expected in zip(a, b))


def test_fp64_overflowing_true_norm_still_clips_by_ratio():
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    p.grad = torch.tensor([1e308, -1e308], dtype=torch.float64)
    assert normalize_and_clip_gradients([p], 100., 1., torch)
    torch.testing.assert_close(p.grad, torch.tensor([2**-.5, -2**-.5], dtype=torch.float64),
                               rtol=2e-15, atol=0)


def test_rare_wide_fallback_uses_bounded_chunks_even_for_strided_gradient(monkeypatch):
    from inkcat import gradient_runtime

    p = torch.nn.Parameter(torch.zeros(5, 9).T)
    p.grad = torch.full((5, 9), 1e20).T
    assert not p.grad.is_contiguous()
    monkeypatch.setattr(gradient_runtime, "_WIDE_CHUNK_ELEMS", 7)
    real_to = torch.Tensor.to
    widths = []
    def to(tensor, *args, **kwargs):
        if kwargs.get("dtype") == torch.float64 and kwargs.get("copy"):
            widths.append(tensor.numel())
        return real_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", to)
    assert gradient_runtime.normalize_and_clip_gradients([p], 1., 1., torch)
    assert widths and max(widths) <= 7 and sum(widths) == 2 * p.numel()
    torch.testing.assert_close(p.grad, torch.full_like(p, 1 / math.sqrt(p.numel())), rtol=2e-6, atol=1e-7)


def test_nonfinite_raw_gradients_never_get_reported_as_valid_fallback():
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    p = torch.nn.Parameter(torch.ones(3)); q = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.full_like(p, 1e38)
    q.grad = torch.tensor([1., float("nan")])
    before = p.grad.clone()
    assert not normalize_and_clip_gradients([p, q], 100., 1., torch)
    assert torch.equal(p.grad, before)


def test_fallback_clips_even_when_normalization_scalar_exceeds_fp32_max():
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.tensor([1e-30, -2e-30], dtype=torch.float32)
    assert normalize_and_clip_gradients([p], 1e40, 1., torch)
    torch.testing.assert_close(p.grad, torch.tensor([1 / math.sqrt(5), -2 / math.sqrt(5)]),
                               rtol=2e-6, atol=1e-7)


def test_representable_clipped_gradient_survives_coefficient_underflow():
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.tensor([1e10, -1e10], dtype=torch.float32)
    assert normalize_and_clip_gradients([p], 1., 1e-35, torch)
    expected = torch.tensor([1e-35 / math.sqrt(2), -1e-35 / math.sqrt(2)])
    torch.testing.assert_close(p.grad, expected, rtol=2e-6, atol=0)
    assert p.grad.count_nonzero() == 2


def test_representable_normalized_gradient_survives_scalar_underflow():
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.tensor([1e20, -2e20], dtype=torch.float32)
    assert normalize_and_clip_gradients([p], 1e-50, 1., torch)
    torch.testing.assert_close(p.grad, torch.tensor([1e-30, -2e-30]), rtol=2e-6, atol=0)


def test_legacy_torch_norm_api_fallback_keeps_native_order_and_handles_overflow(monkeypatch):
    from inkcat.gradient_runtime import normalize_and_clip_gradients

    p = torch.nn.Parameter(torch.ones(3))
    p.grad = torch.tensor([.2, -.4, .3])
    expected = torch.nn.Parameter(torch.ones(3))
    expected.grad = p.grad.clone().mul_(4.)
    torch.nn.utils.clip_grad_norm_([expected], .7)
    # Exercise the public-API shape of older Torch, using real numerics.
    monkeypatch.setattr(torch.nn.utils, "get_total_norm", None)
    monkeypatch.setattr(torch.nn.utils, "clip_grads_with_norm_", None)
    assert normalize_and_clip_gradients([p], 4., .7, torch)
    assert torch.equal(p.grad, expected.grad)
    p.grad = torch.tensor([1e38, -1e38, 1e38])
    assert normalize_and_clip_gradients([p], 128., 1., torch)
    expected_huge = torch.tensor([1., -1., 1.]) / math.sqrt(3)
    torch.testing.assert_close(p.grad, expected_huge, atol=1e-7, rtol=2e-6)

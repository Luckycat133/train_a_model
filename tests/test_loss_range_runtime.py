"""Real CPU finite CE range, sparse rematerialization and metric transactions."""
from fractions import Fraction
import math
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from inkcat.kernels import chunked_cross_entropy
from inkcat.evaluation import validate_training_metrics
from inkcat.trainer_t4 import T4Trainer, T4TrainConfig


@pytest.mark.parametrize("dtype,magnitude,wrong", [
    (torch.float32, 1e38, 2),        # finite individual CE, sum overflows
    (torch.float32, 3e38, 1),        # individual CE exceeds FP32
    (torch.bfloat16, 1e38, 2),
    (torch.float64, 8e307, 2),
    (torch.float64, 1.6e308, 1),    # individual CE exceeds FP64
])
@pytest.mark.parametrize("chunk_size", [1, 8])
def test_finite_mean_survives_individual_and_cross_chunk_overflow(dtype, magnitude, wrong, chunk_size):
    h = torch.ones((1, 4, 1), dtype=dtype, requires_grad=True)
    w = torch.tensor([[magnitude], [-magnitude]], dtype=dtype, requires_grad=True)
    labels = torch.tensor([[999] + [1] * wrong + [0] * (3 - wrong)])
    actual_magnitude = Fraction(float(w[0].detach()))
    expected = float(actual_magnitude * (2 * wrong) / 3)
    loss = chunked_cross_entropy(h, w, labels, chunk_size=chunk_size)
    assert loss.dtype == (torch.float32 if dtype == torch.bfloat16 else dtype)
    assert math.isfinite(loss.item())
    assert loss.item() == pytest.approx(expected, rel=2e-6 if dtype != torch.float64 else 2e-15)
    loss.backward()
    expected_h = torch.tensor([float(actual_magnitude * 2 / 3)] * wrong + [0.] * (4 - wrong), dtype=dtype)
    expected_w = torch.tensor([[wrong / 3], [-wrong / 3]], dtype=dtype)
    assert torch.isfinite(h.grad).all() and torch.isfinite(w.grad).all()
    torch.testing.assert_close(h.grad.flatten(), expected_h)
    torch.testing.assert_close(w.grad, expected_w)


@pytest.mark.parametrize("chunk_size", [1, 7])
def test_fp64_exact_destination_boundary_is_not_false_infinity(chunk_size):
    largest = sys.float_info.max
    hidden = torch.ones((1, 8, 1), dtype=torch.float64, requires_grad=True)
    weight = torch.tensor([[largest / 2], [-largest / 2]], dtype=torch.float64, requires_grad=True)
    result = chunked_cross_entropy(hidden, weight, torch.ones(1, 8, dtype=torch.long), chunk_size=chunk_size)
    assert math.isfinite(result.item())
    assert result.item() == pytest.approx(largest, rel=2e-15)
    result.backward()
    torch.testing.assert_close(weight.grad, torch.tensor([[1.], [-1.]], dtype=torch.float64))
    assert torch.isfinite(hidden.grad).all()



def test_ambiguous_last_bit_overflow_uses_finite_exact_boundary():
    largest = sys.float_info.max
    hidden = torch.ones(1, 106, 1, dtype=torch.float64)
    weight = torch.tensor([[largest / 2], [-largest / 2]], dtype=torch.float64)
    # Sequential native addition rounds this half-scaled total upward.
    n = 105
    divisor = 1 << (n - 1).bit_length()
    naive = 0.0
    for _ in range(n):
        naive += (largest / 2) / divisor
    assert math.isinf(naive * (2 * divisor / n))
    with torch.no_grad():
        result = chunked_cross_entropy(hidden, weight, torch.ones(1, 106, dtype=torch.long), chunk_size=1)
    assert result.item() == largest


def test_bfloat_autocast_fallback_replays_projection_precision_in_backward():
    h = torch.ones(1, 4, 1, requires_grad=True)
    w = torch.tensor([[1e38], [-1e38]], requires_grad=True)
    labels = torch.tensor([[0, 1, 0, 1]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = chunked_cross_entropy(h, w, labels, chunk_size=2)
    projected = Fraction(float(w.detach().bfloat16()[0]))
    assert result.item() == pytest.approx(float(projected * 4 / 3), rel=2e-6)
    result.backward()
    expected_grad = torch.tensor([float(projected * 2 / 3), 0., float(projected * 2 / 3), 0.])
    torch.testing.assert_close(h.grad.flatten(), expected_grad.bfloat16().float(), rtol=.01, atol=0.)
    torch.testing.assert_close(w.grad, torch.tensor([[2/3], [-2/3]]), rtol=.01, atol=0.)


def test_fallback_keeps_sparse_targets_only_and_does_not_retain_vocab_activations(monkeypatch):
    # One extreme wrong row plus two zero-logit rows (nontrivial softmax
    # gradient). Other positions, including whole chunks, contain NaN.
    h = torch.tensor([[[1.], [float("nan")], [0.], [float("nan")],
                       [float("nan")], [float("nan")], [0.], [float("nan")]]], requires_grad=True)
    w = torch.tensor([[3e38], [-3e38], [0.], [0.], [0.]], requires_grad=True)
    labels = torch.tensor([[999, 1, -100, 0, -100, -100, -100, 1]])
    weight_ptr = w.untyped_storage().data_ptr()
    widened = []
    real_double = torch.Tensor.double
    def observe_double(tensor, *args, **kwargs):
        widened.append(tuple(tensor.shape))
        return real_double(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "double", observe_double)
    saved = []
    def pack(tensor):
        saved.append((tuple(tensor.shape), tensor.untyped_storage().data_ptr()))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = chunked_cross_entropy(h, w, labels, chunk_size=2)
    assert loss.item() == pytest.approx(float(Fraction(float(w[0].detach())) * 2 / 3), rel=2e-6)
    assert not [shape for shape, ptr in saved if len(shape) >= 2 and shape[-1] == 5 and ptr != weight_ptr]
    loss.backward()
    assert widened and all(len(shape) == 1 for shape in widened)
    assert torch.isfinite(h.grad).all() and torch.isfinite(w.grad).all()
    assert not h.grad[0, [1, 3, 4, 5, 7]].any()
    # Softmax uniform at the zero rows: their h gradients have opposite sign.
    expect = float(w[0].detach()) / 3
    assert h.grad[0, 2, 0].item() == pytest.approx(-expect, rel=2e-6)
    assert h.grad[0, 6, 0].item() == pytest.approx(expect, rel=2e-6)


@pytest.mark.parametrize("magnitude", [3e38, float("inf"), float("nan")])
def test_unrepresentable_mean_or_bad_logits_not_made_finite(magnitude):
    h = torch.ones((1, 3, 1))
    w = torch.tensor([[magnitude], [-magnitude]])
    labels = torch.ones(1, 3, dtype=torch.long)
    assert not torch.isfinite(chunked_cross_entropy(h, w, labels, chunk_size=1))


@pytest.mark.parametrize("bad", [-7, 4])
def test_bad_shifted_targets_reject_before_any_projection(monkeypatch, bad):
    calls = []
    real = F.cross_entropy
    def observe(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)
    monkeypatch.setattr(F, "cross_entropy", observe)
    h = torch.randn(1, 6, 2)
    w = torch.randn(4, 2)
    with pytest.raises(ValueError, match="shifted target.*vocabulary"):
        chunked_cross_entropy(h, w, torch.tensor([[999, 2, 0, 1, bad, 0]]), chunk_size=2)
    assert calls == []


def test_valid_ignore_index_and_unconsumed_first_label_keep_contract():
    h = torch.randn(1, 4, 2, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[999, 1, 2, 0]])
    actual = chunked_cross_entropy(h, w, labels, chunk_size=2, ignore_index=1)
    reference = F.cross_entropy((h[:, 1:3] @ w.T).reshape(-1, 4), torch.tensor([2, 0]))
    torch.testing.assert_close(actual, reference)


def test_fp16_projection_keeps_native_reduction_without_extra_scalar_sync(monkeypatch):
    h = torch.full((1, 5, 1), 100., dtype=torch.float16, requires_grad=True)
    w = torch.tensor([[1.], [-1.]], dtype=torch.float16, requires_grad=True)
    labels = torch.ones(1, 5, dtype=torch.long)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("finite FP16 projection needs no overflow decision sync")
    monkeypatch.setattr(torch, "isposinf", forbidden)
    loss = chunked_cross_entropy(h, w, labels, chunk_size=2)
    assert loss.item() == 200.
    loss.backward()
    assert torch.isfinite(w.grad).all()


def test_trainer_reports_finite_weighted_loss_after_large_completed_update():
    class LargeLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        def forward(self, input_ids, labels, chunk_size):
            # Huge finite means, ordinary derivative 1 and real optimizer update.
            return self.weight + (1.6e308 if input_ids[0, 0] == 1 else 8e307), None

    model = LargeLoss()
    cfg = T4TrainConfig(model_preset="inkcat-0.2-t4-500m", stage="sft", optimizer="sgd",
                        lr=.1, min_lr=.1, warmup_steps=0, max_steps=10,
                        micro_batch_size=1, seq_len=3, grad_accum_steps=2)
    trainer = T4Trainer(cfg, model, optimizer=torch.optim.SGD(model.parameters(), lr=.1), device="cpu")
    def batch(marker, labels):
        return {"input_ids": torch.full((1, 3), marker), "labels": torch.tensor([labels])}
    a = trainer.train_step(batch(1, [-100, 1, 1]))
    b = trainer.train_step(batch(0, [-100, 1, -100]))
    c = trainer.train_step(batch(0, [-100, 1, -100]), flush=True)
    expected_b = float((Fraction(1.6e308) * 2 + Fraction(8e307)) / 3)
    expected_c = float((Fraction(1.6e308) * 2 + Fraction(8e307) * 2) / 4)
    for metrics in (a, b, c):
        validate_training_metrics(metrics)
    assert a["avg_loss"] == 1.6e308
    assert b["loss"] == b["avg_loss"] == expected_b
    assert c["loss"] == 8e307 and c["avg_loss"] == expected_c
    assert b["stepped"] and c["stepped"] and trainer.global_step == 2
    assert model.weight.item() == pytest.approx(-.2)

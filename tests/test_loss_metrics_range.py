"""Pure-stdlib validation loss weighted-mean range checks."""
from fractions import Fraction
import sys

from inkcat.evaluation import validation_metrics


def test_equal_smallest_positive_losses_remain_positive():
    small = float.fromhex("0x0.0000000000001p-1022")
    result = validation_metrics(iter([(small, 1), (small, 1)]))
    assert result["val_nll"] == small and result["val_ppl"] == 1.0
    assert result["val_examples"] == result["val_tokens"] == 2


def test_finite_mean_when_normalized_token_weight_itself_underflows():
    largest = sys.float_info.max
    denominator = 10 ** 400
    result = validation_metrics(iter([(largest, 1), (0., denominator)]))
    expected = float(Fraction(largest) / (denominator + 1))
    assert result["val_nll"] == expected and expected > 0
    assert result["val_tokens"] == denominator + 1


def test_exact_weighted_total_does_not_overflow_and_preserves_example_count():
    largest = sys.float_info.max
    result = validation_metrics(iter([(largest, 2), (largest / 2, 1), (float("nan"), 0)]))
    expected = float((Fraction(largest) * 2 + Fraction(largest / 2)) / 3)
    assert result == {"val_nll": expected, "val_ppl": None, "val_tokens": 3,
                      "val_examples": 2, "val_ppl_overflow": True}

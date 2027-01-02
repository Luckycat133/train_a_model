"""Overflow-safe supervised-token loss totals (standard library only)."""
from __future__ import annotations

import math
from fractions import Fraction


def add_weighted_loss(total: float | Fraction, loss: float, tokens: int) -> float | Fraction:
    """Accumulate a finite, nonnegative mean times its exact target count.

    The normal training route retains its historical float summation. If the
    raw sum or multiplication crosses the finite float range, keep an exact
    rational instead of poisoning this and all later reported averages.
    """
    if not tokens:
        return total
    if not isinstance(total, Fraction):
        try:
            candidate = total + loss * tokens
        except OverflowError:
            candidate = math.inf
        if math.isfinite(candidate):
            return candidate
        total = Fraction(total)
    return total + Fraction(loss) * tokens


def weighted_loss_mean(total: float | Fraction, tokens: int) -> float:
    if not tokens:
        return 0.0
    try:
        return float(total / tokens)
    except OverflowError:
        # A count need not itself fit in a float for its ratio to be finite.
        return float(Fraction(total) / tokens)

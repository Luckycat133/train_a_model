"""Generation-score arithmetic and filtering (Torch supplied by caller).

The ordinary path preserves the native FP32/FP64 operation order. Extreme
finite inputs may need higher precision *before* centering/temperature:
an overflowing intermediate is not a deliberately masked candidate.
"""
from __future__ import annotations

import math
from fractions import Fraction


def _exact_scores(raw, seen, temperature, penalty, torch):
    """Rare last resort: exact finite score differences and ranking on CPU.

    Binary input floats and the supplied Python scalars have exact rational
    representations. Keep the relative difference, never materialize an
    overflowing absolute penalized score. Rankings retain strict order and
    actual ties even when the final floating probabilities round together.
    """
    rows = raw.detach().cpu().tolist()
    seen_rows = seen.detach().cpu().tolist() if seen is not None else None
    rep = Fraction.from_float(penalty)
    divisor = Fraction.from_float(temperature if temperature > 0 else 1.)
    result, ranks = [], []
    # MPS lacks FP64 tensor storage; keep exact host ordering/arithmetic,
    # and only convert the already-centered scores to its FP32 domain.
    dtype = torch.float32 if raw.device.type == "mps" else torch.float64
    limit = torch.finfo(dtype).max
    for index, row in enumerate(rows):
        adjusted = []
        for token, value in enumerate(row):
            if value == -math.inf:
                adjusted.append(None)
                continue
            if not math.isfinite(value):
                raise RuntimeError("non-finite or entirely masked generation logits")
            score = Fraction.from_float(value)
            if seen_rows is not None and seen_rows[index][token]:
                score = score / rep if score > 0 else score * rep
            adjusted.append(score)
        ordered = sorted(set(value for value in adjusted if value is not None))
        if not ordered:
            raise RuntimeError("non-finite or entirely masked generation logits")
        order = {value: rank for rank, value in enumerate(ordered, 1)}
        largest = ordered[-1]
        centered, ranking = [], []
        for value in adjusted:
            if value is None:
                centered.append(-math.inf)
                ranking.append(0)
                continue
            try:
                relative = float((value - largest) / divisor)
            except OverflowError:
                relative = -math.inf
            centered.append(relative if relative >= -limit else -math.inf)
            ranking.append(order[value])
        result.append(centered)
        ranks.append(ranking)
    return (torch.tensor(result, dtype=dtype, device=raw.device),
            torch.tensor(ranks, dtype=torch.long, device=raw.device))


def _raw_invalid(scores, finite, torch):
    return ((torch.isnan(scores) | torch.isposinf(scores)).any()
            | (~finite.any(dim=-1)).any())


def _prepare_scores(raw, seen, temperature, penalty, torch, *, force_wide=False):
    fp32 = torch.finfo(torch.float32)
    wide = (force_wide or raw.dtype == torch.float64 or penalty > 1e6
            or (temperature > 0 and not fp32.tiny <= temperature <= fp32.max))
    if wide and raw.device.type == "mps":
        if bool(_raw_invalid(raw, torch.isfinite(raw), torch).item()):
            raise RuntimeError("non-finite or entirely masked generation logits")
        return _exact_scores(raw, seen, temperature, penalty, torch)
    dtype = torch.float64 if wide else torch.float32
    values = raw.to(dtype)
    finite = torch.isfinite(values)
    invalid = _raw_invalid(values, finite, torch)
    risk = torch.zeros((), dtype=torch.bool, device=values.device)
    adjusted = values
    if seen is not None:
        penalized = torch.where(values > 0, values / penalty, values * penalty)
        adjusted = torch.where(seen, penalized, values)
        adjusted_finite = torch.isfinite(adjusted)
        # In particular, an absolute negative score may overflow before a
        # large temperature makes its relative difference perfectly finite.
        # A divided positive score can also lose its strict ordering below
        # the floating range.
        risk = (finite & (~adjusted_finite | (seen & (values != 0)
                                              & (adjusted.abs() < torch.finfo(dtype).tiny)))).any()
    else:
        adjusted_finite = finite
    scores = adjusted
    if temperature > 0:
        centered = adjusted - adjusted.amax(dim=-1, keepdim=True)
        risk = risk | (adjusted_finite & ~torch.isfinite(centered)).any()
        scores = torch.where(centered == 0, 0., centered / temperature)
        risk = risk | torch.isnan(scores).any() | torch.isposinf(scores).any()
        # Temperature can round distinct finite centered scores to the same
        # subnormal/zero. Their probabilities may be indistinguishable, but
        # top-k and nucleus ordering must not lose strict score rank.
        risk = risk | (torch.isfinite(centered) & (centered != 0)
                       & (scores.abs() < torch.finfo(dtype).tiny)).any()
        if temperature < torch.finfo(dtype).tiny:
            # A backend's reciprocal of a subnormal temperature need not
            # be representable even if the final quotient is.
            risk = risk | True
    bad, risky = torch.stack((invalid, risk)).tolist()
    if bad:
        raise RuntimeError("non-finite or entirely masked generation logits")
    if risky:
        if not wide:
            return _prepare_scores(raw, seen, temperature, penalty, torch, force_wide=True)
        return _exact_scores(raw, seen, temperature, penalty, torch)
    return scores, None


def sample_next_tokens(raw, seen, *, temperature, top_k, top_p, penalty, generator, torch):
    """Sample active rows only, preserving ordinary threshold ties and RNG."""
    scores, rank = _prepare_scores(raw, seen, temperature, penalty, torch)
    if top_k > 0:
        k = min(top_k, scores.size(-1))
        ordering = scores if rank is None else rank
        cutoff = torch.topk(ordering, k, dim=-1).values[..., -1:]
        remove = ordering < cutoff
        scores = torch.where(remove, torch.full_like(scores, -math.inf), scores)
        if rank is not None:
            rank = rank.masked_fill(remove, 0)
    if top_p < 1.0:
        if rank is None:
            sorted_logits, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        else:
            sorted_indices = torch.sort(rank, descending=True, dim=-1).indices
            sorted_logits = scores.gather(-1, sorted_indices)
        sorted_probs = torch.nn.functional.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(sorted_remove, -math.inf)
        scores = torch.full_like(scores, -math.inf).scatter(-1, sorted_indices, sorted_logits)
    if temperature == 0:
        # For extreme scores, exact penalized order matters even when
        # subtracting the maximum rounds two distinct differences to zero.
        ordering = scores if rank is None else rank.masked_fill(torch.isneginf(scores), 0)
        return torch.argmax(ordering, dim=-1, keepdim=True)
    return torch.multinomial(torch.nn.functional.softmax(scores, dim=-1),
                             num_samples=1, generator=generator)

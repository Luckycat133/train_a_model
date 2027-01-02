"""Target-aware rematerialized CE, with a finite-range mean fallback.

Pure stdlib import remains supported. Ordinary logits use the original native
sum/reduction order (including AMP and sparse target compaction).
"""
from __future__ import annotations

from fractions import Fraction

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    _HAS_TORCH = True
except Exception:
    torch = None
    F = None
    checkpoint = None
    _HAS_TORCH = False


def _project(hidden, weight, indices, normalizer):
    if indices is not None:
        # Gather only supervised source positions, not all strided rows.
        length = hidden.shape[1]
        hidden = hidden[indices // length, indices % length]
    if normalizer is not None:
        hidden = normalizer(hidden)
    logits = hidden @ weight.T
    fp16 = logits.dtype == torch.float16
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return logits.reshape(-1, logits.shape[-1]), fp16


def _projected_ce_sum(hidden, weight, targets, ignore_index, indices, normalizer):
    logits, fp16 = _project(hidden, weight, indices, normalizer)
    return F.cross_entropy(logits, targets, reduction="sum", ignore_index=ignore_index), fp16


def _call(function, args, rematerialize):
    if rematerialize:
        return checkpoint(function, *args, use_reentrant=False, preserve_rng_state=False)
    return function(*args)


def _scaled_projected_ce(hidden, weight, targets, ignore_index, indices, normalizer, divisor):
    logits, _ = _project(hidden, weight, indices, normalizer)
    # All rows reaching this function are supervised. Anchor at the detached
    # row maximum so even a finite logit gap outside the dtype's range only
    # becomes -inf in the exponential (its correct limiting probability 0).
    # The two terms' derivatives are softmax and -one_hot, respectively.
    maxima = logits.detach().amax(dim=-1)
    selected = logits.gather(1, targets[:, None]).squeeze(1)
    partition = torch.logsumexp(logits - maxima[:, None], dim=-1)
    # Only token-sized vectors use wide precision. No FP64 vocabulary buffer.
    # The half gap is finite even for opposite FP64 max values; divisor is a
    # power of two >= the total target count, bounding the complete sum.
    if logits.device.type != "mps":
        maxima, selected, partition = maxima.double(), selected.double(), partition.double()
    half_gap = maxima * .5 - selected * .5
    scaled = (half_gap / divisor + partition * (.5 / divisor)).sum()
    # Detached token-sized evidence is needed only when rounding at the very
    # top of the destination range makes the final conversion ambiguous.
    return scaled, (maxima.detach(), selected.detach(), partition.detach())


def _exact_boundary_mean(evidence, total_valid):
    total = Fraction(0)
    for maxima, selected, partition in evidence:
        for maximum, target, tail in zip(maxima.tolist(), selected.tolist(), partition.tolist()):
            total += Fraction(maximum) - Fraction(target) + Fraction(tail)
    try:
        return float(total / total_valid)
    except OverflowError:
        return float("inf")


def _stable_mean(chunks, total_valid, dtype, rematerialize):
    divisor = 1 << (total_valid - 1).bit_length()
    evidence = []
    total = None
    for args in chunks:
        scaled, stats = _call(_scaled_projected_ce, (*args, divisor), rematerialize)
        evidence.append(stats)
        total = scaled if total is None else total + scaled
    factor = 2 * (divisor / total_valid)
    result = (total * factor).to(dtype)
    # The half-scaled sum is finite for finite projected logits. If widening
    # and scaling still gives +inf, distinguish genuine destination overflow
    # from last-bit rounding at its limit using just detached per-row values.
    if bool(torch.isposinf(result)) and bool(torch.isfinite(total)):
        exact = _exact_boundary_mean(evidence, total_valid)
        # Keep the derivative of the scaled graph, not the host calculation.
        result = ((total - total.detach()) * factor + total.new_tensor(exact)).to(dtype)
    return result


def chunked_cross_entropy(hidden_states, lm_head_weight, labels, *, chunk_size: int = 256,
                          ignore_index: int = -100, _normalizer=None):
    """Lossless, target-aware rematerialized sequence-chunked LM-head CE.

    Align hidden_states[:, :-1] with labels[:, 1:] and normalize by
    the global count of non-ignored targets. Entire masked chunks need no
    vocabulary projection; partial chunks gather only the supervised rows
    before optional per-token final normalization and projection. Dense
    chunks retain the original sequence-chunked matmul path.

    Projection+CE (and the native model's final RMSNorm) is rematerialized
    during backward, so vocabulary activations are never kept across chunks.
    Low-precision logits have an FP32 CE/sum, including explicit half models.
    An overflowing sum of finite losses is recomputed as a scaled mean; invalid CE or unrepresentable means are
    not made finite.
    All-ignored input returns a graph-connected exact zero without projecting
    or reading any ignored hidden value.
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for chunked_cross_entropy")
    if (not isinstance(hidden_states, torch.Tensor) or not isinstance(lm_head_weight, torch.Tensor)
            or hidden_states.ndim != 3 or lm_head_weight.ndim != 2
            or hidden_states.shape[-1] != lm_head_weight.shape[-1]
            or not lm_head_weight.shape[0]
            or not hidden_states.is_floating_point() or not lm_head_weight.is_floating_point()):
        raise ValueError("cross-entropy hidden states and LM-head weight shapes/dtypes are incompatible")
    if not isinstance(labels, torch.Tensor) or labels.ndim != 2 or labels.shape != hidden_states.shape[:2]:
        raise ValueError("cross-entropy labels shape must match hidden batch/sequence dimensions")
    if labels.dtype != torch.long:
        raise ValueError("cross-entropy labels must have torch.long dtype")
    if labels.device != hidden_states.device or lm_head_weight.device != hidden_states.device:
        raise ValueError("cross-entropy labels, hidden states and LM-head weight must share a device")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if type(ignore_index) is not int:
        raise ValueError("ignore_index must be an integer")
    # Do not create an entire second shifted hidden buffer. The batch/sequence
    # slices remain views; any compact selection happens inside rematerialized
    # chunks, not as new retained full-sequence activations.
    shifted_hidden = hidden_states[:, :-1, :]
    shifted_labels = labels[:, 1:]
    batch_size, seq_len, _dim = shifted_hidden.shape
    valid = shifted_labels != ignore_index
    # Shifted target validation shares the existing count synchronization.
    # Reject bad IDs before dispatching a device NLL/indexing kernel.
    invalid = valid & ((shifted_labels < 0) | (shifted_labels >= lm_head_weight.shape[0]))
    total_valid, bad_targets = torch.stack((valid.sum(), invalid.sum())).tolist()
    if bad_targets:
        raise ValueError("cross-entropy shifted target is outside the vocabulary")
    if total_valid == 0:
        empty_hidden = shifted_hidden[:, :0, :]
        if _normalizer is not None:
            empty_hidden = _normalizer(empty_hidden)
        zero = empty_hidden.sum() + lm_head_weight[:0, :].sum()
        return zero.float() if zero.dtype in (torch.float16, torch.bfloat16) else zero

    starts = range(0, seq_len, chunk_size)
    # Packed pretraining normally supervises every shifted position. Preserve
    # its dense fast path with only the existing total-count synchronization.
    # Sparse SFT counts all chunks in one host transfer; only partial chunks
    # need a nonzero gather index.
    counts = None
    if total_valid != batch_size * seq_len:
        counts = torch.stack([valid[:, s:s + chunk_size].sum() for s in starts]).tolist()
    normalize_grad = _normalizer is not None and any(p.requires_grad for p in _normalizer.parameters())
    rematerialize = torch.is_grad_enabled() and (
        hidden_states.requires_grad or lm_head_weight.requires_grad or normalize_grad
    )
    chunks = []
    total_sum = None
    all_fp16 = True
    for idx, start in enumerate(starts):
        h_chunk = shifted_hidden[:, start:start + chunk_size, :]
        l_chunk = shifted_labels[:, start:start + chunk_size].reshape(-1)
        count = l_chunk.numel() if counts is None else counts[idx]
        if not count:
            continue
        indices = None
        if count != l_chunk.numel():
            indices = valid[:, start:start + chunk_size].reshape(-1).nonzero().flatten()
            l_chunk = l_chunk.index_select(0, indices)
        args = (h_chunk, lm_head_weight, l_chunk, ignore_index, indices, _normalizer)
        chunks.append(args)
        chunk_sum, fp16_logits = _call(_projected_ce_sum, args, rematerialize)
        all_fp16 = all_fp16 and fp16_logits
        total_sum = chunk_sum if total_sum is None else total_sum + chunk_sum
    # Finite FP16 logits cannot overflow this FP32 reduction: even an
    # int64-sized tensor of worst-case token losses is far below FP32 max.
    # Keep the T4 AMP path free of another host synchronization/projection.
    if all_fp16 or not bool(torch.isposinf(total_sum)):
        return total_sum / total_valid
    dtype = total_sum.dtype
    del total_sum, chunk_sum
    return _stable_mean(chunks, total_valid, dtype, rematerialize)

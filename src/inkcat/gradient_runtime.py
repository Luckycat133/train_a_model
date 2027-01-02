"""Token normalization and gradient clipping without false finite overflow.

Torch is supplied by the trainer. The common path retains native clipping
order; only an unsafe normalization or overflowing native norm enters the
bounded wide fallback.
"""
from __future__ import annotations

import math
import sys

_WIDE_CHUNK_ELEMS = 64 * 1024


def _native_norm(grads, torch_module):
    utils = torch_module.nn.utils
    get_norm = getattr(utils, "get_total_norm", None)
    if callable(get_norm):
        return get_norm(grads, norm_type=2.0, error_if_nonfinite=False)
    # Compatibility with Torch 2.1: inspect without mutating gradients.
    # The matching scalar coefficient is applied without a second norm.
    norms = [torch_module.linalg.vector_norm(grad, 2.0) for grad in grads]
    first = grads[0].device
    return torch_module.linalg.vector_norm(torch_module.stack([n.to(first) for n in norms]), 2.0)


def _native_clip(params, max_norm, norm, torch_module):
    clip = getattr(torch_module.nn.utils, "clip_grads_with_norm_", None)
    if callable(clip):
        clip(params, max_norm, norm)
    else:
        # Same coefficient as the public clip_grad_norm_ implementation;
        # avoid recomputing a norm with a different reduction path after
        # deciding the first one is safe.
        coef = torch_module.clamp(max_norm / (norm + 1e-6), max=1.)
        for param in params:
            param.grad.mul_(coef.to(param.grad.device))


def _bounded_views(tensor):
    """Yield <= chunk-limit views, without flattening a strided tensor copy."""
    if tensor.numel() <= _WIDE_CHUNK_ELEMS:
        yield tensor
    elif tensor.is_contiguous():
        flat = tensor.view(-1)
        for start in range(0, flat.numel(), _WIDE_CHUNK_ELEMS):
            yield flat.narrow(0, start, min(_WIDE_CHUNK_ELEMS, flat.numel() - start))
    else:
        axis = max(range(tensor.ndim), key=lambda index: tensor.shape[index])
        length = tensor.shape[axis]
        per_slice = tensor.numel() // length
        width = max(1, _WIDE_CHUNK_ELEMS // per_slice)
        for start in range(0, length, width):
            yield from _bounded_views(tensor.narrow(axis, start, min(width, length - start)))


def _max_abs(grad, torch_module):
    if not grad.numel():
        return 0.0
    lo, hi = torch_module.aminmax(grad.detach())
    lo, hi = float(lo), float(hi)
    if not math.isfinite(lo) or not math.isfinite(hi):
        return None
    return max(abs(lo), abs(hi))


def _wide_scaled(view, scale, torch_module):
    # A single bounded FP64 workspace, including non-contiguous input; no
    # complete gradient-sized FP64/boolean tensor and no gradient copies kept.
    wide = view.detach().to(dtype=torch_module.float64, copy=True,
                            memory_format=torch_module.contiguous_format)
    return wide.div_(scale)


def _stable_clip(grads, factor, max_norm, torch_module):
    maxima = [_max_abs(grad, torch_module) for grad in grads]
    if any(value is None for value in maxima):
        return False  # actual nonfinite gradient, not merely a norm overflow
    largest = max(maxima)
    if largest == 0:
        return True
    # Compute the L2 norm in units of the largest value; even the *true*
    # FP64 norm may be beyond DBL_MAX, but the unit norm is bounded by
    # sqrt(number of elements). Floor the denominator to normal FP64.
    scale = max(largest, sys.float_info.min)

    def squares():
        for grad in grads:
            for view in _bounded_views(grad):
                wide = _wide_scaled(view, scale, torch_module)
                value = float(wide.square_().sum())
                del wide
                yield value

    unit_norm = math.sqrt(math.fsum(squares()))
    target = scale * factor
    # Apply target normalization AND the ordinary max_norm/(norm+1e-6)
    # clipping coefficient in scaled units. Never form an overflowing
    # normalized gradient or require the actual norm to fit in FP32/FP64.
    epsilon = 1e-6 / target if target else math.inf
    amplitude = min(target, max_norm / (unit_norm + epsilon))
    if not math.isfinite(amplitude):
        raise RuntimeError("gradient clipping produced an unrepresentable scale")
    for grad, maximum in zip(grads, maxima):
        if maximum / scale * amplitude > torch_module.finfo(grad.dtype).max:
            raise RuntimeError("normalized clipped gradient exceeds its finite dtype range")
    for grad in grads:
        for view in _bounded_views(grad):
            wide = _wide_scaled(view, scale, torch_module)
            wide.mul_(amplitude)
            view.copy_(wide)
            del wide
    if any(_max_abs(grad, torch_module) is None for grad in grads):
        # This is not an AMP overflow from unscale_; do not retry with a
        # scaler whose loss scale cannot fix an invalid destination range.
        raise RuntimeError("normalized clipped gradient is non-finite in its destination dtype")
    return True


def normalize_and_clip_gradients(params, factor, max_norm, torch_module) -> bool:
    """Return whether actual gradients are finite, after valid clipping.

    A native norm may overflow on perfectly finite gradients. Before an
    expanding factor could overflow individual elements, inspect the raw
    norm; for ordinary values keep the previous multiply then native clip
    order exactly. The packed factor=1 path needs only one native norm.
    """
    factor, max_norm = float(factor), float(max_norm)
    if not math.isfinite(factor) or factor <= 0 or not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("gradient normalization and clip limit must be finite and positive")
    params = [p for p in params if p.grad is not None]
    grads = [p.grad for p in params]
    if not grads:
        return True
    tensor_type = getattr(torch_module, "Tensor", None)
    with torch_module.no_grad():
        if not isinstance(tensor_type, type) or not all(
            isinstance(g, tensor_type) and g.layout == torch_module.strided
            and g.is_floating_point() and not g.is_meta for g in grads
        ):
            # Preserve the historical contract for injected shape-only
            # backends and non-native gradient layouts.
            for grad in grads:
                grad.mul_(factor)
            return math.isfinite(float(torch_module.nn.utils.clip_grad_norm_(params, max_norm)))
        infos = [torch_module.finfo(grad.dtype) for grad in grads]
        # Casting an unusually small scalar first can erase a representable
        # product (or flush a subnormal on a device). Handle it in wide units.
        tiny = max(info.tiny for info in infos)
        if factor < tiny:
            return _stable_clip(grads, factor, max_norm, torch_module)
        if factor > 1:
            raw_norm = float(_native_norm(grads, torch_module))
            limit = min(info.max for info in infos)
            # Conservative bound on every element, not on the native
            # squared reduction. Also ensure the scalar itself fits.
            if not math.isfinite(raw_norm) or factor > limit or raw_norm * factor > limit / 2:
                return _stable_clip(grads, factor, max_norm, torch_module)
        for grad in grads:
            grad.mul_(factor)
        norm = _native_norm(grads, torch_module)
        norm_value = float(norm)
        if math.isfinite(norm_value):
            coefficient = min(1., max_norm / (norm_value + 1e-6))
            if coefficient >= max(tiny, torch_module.finfo(norm.dtype).tiny):
                _native_clip(params, max_norm, norm, torch_module)
                return True
            # A scalar coefficient can underflow even when its product
            # with the gradient is a representable clipped value.
        # The expansion above was range-checked (shrinking cannot overflow
        # a finite input). These are already normalized gradients.
        return _stable_clip(grads, 1., max_norm, torch_module)

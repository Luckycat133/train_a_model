"""Numerically checked, bounded-memory Adafactor update preparation.

No Torch import. Ordinary updates keep the original FP32 formula and one
matrix workspace; rare range-risk updates stage factored moments and use
bounded FP64 blocks before committing any deterministic invalid input.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .optimizer_state import step_number, validate_adafactor_group

_WIDE_BLOCK_ELEMS = 64 * 1024


@dataclass
class _Plan:
    param: object
    state: dict
    step: int
    weight: float
    lr: float
    wd: float
    eps: float
    wide: bool = False


def _weight(step, decay):
    try:
        power = step ** decay
    except OverflowError:
        power = math.exp(decay * math.log(step))
    beta2 = min(max(1. - power, 0.), 1.)
    return 1. - beta2  # preserve the historical rounding of ordinary steps


def _blocks(shape):
    """Basic slice tuples with bounded volume, including strided tensors."""
    shape = tuple(shape)

    def split(starts, sizes):
        volume = math.prod(sizes)
        if volume <= _WIDE_BLOCK_ELEMS:
            yield tuple(slice(start, start + size) for start, size in zip(starts, sizes))
            return
        axis = max(range(len(sizes)), key=sizes.__getitem__)
        width = max(1, _WIDE_BLOCK_ELEMS // (volume // sizes[axis]))
        for offset in range(0, sizes[axis], width):
            next_starts, next_sizes = list(starts), list(sizes)
            next_starts[axis] += offset
            next_sizes[axis] = min(width, sizes[axis] - offset)
            yield from split(next_starts, next_sizes)

    yield from split([0] * len(shape), list(shape))


def _checked_range(value, limit, torch, label, *, nonnegative=False):
    if not value.numel():
        return
    low, high = torch.aminmax(value)
    low, high = float(low), float(high)
    if (not math.isfinite(low) or not math.isfinite(high)
            or low < (0. if nonnegative else -limit) or high > limit):
        raise ValueError(f"Adafactor {label} exceeds its finite dtype range")


def _g64(view, torch):
    # Original Adafactor operates on FP32 gradients. Retain that conversion
    # before using a bounded higher-precision block for risky arithmetic.
    return view.detach().to(dtype=torch.float32).to(
        dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)


def _next_moment(mean, old, plan, torch):
    if old is not None:
        result = old.to(dtype=torch.float64, copy=True).lerp_(mean, plan.weight)
    else:
        result = mean.mul_(plan.weight)
    _checked_range(result, torch.finfo(torch.float32).max, torch, "moment", nonnegative=True)
    return result.float()


def _wide_moments(plan, torch):
    p, state = plan.param, plan.state
    if p.dim() == 2:
        rows, cols = p.shape
        row = torch.zeros(rows, dtype=torch.float64, device=p.device)
        col = torch.zeros(cols, dtype=torch.float64, device=p.device)
        for key in _blocks(p.shape):
            squared = _g64(p.grad[key], torch).square_()
            row[key[0]].add_(squared.sum(dim=1))
            col[key[1]].add_(squared.sum(dim=0))
            del squared
        return {
            "row": _next_moment(row.div_(cols), state.get("row"), plan, torch),
            "col": _next_moment(col.div_(rows), state.get("col"), plan, torch),
        }
    old = state.get("exp_avg_sq")
    result = torch.empty_like(p, dtype=torch.float32, memory_format=torch.contiguous_format)
    for key in _blocks(p.shape):
        mean = _g64(p.grad[key], torch).square_()
        result[key].copy_(_next_moment(mean, None if old is None else old[key], plan, torch))
        del mean
    return {"exp_avg_sq": result}


def _wide_step(plan, torch, *, commit):
    p = plan.param
    moments = _wide_moments(plan, torch)
    if p.dim() == 2:
        row = moments["row"].double()
        col = moments["col"].double()
        r_row = (row.clamp_min(plan.eps) / row.mean().clamp_min(plan.eps)).clamp_min_(plan.eps).rsqrt_()
        r_col = col.clamp_min_(plan.eps).rsqrt_()
    for key in _blocks(p.shape):
        update = _g64(p.grad[key], torch)
        if p.dim() == 2:
            update.mul_(r_row[key[0], None]).mul_(r_col[None, key[1]])
        else:
            denom = moments["exp_avg_sq"][key].double().clamp_min_(plan.eps).sqrt_().add_(plan.eps)
            update.div_(denom)
        # Algebraically the same decayed parameter update, without first
        # materializing an unrepresentable FP32 decay scratch.
        proposed = p[key].detach().to(dtype=torch.float64, copy=True,
                                     memory_format=torch.contiguous_format)
        proposed.mul_(1. - plan.lr * plan.wd).add_(update, alpha=-plan.lr)
        _checked_range(proposed, torch.finfo(p.dtype).max, torch, "parameter update")
        if commit:
            p[key].copy_(proposed)
        del update, proposed
    return moments


def _regular_step(plan, torch, *, commit):
    p, state = plan.param, plan.state
    g = p.grad.to(torch.float32)
    update = g.square()
    if p.dim() == 2:
        row_mean, col_mean = update.mean(dim=1), update.mean(dim=0)
        row = state["row"].clone() if state else torch.zeros_like(row_mean)
        col = state["col"].clone() if state else torch.zeros_like(col_mean)
        row.lerp_(row_mean, plan.weight)
        col.lerp_(col_mean, plan.weight)
        r_row = (row.clamp_min(plan.eps) / row.mean().clamp_min(plan.eps)).clamp_min_(plan.eps).rsqrt_()
        r_col = col.clamp_min(plan.eps).rsqrt_()
        update.copy_(g).mul_(r_row[:, None]).mul_(r_col[None, :])
        moments = {"row": row, "col": col}
    else:
        moment = state["exp_avg_sq"].clone() if state else torch.zeros_like(update)
        moment.lerp_(update, plan.weight)
        update.copy_(moment).clamp_min_(plan.eps).sqrt_().add_(plan.eps)
        torch.div(g, update, out=update)
        moments = {"exp_avg_sq": moment}
    if plan.wd:
        update.add_(p, alpha=plan.wd)
    if commit:
        p.add_(update, alpha=-plan.lr)
    else:
        # Exact native destination arithmetic, but in bounded temporary
        # blocks. Low-precision destinations may need this even for
        # otherwise ordinary FP32 moments.
        for key in _blocks(p.shape):
            proposed = p[key].detach().clone(memory_format=torch.contiguous_format)
            proposed.add_(update[key], alpha=-plan.lr)
            _checked_range(proposed, torch.finfo(p.dtype).max, torch, "parameter update")
            del proposed
    return moments


def _bounds(tensors, torch):
    """Batch scalar reductions per device; no full-size finite masks/copies."""
    groups = {}
    for index, tensor in enumerate(tensors):
        low, high = torch.aminmax(tensor.detach())
        groups.setdefault(tensor.device, []).append((index, low, high))
    result = [None] * len(tensors)
    for entries in groups.values():
        scalars = torch.stack([v for _, low, high in entries for v in (low, high)]).tolist()
        for offset, (index, _, _) in enumerate(entries):
            result[index] = (scalars[2 * offset], scalars[2 * offset + 1])
    return result


def adafactor_update(param_groups, states, torch):
    """Preflight active parameters and numerical-risk candidates, then apply."""
    plans, tensors, records = [], [], []
    seen = set()
    limit = torch.finfo(torch.float32).max
    tiny = torch.finfo(torch.float32).tiny
    for group in param_groups:
        validate_adafactor_group(group)
        for p in group["params"]:
            if p.grad is None or not p.numel():
                continue
            if id(p) in seen:
                raise ValueError("Adafactor duplicate active parameter")
            seen.add(id(p))
            grad = p.grad
            if (p.layout != torch.strided or grad.layout != torch.strided
                    or not p.is_floating_point() or not grad.is_floating_point()
                    or p.is_meta or grad.is_meta or p.device != grad.device or p.shape != grad.shape):
                raise RuntimeError("MemoryEfficientAdafactor requires matching dense real floating-point gradients")
            state = states.get(p, {})
            if not isinstance(state, dict):
                raise ValueError("Adafactor live state must be a mapping")
            shapes = {"row": (p.shape[0],), "col": (p.shape[1],)} if p.dim() == 2 else {"exp_avg_sq": p.shape}
            if state:
                if set(state) != {"step", *shapes}:
                    raise ValueError("Adafactor live moment/step keys differ")
                step = step_number(state["step"], "Adafactor live step", torch)
                for name, shape in shapes.items():
                    value = state[name]
                    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                            or value.layout != torch.strided or value.device != p.device or tuple(value.shape) != tuple(shape)):
                        raise ValueError(f"Adafactor live moment {name} shape/dtype/device differs")
            else:
                step = 0
            next_step = step_number(step + 1, "Adafactor live next step", torch)
            plan = _Plan(p, state, next_step, _weight(next_step, group["beta2_decay"]),
                         group["lr"], group["weight_decay"], group["eps"])
            plans.append(plan)
            start = len(tensors)
            tensors.extend([p, grad, *[state[name] for name in shapes if state]])
            records.append((start, len(tensors)))
    bounds = _bounds(tensors, torch)
    for plan, (start, end) in zip(plans, records):
        ranges = bounds[start:end]
        if any(not math.isfinite(lo) or not math.isfinite(hi) for lo, hi in ranges):
            raise ValueError("Adafactor parameter, gradient and moments must be finite")
        if any(lo < 0 for lo, _ in ranges[2:]):
            raise ValueError("Adafactor moments must be finite and non-negative")
        pmax, gmax = (max(abs(lo), abs(hi)) for lo, hi in ranges[:2])
        if gmax > limit:
            raise ValueError("Adafactor gradient exceeds finite FP32 range")
        square = gmax * gmax
        moment_max = max([square] + [hi for _, hi in ranges[2:]])
        reduction_size = max(plan.param.shape) if plan.param.dim() == 2 else 1
        update_bound = gmax / (plan.eps if plan.param.dim() == 2 else math.sqrt(plan.eps))
        scratch_bound = update_bound + plan.wd * pmax
        destination_bound = pmax + plan.lr * scratch_bound
        plan.wide = (moment_max * reduction_size > limit / 4 or scratch_bound > limit / 4
                     or plan.eps > limit / 4 or (plan.wd and pmax > limit / 4)
                     or (0 < plan.lr < tiny) or (0 < plan.wd < tiny))
        # All range-risk candidates are actually checked before the first
        # parameter/moment mutation. Ordinary bounds avoid an extra full
        # workspace/forward pass on the FP32 model.
        if plan.wide:
            _wide_step(plan, torch, commit=False)
        elif destination_bound > torch.finfo(plan.param.dtype).max / 4:
            try:
                _regular_step(plan, torch, commit=False)
            except (ValueError, OverflowError):
                plan.wide = True
                _wide_step(plan, torch, commit=False)
    for plan in plans:
        moments = (_wide_step if plan.wide else _regular_step)(plan, torch, commit=True)
        live = states[plan.param]
        if live:
            for key, value in moments.items():
                live[key].copy_(value)
        else:
            live.update(moments)
        live["step"] = plan.step

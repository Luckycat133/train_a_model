"""Numerical contracts for built-in optimizer and AMP checkpoint state.

No eager Torch import. Validate stored values before an optimizer loader casts
or installs them; reductions do not create a full-size converted moment.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Mapping

from .checkpoints import optimizer_state_groups

KNOWN_OPTIMIZERS = frozenset({"AdamW", "SGD", "MemoryEfficientAdafactor"})
_FP32_MAX = 3.4028234663852886e38
_FP32_TINY = 1.1754943508222875e-38
_INT32_MAX = 2**31 - 1


def _scalar(value, field, torch_module=None):
    tensor_type = getattr(torch_module, "Tensor", ())
    if isinstance(value, tensor_type):
        if (value.layout != torch_module.strided or value.is_meta
                or value.numel() != 1 or value.is_complex() or value.dtype == torch_module.bool):
            raise ValueError(f"{field} must be a finite real scalar")
        value = value.item()
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{field} must be a finite real scalar")
    return value


def _number(value, field, torch_module=None, *, low=0., high=None):
    value = _scalar(value, field, torch_module)
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{field} is outside its valid range")
    return value


def step_number(value, field, torch_module) -> int:
    value = _number(value, field, torch_module)
    if type(value) is float and not value.is_integer():
        raise ValueError(f"{field} must be a non-negative integer")
    return int(value)


def _adamw_step_number(value, field, torch_module, *, fp32_dispatch=False) -> int:
    number = step_number(value, field, torch_module)
    if isinstance(value, torch_module.Tensor):
        if tuple(value.shape) not in ((), (1,)):
            raise ValueError(f"{field} must be scalar")
        dtype = value.dtype
    else:
        dtype = torch_module.float64 if torch_module.get_default_dtype() == torch_module.float64 else torch_module.float32
    if dtype.is_floating_point:
        limit = int(2 / torch_module.finfo(dtype).eps)
    else:
        limit = torch_module.iinfo(dtype).max
    if fp32_dispatch:
        limit = min(limit, 2**24)
    # A retained counter must advance by exactly one in its storage dtype.
    # Otherwise an integer wraps or a float silently stops incrementing.
    if number >= limit:
        raise ValueError(f"{field} cannot increment exactly in its optimizer counter dtype")
    return number


def validate_scaler_scale(value) -> float:
    # GradScaler stores scale in FP32 and computes its reciprocal in FP32.
    scale = _number(value, "checkpoint scaler scale", low=1 / _FP32_MAX, high=_FP32_MAX)
    stored = struct.unpack("f", struct.pack("f", scale))[0]
    if not math.isfinite(stored) or stored < 1 / _FP32_MAX:
        raise ValueError("checkpoint scaler scale/reciprocal is not representable in FP32")
    return stored


def validate_scaler_state(state) -> None:
    if state is None or isinstance(state, Mapping) and not state:
        return  # legacy CPU / disabled scaler
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint scaler_state_dict must be a mapping")
    required = {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}
    if not required <= state.keys():
        raise ValueError("checkpoint scaler state is missing required fields")
    validate_scaler_scale(state["scale"])
    growth = _number(state["growth_factor"], "checkpoint scaler growth_factor", high=_FP32_MAX)
    backoff = _number(state["backoff_factor"], "checkpoint scaler backoff_factor")
    if growth <= 1 or not 0 < backoff < 1:
        raise ValueError("checkpoint scaler growth_factor must exceed one and backoff_factor must be between zero and one")
    interval, tracker = state["growth_interval"], state["_growth_tracker"]
    if (type(interval) is not int or not 1 <= interval <= _INT32_MAX
            or type(tracker) is not int or not 0 <= tracker < interval):
        raise ValueError("checkpoint scaler growth_interval/_growth_tracker are invalid")


def validate_finite_tensor(value, field, torch_module, *, shape=None, target_dtype=None,
                           nonnegative=False, cpu_only=False) -> None:
    """Check real dense moments/weights, including finite destination range.

    aminmax returns only two scalars (unlike a whole-tensor isfinite mask or
    FP32 conversion). Accept ordinary floating dtypes used by Inkcat.
    """
    if (not isinstance(value, torch_module.Tensor) or value.layout != torch_module.strided
            or value.is_meta or not value.is_floating_point()
            or (cpu_only and value.device.type != "cpu")
            or (shape is not None and tuple(value.shape) != tuple(shape))):
        raise ValueError(f"{field} shape/type mismatch; expected dense real floating tensor")
    if not value.numel():
        return
    with torch_module.no_grad():
        try:
            low, high = torch_module.aminmax(value.detach())
            low, high = float(low), float(high)
        except (RuntimeError, TypeError, NotImplementedError) as exc:
            raise ValueError(f"{field} has unsupported floating dtype/layout") from exc
    if not math.isfinite(low) or not math.isfinite(high) or nonnegative and low < 0:
        suffix = " and non-negative" if nonnegative else ""
        raise ValueError(f"{field} must be finite{suffix}")
    if target_dtype is not None:
        limit = torch_module.finfo(target_dtype).max
        if low < -limit or high > limit:
            raise ValueError(f"{field} exceeds finite {target_dtype} range")


def validate_adafactor_group(group) -> None:
    for name in ("lr", "weight_decay", "eps", "beta2_decay"):
        field = f"Adafactor {name}"
        value = _scalar(group.get(name), field)
        if name in ("lr", "weight_decay") and not 0 <= value <= _FP32_MAX:
            raise ValueError(f"{field} must be non-negative and representable in FP32")
        if name == "eps" and not _FP32_TINY <= value <= _FP32_MAX:
            raise ValueError("Adafactor eps must be positive and representable as normal FP32")
        if name == "beta2_decay" and value > 0:
            raise ValueError("Adafactor beta2_decay must be non-positive")


def _validate_group(group, kind, torch_module):
    if kind == "MemoryEfficientAdafactor":
        validate_adafactor_group(group)
        return
    for name in ("lr", "weight_decay"):
        _number(group.get(name), f"checkpoint optimizer {kind} {name}", torch_module)
    for name in ("maximize", "differentiable", "amsgrad", "nesterov"):
        if name in group and type(group[name]) is not bool:
            raise ValueError(f"checkpoint optimizer {kind} {name} must be bool")
    if kind == "AdamW":
        _number(group.get("eps"), "checkpoint optimizer AdamW eps", torch_module)
        betas = group.get("betas")
        if not isinstance(betas, (list, tuple)) or len(betas) != 2:
            raise ValueError("checkpoint optimizer AdamW betas must contain two scalars")
        for beta in betas:
            if _number(beta, "checkpoint optimizer AdamW betas", torch_module) >= 1:
                raise ValueError("checkpoint optimizer AdamW betas must be less than one")
        if "amsgrad" not in group:
            raise ValueError("checkpoint optimizer AdamW is missing amsgrad")
    else:
        momentum = _number(group.get("momentum"), "checkpoint optimizer SGD momentum", torch_module)
        # Torch accepts signed dampening; preserve that legacy contract.
        dampening = _number(group.get("dampening"), "checkpoint optimizer SGD dampening", torch_module, low=None)
        if group.get("nesterov", False) and (momentum <= 0 or dampening != 0):
            raise ValueError("checkpoint optimizer SGD nesterov requires positive momentum and zero dampening")


def live_parameter_layout(saved, optimizer):
    groups = optimizer_state_groups(saved)
    if [len(g["params"]) for g in groups] != [len(g["params"]) for g in optimizer.param_groups]:
        raise ValueError("checkpoint optimizer parameter groups differ")
    return {param_id: (tuple(param.shape), param.dtype)
            for saved_group, live_group in zip(groups, optimizer.param_groups)
            for param_id, param in zip(saved_group["params"], live_group["params"])}


def named_parameter_layout(payload, expected_shapes, torch_module):
    """Use saved name binding without allocating decoder parameters."""
    if "optimizer_param_names" not in payload:
        return None  # positional legacy topology verified at live restore
    groups = optimizer_state_groups(payload["optimizer_state_dict"])
    names = payload["optimizer_param_names"]
    if (not isinstance(names, list) or len(names) != len(groups)
            or any(not isinstance(n, list) or len(n) != len(g["params"])
                   for n, g in zip(names, groups))):
        raise ValueError("checkpoint optimizer parameter name/order differs")
    layout = {}
    seen = set()
    for group, group_names in zip(groups, names):
        for param_id, name in zip(group["params"], group_names):
            if not isinstance(name, str) or name not in expected_shapes or name in seen:
                raise ValueError("checkpoint optimizer parameter name/order differs")
            seen.add(name)
            layout[param_id] = (expected_shapes[name], torch_module.float32)
    return layout


def validate_optimizer_snapshot(saved, kind, torch_module, *, layout=None, cpu_only=False) -> None:
    """Validate known optimizer group settings and initialized state records.

    Empty per-parameter state is legitimate lazy initialization. Unrecognized
    external implementations keep the existing positional/shape checks.
    """
    if kind not in KNOWN_OPTIMIZERS:
        return
    groups = optimizer_state_groups(saved)
    for group in groups:
        _validate_group(group, kind, torch_module)
        for param_id in group["params"]:
            state = saved["state"].get(param_id)
            if not state:
                continue
            shape, dtype = layout[param_id] if layout is not None else (None, torch_module.float32)
            prefix = f"checkpoint optimizer {kind} state for parameter {param_id}"
            if kind == "AdamW":
                required = {"step", "exp_avg", "exp_avg_sq"}
                if group["amsgrad"]:
                    required.add("max_exp_avg_sq")
                if not required <= state.keys():
                    raise ValueError(f"{prefix} missing required moments/step")
                _adamw_step_number(state["step"], f"{prefix} step", torch_module,
                                   fp32_dispatch=bool(group.get("fused") or group.get("capturable")))
                expected = shape if shape is not None else getattr(state["exp_avg"], "shape", None)
                keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                for key in keys:
                    if key in state:
                        validate_finite_tensor(state[key], f"{prefix} {key}", torch_module,
                                               shape=expected, target_dtype=dtype,
                                               nonnegative=key != "exp_avg", cpu_only=cpu_only)
            elif kind == "SGD":
                if "momentum_buffer" in state:
                    validate_finite_tensor(state["momentum_buffer"], f"{prefix} momentum_buffer",
                                           torch_module, shape=shape, target_dtype=dtype, cpu_only=cpu_only)
            else:
                matrix = len(shape) == 2 if shape is not None else "row" in state or "col" in state
                moments = {"row": (shape[0],) if shape is not None else None,
                           "col": (shape[1],) if shape is not None else None} if matrix else {"exp_avg_sq": shape}
                if set(state) != {"step", *moments}:
                    raise ValueError(f"{prefix} keys differ")
                step_number(state["step"], f"{prefix} step", torch_module)
                for key, expected in moments.items():
                    if matrix and expected is None and getattr(state[key], "ndim", None) != 1:
                        raise ValueError(f"{prefix} {key} shape/type mismatch")
                    validate_finite_tensor(state[key], f"{prefix} {key}", torch_module,
                                           shape=expected, target_dtype=torch_module.float32,
                                           nonnegative=True, cpu_only=cpu_only)


def declared_optimizer_kind(config):
    kind = config.get("optimizer_impl")
    requested = config.get("optimizer")
    fallback = {"adamw": "AdamW", "sgd": "SGD", "adafactor": "MemoryEfficientAdafactor"}.get(requested)
    if kind is None:
        return fallback
    if not isinstance(kind, str):
        raise ValueError("checkpoint optimizer implementation must be a string")
    if fallback is not None and kind != fallback:
        raise ValueError(f"checkpoint optimizer implementation differs from {fallback}")
    if requested == "adamw8bit" and kind not in ("AdamW8bit", "MemoryEfficientAdafactor"):
        raise ValueError("checkpoint optimizer implementation is not an adamw8bit or Adafactor implementation")
    return kind

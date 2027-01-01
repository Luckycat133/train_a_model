"""Single-device Torch runtime policy, with no Torch import at module load."""
from __future__ import annotations

import contextlib
import re

_CUDA_RE = re.compile(r"cuda(?::(0|[1-9][0-9]*))?")


def is_cuda_device(device) -> bool:
    return bool(_CUDA_RE.fullmatch(str(device)))


def is_mps_device(device) -> bool:
    return str(device) in ("mps", "mps:0")


def _mps_is_available(torch_module) -> bool:
    backends = getattr(torch_module, "backends", None)
    mps = getattr(backends, "mps", None)
    return bool(mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available())


def resolve_device(device, torch_module, *, allow_mps: bool = False) -> str:
    """Pin an explicit accelerator once; never silently downgrade explicit CUDA/MPS."""
    requested = str(device)
    if requested in ("cpu", "cpu:0"):
        return "cpu"
    if requested == "auto":
        if torch_module is not None and torch_module.cuda.is_available():
            requested = "cuda"
        elif allow_mps and torch_module is not None and _mps_is_available(torch_module):
            return "mps"
        else:
            return "cpu"
    if allow_mps and is_mps_device(requested):
        if torch_module is None or not _mps_is_available(torch_module):
            raise RuntimeError(f"MPS device {requested!r} requested but MPS is unavailable")
        return "mps"
    match = _CUDA_RE.fullmatch(requested)
    if match is None:
        supported = "auto, cpu, mps, cuda or cuda:N" if allow_mps else "auto, cpu, cuda or cuda:N"
        raise ValueError(f"unsupported device {requested!r}; use {supported}")
    if torch_module is None or not torch_module.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested but CUDA is unavailable")
    index = int(match.group(1)) if match.group(1) is not None else torch_module.cuda.current_device()
    if not 0 <= index < torch_module.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable")
    return f"cuda:{index}"


def resolve_compute_precision(precision, device: str) -> str:
    """FP16 autocast on CUDA by default, explicit no-autocast FP32 on CPU/MPS."""
    cuda = is_cuda_device(device)
    if precision is None or precision == "auto":
        return "fp16" if cuda else "fp32"
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"unsupported runtime precision {precision!r}; use fp16 or fp32")
    if precision == "fp16" and not cuda:
        if is_mps_device(device):
            raise ValueError("fp16 autocast is unsupported by the current MPS runner; use fp32")
        raise ValueError("fp16 autocast is unsupported by the current CPU runner; use fp32")
    return precision


def autocast_context(torch_module, device, *, use_amp: bool):
    """Explicitly enable CUDA AMP or disable ambient autocast in FP32 mode."""
    device_type = "cuda" if is_cuda_device(device) else ("mps" if is_mps_device(device) else "cpu")
    if use_amp and device_type != "cuda":
        raise ValueError("FP16 AMP requires CUDA")
    factory = getattr(torch_module, "autocast", None)
    if factory is None:
        factory = getattr(getattr(torch_module, "amp", None), "autocast", None)
    if factory is not None:
        if device_type == "mps":
            mode = getattr(getattr(torch_module, "amp", None), "autocast_mode", None)
            available = getattr(mode, "is_autocast_available", None)
            if callable(available) and not available("mps"):
                return contextlib.nullcontext()
        if use_amp:
            return factory(device_type, dtype=torch_module.float16, enabled=True)
        return factory(device_type, enabled=False)
    if use_amp:
        return torch_module.cuda.amp.autocast(dtype=torch_module.float16, enabled=True)
    # A shape-only injected backend may not implement autocast. Real supported
    # Torch versions provide torch.autocast even on CPU.
    return contextlib.nullcontext()


def runtime_metadata(torch_module, device: str, precision: str) -> dict:
    cuda = is_cuda_device(device)
    mps = is_mps_device(device)
    return {
        "device": device, "device_type": "cuda" if cuda else ("mps" if mps else "cpu"),
        "device_index": int(device.split(":", 1)[1]) if cuda else (0 if mps else None),
        "gpu_name": torch_module.cuda.get_device_name(device) if cuda else ("mps" if mps else "cpu"),
        "compute_capability": list(torch_module.cuda.get_device_capability(device)) if cuda else None,
        "device_total_memory_mb": torch_module.cuda.get_device_properties(device).total_memory / (1024 ** 2) if cuda else None,
        "precision": precision, "compute_precision": precision,
        "amp_enabled": cuda and precision == "fp16",
        "peak_vram_scope": "process_device_peak_allocated" if cuda else None,
        "vram_unit": "MiB",
    }


def peak_allocated_mib(torch_module, device: str) -> float:
    return torch_module.cuda.max_memory_allocated(device) / (1024 ** 2) if is_cuda_device(device) else 0.0


def reset_device_peak(torch_module, device: str) -> None:
    if is_cuda_device(device):
        torch_module.cuda.synchronize(device)
        torch_module.cuda.reset_peak_memory_stats(device)


def optimizer_dispatch_groups(optimizer):
    """Capture construction-time device dispatch flags, without holding parameters."""
    return [{key: group[key] for key in ("fused", "foreach", "capturable") if key in group}
            for group in optimizer.param_groups]


def optimizer_state_for_device(saved, optimizer, torch_module, *, dispatch_groups=None):
    """Keep current built-in optimizer dispatch options, not a saved GPU's flags.

    Param ordering and state shapes are validated separately by the checkpoint
    contract. The original state mapping is not mutated. Algorithmic settings
    such as betas, decay and LR still restore from the checkpoint.
    """
    optim = getattr(torch_module, "optim", None)
    builtin_types = tuple(kind for kind in (getattr(optim, "AdamW", None), getattr(optim, "SGD", None))
                          if isinstance(kind, type))
    if type(optimizer) not in builtin_types:
        return saved
    groups = []
    current_groups = dispatch_groups if dispatch_groups is not None else optimizer.param_groups
    for saved_group, live_group in zip(saved["param_groups"], current_groups):
        group = dict(saved_group)
        for key in ("fused", "foreach", "capturable"):
            if key in live_group:
                group[key] = live_group[key]
            else:
                group.pop(key, None)
        groups.append(group)
    return {**saved, "param_groups": groups}

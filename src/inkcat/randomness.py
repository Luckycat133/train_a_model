"""RNG continuity and sampling isolation for the single-device Inkcat runner.

Pure stdlib at import time. Torch is supplied only by numerical callers.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
from collections.abc import Mapping

from .device_runtime import is_cuda_device

RNG_SCHEMA = "inkcat-rng-state-v1"
SAMPLING_SEED_BASIS = "sha256_seed_namespace_payload_v1"
_MAX_STATE_BYTES = 1024 * 1024


def validate_seed(seed) -> int:
    if type(seed) is not int or not -(2**63) <= seed <= 2**64 - 1:
        raise ValueError("seed must be an integer in the supported Torch seed range [-2**63, 2**64-1]")
    return seed


def derive_seed(seed: int, purpose: str, *parts) -> int:
    """Stable unsigned 64-bit sub-seed, independent of Python hash randomization."""
    validate_seed(seed)
    encoded = json.dumps([seed, purpose, *parts], ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _has_rng_api(torch_module) -> bool:
    # Shape-only test backends deliberately do not implement numerical RNG.
    return all(callable(getattr(torch_module, name, None)) for name in ("Generator", "get_rng_state", "set_rng_state"))


def capture_rng_state(torch_module, device: str):
    """Snapshot Python, CPU Torch and ONLY the selected CUDA generator."""
    if not _has_rng_api(torch_module):
        return None
    return {
        "schema_version": RNG_SCHEMA,
        "torch_version": str(getattr(torch_module, "__version__", "unknown")),
        "device": str(device),
        "python": random.getstate(),
        "torch_cpu": torch_module.get_rng_state().clone(),
        "torch_cuda": torch_module.cuda.get_rng_state(device).clone() if is_cuda_device(device) else None,
    }


def _validate_byte_state(value, torch_module, label: str) -> None:
    if (not isinstance(value, torch_module.Tensor) or value.dtype != torch_module.uint8
            or value.device.type != "cpu" or value.layout != torch_module.strided or value.ndim != 1
            or not value.is_contiguous() or not 0 < value.numel() <= _MAX_STATE_BYTES):
        raise ValueError(f"invalid RNG {label} state: expected a bounded contiguous CPU byte tensor")


def validate_rng_state(state, torch_module, device: str, *, saved_device=None) -> str:
    """Preflight checkpoint RNGs using temporary generators, never live state."""
    if (not isinstance(state, Mapping) or state.get("schema_version") != RNG_SCHEMA
            or set(state) != {"schema_version", "torch_version", "device", "python", "torch_cpu", "torch_cuda"}):
        raise ValueError("invalid checkpoint RNG state schema")
    recorded_version = state["torch_version"]
    if not isinstance(recorded_version, str) or not recorded_version:
        raise ValueError("invalid checkpoint RNG Torch version")
    current_version = str(getattr(torch_module, "__version__", "unknown"))
    version_changed = recorded_version != current_version
    recorded = state["device"]
    if (not isinstance(recorded, str) or (recorded != "cpu" and (not is_cuda_device(recorded) or ":" not in recorded))
            or (saved_device is not None and recorded != saved_device)):
        raise ValueError("invalid checkpoint RNG device declaration")
    python_state = state["python"]
    if not isinstance(python_state, tuple) or len(python_state) != 3 or type(python_state[0]) is not int:
        raise ValueError("invalid checkpoint Python RNG state")
    try:
        cache = python_state[2]
        if cache is not None and (type(cache) not in (float, int) or not math.isfinite(cache)):
            raise ValueError("invalid Gaussian cache")
        random.Random(0).setstate(python_state)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid checkpoint Python RNG state") from exc
    cpu = state["torch_cpu"]
    _validate_byte_state(cpu, torch_module, "CPU")
    try:
        torch_module.Generator(device="cpu").set_state(cpu)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("invalid checkpoint CPU RNG state") from exc
    saved_cuda = is_cuda_device(recorded)
    current_cuda = is_cuda_device(device)
    cuda = state["torch_cuda"]
    if saved_cuda:
        _validate_byte_state(cuda, torch_module, "CUDA")
    elif cuda is not None:
        raise ValueError("invalid checkpoint RNG CUDA state for a CPU checkpoint")
    if saved_cuda and current_cuda:
        try:
            torch_module.Generator(device=device).set_state(cuda)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("invalid checkpoint selected CUDA RNG state") from exc
        if recorded != str(device):
            return "restored_cuda_index_changed"
        return "restored_rng_runtime_version_changed" if version_changed else "restored_cpu_python_selected_cuda"
    if saved_cuda != current_cuda:
        return "partial_rng_cross_device"
    return "restored_rng_runtime_version_changed" if version_changed else "restored_cpu_python"


def _apply_rng_state(state, torch_module, device: str) -> None:
    if state is None:
        return
    torch_module.set_rng_state(state["torch_cpu"])
    if is_cuda_device(device) and state["torch_cuda"] is not None:
        torch_module.cuda.set_rng_state(state["torch_cuda"], device=device)
    random.setstate(state["python"])


def restore_rng_state(state, torch_module, device: str) -> None:
    """Apply validated state, restoring the prior local generators if application fails."""
    if state is None:
        return
    prior = capture_rng_state(torch_module, device)
    try:
        _apply_rng_state(state, torch_module, device)
    except BaseException as exc:
        try:
            _apply_rng_state(prior, torch_module, device)
        except BaseException as rollback_error:
            raise RuntimeError(f"RNG restore failed and prior local RNG rollback also failed: {rollback_error}") from exc
        raise


def make_generator(torch_module, device: str, seed: int):
    validate_seed(seed)
    if not _has_rng_api(torch_module):
        return None
    return torch_module.Generator(device=device).manual_seed(seed)


@contextlib.contextmanager
def seeded_rng_scope(torch_module, device: str, seed: int):
    """Temporarily seed local Python/CPU/selected CUDA RNGs and always restore."""
    seed = validate_seed(seed)
    prior = capture_rng_state(torch_module, device)
    py_prior = random.getstate()
    try:
        random.seed(seed)
        if prior is None:
            # Numerical-boundary test doubles only; supported Torch provides
            # the generator API. Real execution never seeds every GPU.
            torch_module.manual_seed(seed)
        else:
            torch_module.set_rng_state(make_generator(torch_module, "cpu", seed).get_state())
            if is_cuda_device(device):
                torch_module.cuda.set_rng_state(make_generator(torch_module, device, seed).get_state(), device=device)
        yield
    finally:
        if prior is None:
            random.setstate(py_prior)
        else:
            _apply_rng_state(prior, torch_module, device)

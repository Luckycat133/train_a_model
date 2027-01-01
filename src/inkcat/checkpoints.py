"""Pure-standard-library checkpoint identity and resume contracts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

from .config import BUILTIN_MODEL_PRESETS, model_spec_payload

CHECKPOINT_SCHEMA = "inkcat-t4-checkpoint-v1"
_CHECKPOINT_RE = re.compile(r"checkpoint_step_([0-9]+)\.pt")


def checkpoint_filename_step(path: Path | str) -> Optional[int]:
    match = _CHECKPOINT_RE.fullmatch(Path(path).name)
    return int(match.group(1)) if match else None


def validate_step(step, path: Path | str) -> int:
    if type(step) is not int or step < 0:
        raise ValueError(f"{path}: checkpoint step must be a non-negative integer")
    named_step = checkpoint_filename_step(path)
    if named_step is not None and named_step != step:
        raise ValueError(f"{path}: checkpoint filename step {named_step} differs from payload step {step}")
    return step


def checkpoint_candidates(directory: Path | str) -> list[tuple[int, Path]]:
    """List committed files by numeric step; refuse ambiguous/broken names.

    A corrupt latest name must not silently downgrade resume to an older model.
    Temporary files and unrelated paths are never treated as checkpoints.
    """
    directory = Path(directory)
    try:
        info = directory.stat()
    except FileNotFoundError:
        if directory.is_symlink():
            raise ValueError(f"{directory}: checkpoint directory symlink target is missing")
        return []
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(f"{directory}: checkpoint path is not a directory")
    candidates: dict[int, Path] = {}
    for path in sorted(directory.iterdir()):
        step = checkpoint_filename_step(path)
        if step is None:
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError(f"{path}: checkpoint must be a nonempty regular file (not a symlink)")
        if step in candidates:
            raise ValueError(f"duplicate checkpoint step {step}: {candidates[step]} and {path}")
        candidates[step] = path
    return sorted(candidates.items())


def validate_model_state_shapes(saved, expected_shapes) -> None:
    """Check exact model keys and shapes without allocating a decoder."""
    if not isinstance(saved, Mapping):
        raise ValueError("checkpoint model state must be a mapping")
    missing = sorted(str(k) for k in expected_shapes.keys() - saved.keys())
    unexpected = sorted(str(k) for k in saved.keys() - expected_shapes.keys())
    if missing or unexpected:
        raise ValueError(f"checkpoint model state mismatch: missing={missing}, unexpected={unexpected}")
    for name, value in saved.items():
        shape = getattr(value, "shape", None)
        if shape is None or tuple(shape) != tuple(expected_shapes[name]):
            raise ValueError(f"checkpoint model state shape mismatch for {name}: {shape}, expected {expected_shapes[name]}")


def validate_model_state(saved, current) -> None:
    validate_model_state_shapes(saved, {name: value.shape for name, value in current.items()})


def validate_model_spec_declaration(declared, spec, path) -> None:
    expected = model_spec_payload(spec)
    if not isinstance(declared, Mapping) or set(declared) != set(expected):
        raise ValueError(f"{path}: checkpoint model spec fields differ from requested model")
    for name, target in expected.items():
        value = declared[name]
        if name == "languages" and isinstance(value, (tuple, list)):
            value = list(value)
        if type(value) is not type(target) or value != target:
            raise ValueError(f"{path}: checkpoint model spec {name} {value!r} differs from {target!r}")


def legacy_custom_preset_alias(declared, spec_name, has_spec) -> bool:
    # Older programmatic runners mislabeled custom specs as the 500M preset.
    # Only the explicit custom-spec caller may use this shape-checked legacy path.
    return (not has_spec and spec_name not in BUILTIN_MODEL_PRESETS
            and declared == "inkcat-0.2-t4-500m")


def optimizer_state_groups(state) -> list:
    if not isinstance(state, Mapping) or not isinstance(state.get("state"), Mapping):
        raise ValueError("checkpoint optimizer_state_dict must contain state and param_groups")
    groups = state.get("param_groups")
    if not isinstance(groups, list) or any(
        not isinstance(group, Mapping) or not isinstance(group.get("params"), (tuple, list))
        for group in groups
    ):
        raise ValueError("checkpoint optimizer_state_dict has invalid param_groups")
    params = [param for group in groups for param in group["params"]]
    if any(type(param) is not int or param < 0 for param in params) or len(params) != len(set(params)):
        raise ValueError("checkpoint optimizer_state_dict has invalid or duplicate parameter IDs")
    known = set(params)
    for param_id, param_state in state["state"].items():
        if type(param_id) is not int or param_id not in known:
            raise ValueError(f"checkpoint optimizer state has unknown parameter ID {param_id!r}")
        if not isinstance(param_state, Mapping):
            raise ValueError(f"checkpoint optimizer state for parameter {param_id} must be a mapping")
    return groups


def optimizer_parameter_names(model, optimizer):
    """Bind optimizer slots to model parameters, including same-shaped slots."""
    named_parameters = getattr(model, "named_parameters", None)
    if not callable(named_parameters):
        return None
    names = {id(param): name for name, param in named_parameters()}
    groups = []
    seen = set()
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group["params"]:
            identity = id(parameter)
            if identity not in names or identity in seen:
                raise ValueError("optimizer parameter must belong to the model exactly once")
            seen.add(identity)
            group_names.append(names[identity])
        groups.append(group_names)
    return groups


def _validate_optimizer_shapes(saved_state, saved_groups, optimizer) -> None:
    # Torch serializes parameter IDs positionally; they need not match the
    # freshly constructed optimizer's IDs. Match group/member order instead.
    parameter_shapes = {
        param_id: tuple(param.shape)
        for saved_group, live_group in zip(saved_groups, optimizer.param_groups)
        for param_id, param in zip(saved_group["params"], live_group["params"])
    }
    dense_moments = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "state1", "state2"}
    for param_id, param_state in saved_state["state"].items():
        expected = parameter_shapes[param_id]
        for key, value in param_state.items():
            if key in dense_moments:
                shape = expected
            elif key in ("row", "col"):
                if len(expected) != 2:
                    raise ValueError(f"checkpoint optimizer state {key} requires a matrix for parameter {param_id}")
                shape = (expected[0 if key == "row" else 1],)
            elif key == "step":
                actual = getattr(value, "shape", None)
                if actual is not None:
                    valid = tuple(actual) in ((), (1,))
                else:
                    valid = (
                        (type(value) is int and value >= 0)
                        or (type(value) is float and math.isfinite(value) and value >= 0)
                    )
                if not valid:
                    raise ValueError(f"checkpoint optimizer state step for parameter {param_id} must be scalar")
                continue
            else:
                # Scalar counters, quantization maps/block statistics, and
                # optimizer-specific extra fields are not dense moments.
                continue
            actual = getattr(value, "shape", None)
            # Older quantized buffers may be flattened. Their element count
            # must still be exactly that of the parameter.
            allowed = {shape}
            if key in ("state1", "state2"):
                allowed.add((math.prod(shape),))
            if actual is None or tuple(actual) not in allowed:
                raise ValueError(
                    f"checkpoint optimizer state shape mismatch for parameter {param_id} {key}: "
                    f"{actual}, expected {shape}"
                )


def validate_training_header(payload, path, config, *, expected_model_spec=None, warn_legacy=True) -> int:
    """Validate the full-state envelope without creating a model/optimizer."""
    if not isinstance(payload, Mapping) or payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: unsupported training checkpoint schema; use a full {CHECKPOINT_SCHEMA} checkpoint")
    step = validate_step(payload.get("step"), path)
    saved_config = payload.get("config")
    if not isinstance(saved_config, Mapping):
        raise ValueError(f"{path}: checkpoint is missing training config")
    for name in ("model_preset", "stage", "optimizer"):
        if saved_config.get(name) != getattr(config, name):
            if (name == "model_preset" and getattr(config, "model_spec", None) is not None
                    and legacy_custom_preset_alias(saved_config.get(name), config.model_preset, "model_spec" in payload)):
                if warn_legacy:
                    warnings.warn("legacy custom checkpoint used the 500M preset alias; checking actual tensor shapes",
                                  RuntimeWarning, stacklevel=2)
            else:
                raise ValueError(f"{path}: checkpoint {name} {saved_config.get(name)!r} differs from {getattr(config, name)!r}")
    expected_model_spec = expected_model_spec or getattr(config, "model_spec", None)
    if "model_spec" in payload and expected_model_spec is not None:
        validate_model_spec_declaration(payload["model_spec"], expected_model_spec, path)
    if "optimizer_state_dict" not in payload:
        raise ValueError(f"{path}: checkpoint is missing optimizer_state_dict")
    optimizer_state_groups(payload["optimizer_state_dict"])
    meta = payload.get("meta", {})
    if not isinstance(meta, Mapping) or ("step" in meta and (type(meta["step"]) is not int or meta["step"] != step)):
        raise ValueError(f"{path}: invalid checkpoint step metadata")
    if "progress_ledger" in meta:
        ledger, settings = meta["progress_ledger"], saved_config.get("update_settings")
        if (not isinstance(ledger, Mapping) or not isinstance(settings, Mapping)
                or type(ledger.get("micro_batch")) is not int or type(ledger.get("grad_accum")) is not int
                or ledger["micro_batch"] != settings.get("micro_batch_size")
                or ledger["grad_accum"] != settings.get("grad_accum_steps")):
            raise ValueError(f"{path}: checkpoint progress ledger differs from saved update settings")
    if payload.get("scaler_state_dict") is not None and not isinstance(payload["scaler_state_dict"], Mapping):
        raise ValueError(f"{path}: invalid scaler_state_dict")
    if saved_config.get("compute_precision") not in (None, "fp16", "fp32"):
        raise ValueError("checkpoint compute_precision is invalid")
    return step


def validate_training_payload(payload, path, config, model_state, optimizer, *, parameter_names=None,
                              expected_model_spec=None, warn_legacy=True) -> int:
    """Validate a full training resume against the actual live parameter topology."""
    step = validate_training_header(payload, path, config, expected_model_spec=expected_model_spec,
                                    warn_legacy=warn_legacy)
    saved_config = payload["config"]
    if "optimizer_impl" in saved_config and saved_config["optimizer_impl"] != type(optimizer).__name__:
        raise ValueError(f"{path}: checkpoint optimizer implementation differs from {type(optimizer).__name__}")
    saved_groups = optimizer_state_groups(payload["optimizer_state_dict"])
    # The old in-memory optimizer state may itself be damaged by a failed
    # update. A valid checkpoint must be able to replace it; only compare the
    # live parameter topology, not its potentially corrupt moment buffers.
    current_groups = optimizer.param_groups
    if [len(g["params"]) for g in saved_groups] != [len(g["params"]) for g in current_groups]:
        raise ValueError(f"{path}: checkpoint optimizer parameter groups differ")
    _validate_optimizer_shapes(payload["optimizer_state_dict"], saved_groups, optimizer)
    if "optimizer_param_names" in payload:
        if parameter_names is None or payload["optimizer_param_names"] != parameter_names:
            raise ValueError(f"{path}: checkpoint optimizer parameter name/order differs")
    elif parameter_names is not None:
        warnings.warn("legacy checkpoint has no optimizer parameter-name binding; checked positional group/shape only",
                      RuntimeWarning, stacklevel=2)
    # Before optimizer_impl was recorded, adamw8bit could have meant either
    # bitsandbytes or the built-in Adafactor fallback. Do not cross those states.
    if saved_config.get("optimizer") == "adamw8bit" and "optimizer_impl" not in saved_config:
        states = [state for state in payload["optimizer_state_dict"]["state"].values() if state]
        if states:
            is_factored = all(set(state) in ({"step", "row", "col"}, {"step", "exp_avg_sq"}) for state in states)
            is_quantized = all("state1" in state and "state2" in state for state in states)
            impl = type(optimizer).__name__
            if not ((is_factored and not is_quantized and impl == "MemoryEfficientAdafactor")
                    or (is_quantized and not is_factored and impl == "AdamW8bit")):
                raise ValueError(f"{path}: legacy adamw8bit checkpoint optimizer implementation cannot be verified as {impl}")
    validate_model_state(payload.get("model_state_dict"), model_state)
    return step


def sha256_file(path: Path | str, *, expected_size: Optional[int] = None) -> str:
    digest = hashlib.sha256()
    path = Path(path)
    def signature(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    with path.open("rb") as handle:
        initial = os.fstat(handle.fileno())
        if expected_size is not None and initial.st_size != expected_size:
            raise ValueError(f"{path}: training data size changed before checkpoint fingerprinting")
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
        if signature(initial) != signature(os.fstat(handle.fileno())) or signature(initial) != signature(path.stat()):
            raise ValueError(f"{path}: training data changed during checkpoint fingerprinting")
    return digest.hexdigest()


def sft_feature_sha256(features: list[dict]) -> str:
    """Bind the ordered encoded training targets, independent of JSONL formatting."""
    digest = hashlib.sha256()
    for feature in features:
        digest.update(json.dumps([feature["input_ids"], feature["labels"]], separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resume_progress(restored: dict, *, seed: int, cursor_key: str, context: dict) -> tuple[int, int, int]:
    """Require actual persisted runner progress; never guess cursor from step."""
    step = restored["step"]
    meta = restored.get("meta")
    if not isinstance(meta, Mapping):
        raise ValueError("checkpoint has no runner progress metadata")
    for field in ("step", cursor_key, "tokens_seen", "seed"):
        value = meta.get(field)
        if type(value) is not int or (field != "seed" and value < 0):
            raise ValueError(f"checkpoint is missing valid runner metadata {field!r}")
    if meta["step"] != step:
        raise ValueError("checkpoint runner metadata step differs from saved step")
    if meta["seed"] != seed:
        raise ValueError(f"checkpoint seed {meta['seed']} differs from requested seed {seed}")
    if step > 0 and (meta[cursor_key] == 0 or meta["tokens_seen"] == 0):
        raise ValueError("checkpoint has a positive step but no consumed training data")
    if step == 0 and (meta[cursor_key] != 0 or meta["tokens_seen"] != 0):
        raise ValueError("checkpoint step zero has nonzero committed cursor or target count")
    old_context = meta.get("resume_context")
    if old_context is None:
        warnings.warn(
            "legacy checkpoint has no dataset fingerprint; verified saved cursor and seed only",
            RuntimeWarning, stacklevel=2,
        )
    elif old_context != context:
        changed = sorted(k for k in context if not isinstance(old_context, Mapping) or old_context.get(k) != context[k])
        raise ValueError(f"checkpoint resume data/window configuration differs: {', '.join(changed) or 'resume_context'}")
    return step, meta[cursor_key], meta["tokens_seen"]

"""Validated weight-only artifacts and bounded, failure-aware FP16 publication.

No Torch dependency at import time. Resume remains a separate full-state contract.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .checkpoints import (CHECKPOINT_SCHEMA, legacy_custom_preset_alias, validate_model_spec_declaration,
                          validate_model_state_shapes, validate_step)
from .config import ModelSpec, decoder_parameter_shapes, model_spec_payload
from .data import parse_strict_json
from .evaluation import reject_report_input_alias

FP16_SCHEMA = "inkcat-0.2-fp16-v1"
FP16_SIDECAR_SCHEMA = "inkcat-0.2-fp16-sidecar-v1"
_IDENTITY_BASES = frozenset({"shape_only_legacy", "declared_preset_and_shape", "model_spec_and_shape"})
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class ArtifactSnapshot:
    """Check a single regular artifact identity before/after reads and publication."""
    def __init__(self, path: Path | str, *, reject_symlink: bool = False):
        self.path = Path(path)
        self.reject_symlink = reject_symlink
        if reject_symlink and self.path.is_symlink():
            raise ValueError(f"refusing to manifest symlink: {self.path}")
        self.info = self.path.stat()
        if not stat.S_ISREG(self.info.st_mode) or self.info.st_size <= 0:
            raise ValueError(f"{self.path}: checkpoint must be a nonempty regular file")

    def check(self, info=None) -> None:
        if self.reject_symlink and self.path.is_symlink():
            raise ValueError(f"{self.path}: checkpoint changed to a symlink")
        try:
            current = self.path.stat() if info is None else info
        except FileNotFoundError as exc:
            raise ValueError(f"{self.path}: checkpoint changed or disappeared") from exc
        if _signature(current) != _signature(self.info):
            raise ValueError(f"{self.path}: checkpoint changed after opening the snapshot")

    def zip_serialized(self) -> bool:
        self.check()
        with self.path.open("rb") as handle:
            self.check(os.fstat(handle.fileno()))
            magic = handle.read(4)
            self.check(os.fstat(handle.fileno()))
        self.check()
        return magic == b"PK\x03\x04"

    def sha256(self) -> str:
        digest = hashlib.sha256()
        self.check()
        with self.path.open("rb") as handle:
            self.check(os.fstat(handle.fileno()))
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            self.check(os.fstat(handle.fileno()))
        self.check()
        return digest.hexdigest()


def checkpoint_tokenizer_hash(payload) -> Optional[str]:
    """Read all known tokenizer identity slots and reject contradictory declarations."""
    if not isinstance(payload, Mapping):
        return None
    meta = payload.get("meta")
    meta = meta if isinstance(meta, Mapping) else {}
    context = meta.get("resume_context")
    context = context if isinstance(context, Mapping) else {}
    values = [container["tokenizer_sha256"] for container in (payload, meta, context)
              if "tokenizer_sha256" in container and container["tokenizer_sha256"] is not None]
    if any(not isinstance(value, str) or not _SHA256_RE.fullmatch(value) for value in values):
        raise ValueError("checkpoint tokenizer_sha256 must be a lowercase SHA-256 digest")
    if len(set(values)) > 1:
        raise ValueError("checkpoint has conflicting tokenizer identity declarations")
    return values[0] if values else None


def verify_tokenizer_hash(saved: Optional[str], current: Optional[str]) -> bool:
    if saved is not None and current is not None and saved != current:
        raise ValueError("checkpoint tokenizer identity differs from the requested tokenizer")
    return saved is not None and saved == current


@dataclass
class WeightArtifact:
    snapshot: ArtifactSnapshot
    state: Mapping
    source_format: str
    step: Optional[int]
    identity_basis: str
    tokenizer_sha256: Optional[str]
    origin_identity_basis: str
    origin_format: str

    def check(self) -> None:
        self.snapshot.check()


def load_weight_artifact(checkpoint: Path | str, spec: ModelSpec, torch_module, *, allow_raw=True) -> WeightArtifact:
    """Safely load only the validated state reference; don't retain optimizer/scaler payloads."""
    snapshot = ArtifactSnapshot(checkpoint)
    # torch.save's ZIP layout supports mapping CPU storages without eagerly
    # copying the full optimizer state. Pre-ZIP legacy files still load safely.
    options = {"map_location": "cpu", "weights_only": True}
    if snapshot.zip_serialized():
        options["mmap"] = True
    payload = torch_module.load(snapshot.path, **options)
    snapshot.check()
    step = None
    basis = "shape_only_legacy"
    tokenizer_hash = None
    origin_basis = origin_format = None
    if not isinstance(payload, Mapping):
        raise ValueError(f"{checkpoint}: checkpoint model state must be a mapping")
    if "model_state_dict" in payload:
        state = payload["model_state_dict"]
        schema = payload.get("schema_version")
        if schema is not None and schema not in (CHECKPOINT_SCHEMA, FP16_SCHEMA):
            raise ValueError(f"{checkpoint}: unsupported weight artifact schema {schema!r}")
        source_format = schema or "legacy_wrapper"
        config = payload.get("config")
        if config is not None and not isinstance(config, Mapping):
            raise ValueError(f"{checkpoint}: invalid weight artifact config")
        explicit_preset = payload.get("preset")
        saved_preset = config.get("model_preset") if config is not None else None
        for declared in (explicit_preset, saved_preset):
            if declared is None:
                continue
            if declared != spec.name:
                if (declared == saved_preset and explicit_preset is None
                        and legacy_custom_preset_alias(declared, spec.name, "model_spec" in payload)):
                    warnings.warn("legacy custom checkpoint used the 500M preset alias; checking actual tensor shapes",
                                  RuntimeWarning, stacklevel=2)
                else:
                    raise ValueError(f"{checkpoint}: checkpoint preset {declared!r} differs from requested preset {spec.name!r}")
            else:
                basis = "declared_preset_and_shape"
        if "model_spec" in payload:
            validate_model_spec_declaration(payload["model_spec"], spec, checkpoint)
            basis = "model_spec_and_shape"
        if schema in (CHECKPOINT_SCHEMA, FP16_SCHEMA) and "step" not in payload:
            raise ValueError(f"{checkpoint}: versioned weight artifact is missing step")
        if schema == FP16_SCHEMA and explicit_preset is None:
            raise ValueError(f"{checkpoint}: FP16 artifact is missing its preset")
        if "step" in payload:
            step = validate_step(payload["step"], checkpoint)
        if "step_known" in payload:
            known = payload["step_known"]
            if type(known) is not bool or (known and step is None) or (not known and step != 0):
                raise ValueError(f"{checkpoint}: invalid weight artifact step provenance")
            if not known:
                step = None
        elif schema == FP16_SCHEMA and step == 0:
            # Older FP16 exports also used step=0 for unversioned raw weights.
            # Without an explicit flag it cannot prove an actual step zero.
            step = None
        tokenizer_hash = checkpoint_tokenizer_hash(payload)
        if schema == FP16_SCHEMA:
            origin_basis = payload.get("origin_identity_basis")
            origin_format = payload.get("origin_format")
            if origin_basis is not None and (not isinstance(origin_basis, str) or origin_basis not in _IDENTITY_BASES):
                raise ValueError(f"{checkpoint}: invalid original model identity basis")
            if origin_format is not None and (not isinstance(origin_format, str) or not origin_format.strip()):
                raise ValueError(f"{checkpoint}: invalid original weight artifact format")
    elif allow_raw:
        state = payload
        source_format = "raw_state_dict"
    else:
        raise ValueError(f"{checkpoint}: missing model_state_dict for SFT initialization")
    validate_model_state_shapes(state, decoder_parameter_shapes(spec))
    if source_format == FP16_SCHEMA:
        for key, value in state.items():
            _require_real_tensor(value, key, torch_module)
            if value.dtype != torch_module.float16:
                raise ValueError(f"checkpoint weight {key} contradicts FP16 artifact dtype")
    return WeightArtifact(snapshot, state, source_format, step, basis, tokenizer_hash,
                          origin_basis or ("shape_only_legacy" if source_format == FP16_SCHEMA else basis),
                          origin_format or source_format)


def _require_real_tensor(value, key, torch_module) -> None:
    if (not isinstance(value, torch_module.Tensor) or not value.is_floating_point()
            or value.layout != torch_module.strided or value.is_meta or value.device.type != "cpu"):
        raise ValueError(f"checkpoint weight {key} must be a dense real floating-point CPU tensor")


def validate_weight_tensors(state, torch_module, *, target_dtype_name: str = "float32", target_state=None) -> None:
    """Validate values before a model copy can turn wider weights into infinities."""
    with torch_module.no_grad():
        for key, value in state.items():
            _require_real_tensor(value, key, torch_module)
            target = target_state[key].dtype if target_state is not None else getattr(torch_module, target_dtype_name)
            limit = torch_module.finfo(target).max
            if not bool(torch_module.isfinite(value).all()):
                raise ValueError(f"checkpoint weight {key} must be finite")
            if torch_module.finfo(value.dtype).max > limit:
                low, high = torch_module.aminmax(value)
                if float(low) < -limit or float(high) > limit:
                    raise ValueError(f"checkpoint weight {key} exceeds finite {target} range")


def convert_fp16_weights(state, torch_module) -> dict:
    result = {}
    for key, value in state.items():
        _require_real_tensor(value, key, torch_module)
        # Even an already-FP16 view must receive compact independent storage;
        # otherwise torch.save can serialize unrelated data in its backing storage.
        converted = value.detach().to(device="cpu", dtype=torch_module.float16, copy=True,
                                      memory_format=torch_module.contiguous_format)
        if not bool(torch_module.isfinite(converted).all()):
            raise ValueError(f"checkpoint weight {key} is not finite after FP16 conversion")
        result[key] = converted
    return result


def _destination_signature(path: Path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"export destination {path} must be a regular file, not a symlink/directory")
    return _signature(info)


def _stage(path: Path, writer, *, binary: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp = Path(name)
    try:
        kwargs = {} if binary else {"encoding": "utf-8"}
        with os.fdopen(fd, "wb" if binary else "w", **kwargs) as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _publish_staged(weights_tmp: Path, output: Path, config_tmp: Optional[Path], config: Optional[Path]) -> None:
    """Publish sidecar first, weights as commit point; roll back sidecar on ordinary failure.

    Cross-file atomicity is impossible; the sidecar digest identifies an interrupted
    or mismatched pair even if the process is killed before rollback.
    """
    if config is None or config_tmp is None:
        os.replace(weights_tmp, output)
        return
    backup = None
    config_published = False
    try:
        if config.exists():
            fd, name = tempfile.mkstemp(dir=str(config.parent), suffix=".tmp")
            os.close(fd)
            backup = Path(name)
            try:
                os.replace(config, backup)
            except BaseException:
                backup.unlink(missing_ok=True)
                backup = None
                raise
        os.replace(config_tmp, config)
        config_published = True
        os.replace(weights_tmp, output)
    except BaseException as exc:
        try:
            if backup is not None:
                os.replace(backup, config)
            elif config_published:
                config.unlink()
        except BaseException as rollback_error:
            raise RuntimeError(f"export publication failed; sidecar rollback failed ({rollback_error}); "
                               f"prior sidecar backup: {backup}") from exc
        raise
    else:
        if backup is not None:
            try:
                backup.unlink()
            except OSError as exc:
                warnings.warn(f"export committed but could not remove prior sidecar backup: {exc}", RuntimeWarning)


def export_weight_artifact(*, checkpoint, output, spec: ModelSpec, config_output, torch_module) -> dict[str, Any]:
    reject_report_input_alias(output, checkpoint)
    reject_report_input_alias(config_output, checkpoint, output)
    out_path = Path(output)
    cfg_path = Path(config_output) if config_output is not None else None
    out_before = _destination_signature(out_path)
    cfg_before = _destination_signature(cfg_path) if cfg_path is not None else None
    artifact = load_weight_artifact(checkpoint, spec, torch_module)
    fp16_state = convert_fp16_weights(artifact.state, torch_module)
    artifact.check()
    artifact.state = {}  # release mapped source storage before serializing the compact FP16 tensors
    export_step = validate_step(artifact.step if artifact.step is not None else 0, out_path)
    export_payload = {
        "schema_version": FP16_SCHEMA, "preset": spec.name, "step": export_step,
        "step_known": artifact.step is not None, "model_spec": model_spec_payload(spec),
        "origin_identity_basis": artifact.origin_identity_basis, "origin_format": artifact.origin_format,
        "tokenizer_sha256": artifact.tokenizer_sha256, "model_state_dict": fp16_state,
        "quality_passed": False,
    }
    weights_tmp = cfg_tmp = None
    try:
        weights_tmp = _stage(out_path, lambda handle: torch_module.save(export_payload, handle), binary=True)
        snapshot = ArtifactSnapshot(weights_tmp)
        digest, size = snapshot.sha256(), snapshot.info.st_size
        if cfg_path is not None:
            config_payload = {**model_spec_payload(spec), "schema_version": FP16_SIDECAR_SCHEMA,
                              "dtype": "float16", "weights_sha256": digest, "weights_bytes": size,
                              "step": export_payload["step"], "step_known": export_payload["step_known"],
                              "origin_identity_basis": artifact.origin_identity_basis, "origin_format": artifact.origin_format,
                              "tokenizer_sha256": artifact.tokenizer_sha256, "quality_passed": False}
            cfg_tmp = _stage(cfg_path, lambda handle: json.dump(config_payload, handle, indent=2, sort_keys=True,
                                                                  ensure_ascii=False, allow_nan=False), binary=False)
        artifact.check()
        reject_report_input_alias(output, checkpoint)
        reject_report_input_alias(config_output, checkpoint, output)
        if _destination_signature(out_path) != out_before or (cfg_path is not None and _destination_signature(cfg_path) != cfg_before):
            raise ValueError("export destination changed while staging")
        _publish_staged(weights_tmp, out_path, cfg_tmp, cfg_path)
    finally:
        for temp in (weights_tmp, cfg_tmp):
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError as exc:
                    warnings.warn(f"could not remove export staging file {temp}: {exc}", RuntimeWarning)
    return {"output": str(out_path), "preset": spec.name, "step": export_payload["step"],
            "source_step": artifact.step, "source_format": artifact.source_format,
            "source_identity_basis": artifact.identity_basis, "origin_identity_basis": artifact.origin_identity_basis,
            "origin_format": artifact.origin_format, "tokenizer_sha256": artifact.tokenizer_sha256,
            "num_tensors": len(fp16_state), "param_count": sum(value.numel() for value in fp16_state.values()),
            "bytes": size, "sha256": digest, "config_output": str(cfg_path) if cfg_path is not None else None,
            "quality_passed": False}


def verify_fp16_sidecar(weights: Path | str, config: Path | str) -> dict:
    """Zero-dependency byte-pair verification; not a model/quality test."""
    reject_report_input_alias(config, weights)
    cfg = ArtifactSnapshot(config)
    if cfg.info.st_size > 1024 * 1024:
        raise ValueError("FP16 config sidecar is unexpectedly large")
    with cfg.path.open("rb") as handle:
        cfg.check(os.fstat(handle.fileno()))
        try:
            payload = parse_strict_json(handle.read(1024 * 1024 + 1).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid FP16 config sidecar: {exc}") from exc
        cfg.check(os.fstat(handle.fileno()))
    cfg.check()
    if (not isinstance(payload, dict) or payload.get("schema_version") != FP16_SIDECAR_SCHEMA
            or payload.get("dtype") != "float16"):
        raise ValueError("config is not a bound FP16 export sidecar")
    digest, size = payload.get("weights_sha256"), payload.get("weights_bytes")
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest) or type(size) is not int or size <= 0:
        raise ValueError("FP16 config sidecar has invalid weight digest/size")
    snapshot = ArtifactSnapshot(weights)
    if snapshot.info.st_size != size or snapshot.sha256() != digest:
        raise ValueError("FP16 weights do not match config sidecar SHA-256/size")
    cfg.check()
    snapshot.check()
    return {"weights": str(weights), "config": str(config), "weights_sha256": digest,
            "weights_bytes": size, "binding_verified": True, "verification_basis": "digest_and_size_only",
            "quality_passed": False}

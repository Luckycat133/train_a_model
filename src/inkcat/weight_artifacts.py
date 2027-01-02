"""Validated weight-only artifacts and bounded, failure-aware FP16 publication.

No Torch dependency at import time. Resume remains a separate full-state contract.
"""
from __future__ import annotations

import json
import os
import re
import stat
import shutil
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .publication import PublicationCommittedError, StagedFile, cleanup_stage, publish_staged, stage_file, sync_directory
from .source_io import FileSnapshot
from .artifact_io import ArtifactSnapshot, file_signature, read_torch_artifact
from .checkpoints import (CHECKPOINT_SCHEMA, legacy_custom_preset_alias, validate_model_spec_declaration,
                          validate_model_state_shapes, validate_step)
from .config import ModelSpec, decoder_parameter_shapes, model_spec_payload
from .data import parse_strict_json
from .evaluation import reject_report_input_alias
from .optimizer_state import validate_finite_tensor

FP16_SCHEMA = "inkcat-0.2-fp16-v1"
FP16_SIDECAR_SCHEMA = "inkcat-0.2-fp16-sidecar-v1"
_IDENTITY_BASES = frozenset({"shape_only_legacy", "declared_preset_and_shape", "model_spec_and_shape"})
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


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
    artifact = read_torch_artifact(checkpoint, torch_module)
    snapshot, payload = artifact.snapshot, artifact.payload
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
            validate_finite_tensor(value, f"checkpoint weight {key}", torch_module,
                                   target_dtype=target, cpu_only=True)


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
    return file_signature(info)


def _backup_sidecar(config: Path) -> StagedFile:
    # Keep the old visible sidecar in place until the new one can replace
    # it atomically. Copy through a checked regular descriptor; its size is
    # normally tiny and a large old file is streamed rather than buffered.
    snapshot = FileSnapshot(config, subject="prior FP16 sidecar", reject_symlink=True)
    def writer(handle):
        with snapshot.open() as old:
            shutil.copyfileobj(old, handle, length=1024 * 1024)
        if hasattr(os, "fchmod"):
            os.fchmod(handle.fileno(), stat.S_IMODE(snapshot.info.st_mode))
    backup = stage_file(config, writer, binary=True, require_nonempty=False)
    try:
        snapshot.check()
    except BaseException:
        cleanup_stage(backup)
        raise
    return backup


def _publish_staged(weights_tmp: StagedFile, output: Path, config_tmp: Optional[StagedFile], config: Optional[Path]) -> None:
    """Sidecar first, weights commit point; never undo a visible new pair."""
    if config is None or config_tmp is None:
        publish_staged(weights_tmp, output)
        return
    backup = None
    config_visible = weights_visible = retain_backup = False
    try:
        if config.exists():
            backup = _backup_sidecar(config)
        try:
            publish_staged(config_tmp, config)
        except PublicationCommittedError:
            config_visible = True
            raise
        config_visible = True
        try:
            publish_staged(weights_tmp, output)
        except PublicationCommittedError:
            weights_visible = True
            raise
        weights_visible = True
    except BaseException as exc:
        if config_visible and not weights_visible:
            try:
                if backup is not None:
                    publish_staged(backup, config)
                else:
                    config.unlink()
                    try:
                        sync_directory(config.parent)
                    except BaseException as sync_error:
                        raise PublicationCommittedError(config, sync_error) from sync_error
            except PublicationCommittedError as rollback_error:
                # The rollback's visible name is correct; its directory
                # durability is still unknown. A renamed backup is gone.
                raise RuntimeError(f"export publication failed; prior pair visibly restored "
                                   f"but rollback durability unconfirmed ({rollback_error})") from exc
            except BaseException as rollback_error:
                retain_backup = True
                raise RuntimeError(f"export publication failed; sidecar rollback failed ({rollback_error}); "
                                   f"prior sidecar backup: {backup}") from exc
            if isinstance(exc, PublicationCommittedError):
                raise RuntimeError(f"{exc}; prior FP16 pair restored") from exc
        raise
    finally:
        if not retain_backup:
            cleanup_stage(backup)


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
        weights_tmp = stage_file(out_path, lambda handle: torch_module.save(export_payload, handle), binary=True)
        snapshot = ArtifactSnapshot(weights_tmp)
        digest, size = snapshot.sha256(), snapshot.info.st_size
        if cfg_path is not None:
            config_payload = {**model_spec_payload(spec), "schema_version": FP16_SIDECAR_SCHEMA,
                              "dtype": "float16", "weights_sha256": digest, "weights_bytes": size,
                              "step": export_payload["step"], "step_known": export_payload["step_known"],
                              "origin_identity_basis": artifact.origin_identity_basis, "origin_format": artifact.origin_format,
                              "tokenizer_sha256": artifact.tokenizer_sha256, "quality_passed": False}
            cfg_tmp = stage_file(cfg_path, lambda handle: json.dump(config_payload, handle, indent=2, sort_keys=True,
                                                                  ensure_ascii=False, allow_nan=False), binary=False)
        artifact.check()
        reject_report_input_alias(output, checkpoint)
        reject_report_input_alias(config_output, checkpoint, output)
        if _destination_signature(out_path) != out_before or (cfg_path is not None and _destination_signature(cfg_path) != cfg_before):
            raise ValueError("export destination changed while staging")
        _publish_staged(weights_tmp, out_path, cfg_tmp, cfg_path)
    finally:
        for temp in (weights_tmp, cfg_tmp):
            cleanup_stage(temp)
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
    with cfg.open() as handle:
        try:
            payload = parse_strict_json(handle.read(1024 * 1024 + 1).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid FP16 config sidecar: {exc}") from exc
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

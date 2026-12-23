"""Shared runtime, optimization, checkpoint, and causal-LM helpers across ``src.trainer`` and ``src.training``."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except Exception:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None  # type: ignore[assignment,misc]

from src.config._defaults import MLA_LATENT_DIM, MLA_NUM_LATENT_HEADS, USE_FUSED_ADAMW
from src.data.records import sha256_file
from src.model_config import ModelArchitectureConfig


def resolve_device(device: Optional[Any] = None, *, no_cuda: bool = False) -> Any:
    """Resolve explicit or auto-detected PyTorch execution device (MPS -> CUDA -> CPU)."""
    if torch is None:
        return None
    if no_cuda:
        return torch.device("cpu")
    if device is not None:
        return torch.device(device)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> List[Dict[str, Any]]:
    """Split trainable parameters into decayed weights and non-decayed bias/norm groups."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or ".norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_adamw_optimizer(
    model: nn.Module, *, lr: float, weight_decay: float, device: Any, allow_fused: bool = USE_FUSED_ADAMW,
    log: Optional[Any] = None
) -> Any:
    """Build AdamW with decayed/non-decayed groups and safe CUDA fused-kernel fallback."""
    groups = build_adamw_param_groups(model, weight_decay)
    device_type = getattr(device, "type", str(device))
    if allow_fused and device_type == "cuda":
        try:
            opt = torch.optim.AdamW(groups, lr=lr, fused=True, foreach=False)
            if log is not None:
                log.info("Using fused AdamW optimizer")
            return opt
        except (TypeError, AttributeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=lr)


def clip_and_step_optimizer(
    model: nn.Module, optimizer: Any, *, scaler: Optional[Any] = None, max_grad_norm: float = 0.0,
    set_to_none: bool = False, error_if_nonfinite: bool = False
) -> bool:
    """Unscale/clip gradients, step optimizer (or GradScaler), zero gradients, and report if weights updated."""
    if max_grad_norm > 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=error_if_nonfinite
        )
    if scaler is not None:
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= old_scale
    else:
        optimizer.step()
        updated = True
    optimizer.zero_grad(set_to_none=set_to_none)
    return updated


def atomic_torch_save(checkpoint: Dict[str, Any], path: Path) -> None:
    """Atomically write a PyTorch checkpoint via temp file + fsync + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            torch.save(checkpoint, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def compute_resume_fingerprint(
    tokenizer_path: Union[str, Path], datasets: Sequence[Any], parameters: Any
) -> str:
    """Compute a deterministic SHA-256 resume fingerprint over tokenizer, hyperparameters, and dataset samples."""
    import hashlib

    digest = hashlib.sha256()
    tok_path = Path(tokenizer_path)
    try:
        if tok_path.is_file():
            with tok_path.open("rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
        else:
            digest.update(f"missing:{tok_path}".encode("utf-8"))
    except OSError as exc:
        digest.update(f"error:{tok_path}:{type(exc).__name__}".encode("utf-8"))
    digest.update(repr(parameters).encode("utf-8"))
    for dataset in datasets:
        digest.update(str(len(dataset) if dataset is not None else "absent").encode("ascii") + b":")
        if dataset is not None:
            sample_hasher = hashlib.blake2b(digest_size=16)
            samples = getattr(dataset, "samples", None)
            if samples is not None:
                n_samples = len(samples)
                sample_hasher.update(f"count:{n_samples}".encode("utf-8"))
                # Sample head, tail, and evenly spaced interior indices to avoid
                # full-corpus hashing overhead on every resume check while
                # preserving determinism and sensitivity to corpus mutations.
                if n_samples <= 64:
                    indices = range(n_samples)
                else:
                    stride_step = max(1, n_samples // 32)
                    sampled = set(range(0, min(16, n_samples)))
                    sampled.update(range(max(0, n_samples - 16), n_samples))
                    sampled.update(range(0, n_samples, stride_step))
                    indices = sorted(sampled)
                for idx in indices:
                    sample_hasher.update(idx.to_bytes(8, "little", signed=False))
                    sample = samples[idx]
                    if isinstance(sample, Mapping):
                        for key in ("input_ids", "target_ids"):
                            val = sample.get(key)
                            if val is not None:
                                sample_hasher.update(val.tobytes() if hasattr(val, "tobytes") else repr(val).encode("utf-8"))
                    else:
                        sample_hasher.update(repr(sample).encode("utf-8"))
            else:
                sample_hasher.update(f"{type(dataset).__qualname__}:{len(dataset)}".encode("utf-8"))
            digest.update(sample_hasher.digest())
    return digest.hexdigest()


def attach_mla_metadata(target: Dict[str, Any], model: Any) -> Dict[str, Any]:
    """Attach ``mla_config`` from ``model`` onto ``target`` checkpoint dictionary when present."""
    mla_config = getattr(model, "mla_config", None)
    if mla_config is not None:
        target["mla_config"] = mla_config
    return target


def load_pretrained_checkpoint(
    pretrained_path: Union[str, Path], *, current_use_mla: bool = False,
    current_latent_dim: int = MLA_LATENT_DIM, current_num_latent_heads: int = MLA_NUM_LATENT_HEADS,
    map_location: Any = "cpu"
) -> Tuple[Mapping[str, Any], Optional[Dict[str, Any]], Mapping[str, Any]]:
    """Load a checkpoint safely (``weights_only=True``), validate ``mla_config``, and extract ``state_dict``."""
    checkpoint = torch.load(pretrained_path, map_location=map_location, weights_only=True)
    raw_mla = checkpoint.get("mla_config") if "model_state_dict" in checkpoint else None
    mla_cfg = ModelArchitectureConfig.parse_mla_checkpoint_config(
        raw_mla, current_use_mla=current_use_mla, current_latent_dim=current_latent_dim,
        current_num_latent_heads=current_num_latent_heads
    )
    return extract_checkpoint_state_dict(checkpoint), mla_cfg, checkpoint


def load_classical_tokenizer(tokenizer_path: str) -> Any:
    """Load ``ClassicalTokenizer`` from disk."""
    from scripts.tokenizer import ClassicalTokenizer

    tok = ClassicalTokenizer()
    tok.load(tokenizer_path)
    return tok


def unwrap_logits(model_output: Any) -> torch.Tensor:
    """Extract logits tensor from raw tensor, ``(logits, ...)`` tuple, or ``.logits`` wrapper."""
    if isinstance(model_output, tuple):
        return model_output[0]
    if hasattr(model_output, "logits"):
        return model_output.logits
    return model_output


def extract_checkpoint_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return ``model_state_dict`` when nested, otherwise return the checkpoint mapping directly."""
    return checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint


def prepare_device_batch(batch: Any, device: Any) -> Dict[str, Any]:
    """Normalize a ``dict`` or 2-item ``(input_ids, target_ids)`` sequence onto ``device``."""
    if isinstance(batch, dict):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return {"input_ids": batch[0].to(device), "target_ids": batch[1].to(device)}
    raise ValueError(f"Unknown batch type: {type(batch)}")


def unpack_clm_batch(batch: Any, device: Any) -> Tuple[Any, Any]:
    """Extract ``(input_ids, target_ids)`` moved onto ``device``."""
    prepared = prepare_device_batch(batch, device)
    return prepared["input_ids"], prepared["target_ids"]


def compute_clm_loss(
    model: nn.Module, input_ids: Any, target_ids: Any, criterion: nn.Module, *, include_aux_loss: bool = False,
    compute_accuracy: bool = False
) -> Tuple[Any, Optional[float]]:
    """Compute next-token cross-entropy (plus optional MoE ``aux_loss``) and optional token accuracy."""
    aux_loss = None
    if include_aux_loss:
        try:
            raw = model(input_ids, return_aux_loss=True)
            logits = raw[0] if isinstance(raw, tuple) else unwrap_logits(raw)
            aux_loss = raw[2] if isinstance(raw, tuple) and len(raw) >= 3 else None
        except TypeError:
            logits = unwrap_logits(model(input_ids))
    else:
        logits = unwrap_logits(model(input_ids))

    logits_flat = logits.reshape(-1, logits.size(-1))
    targets_flat = target_ids.reshape(-1)
    ce_loss = criterion(logits_flat, targets_flat)
    total_loss = ce_loss + aux_loss if aux_loss is not None else ce_loss

    accuracy: Optional[float] = None
    if compute_accuracy:
        with torch.no_grad():
            accuracy = (logits_flat.argmax(dim=-1) == targets_flat).float().mean().item()
    return total_loss, accuracy


def build_clm_dataloaders(
    train_file: str, test_file: Optional[str], *, tokenizer: Any, context_length: int, batch_size: int,
    num_workers: int = 0, pin_memory: bool = False, stride: Optional[int] = None,
    max_chunks: Optional[int] = None, require_nonempty: bool = True, skip_missing_test: bool = False,
    log: Optional[Any] = None
) -> Tuple[Any, Any, Optional[Any], Optional[Any]]:
    """Construct train (and optional validation) ``LMDataset`` + ``DataLoader`` pairs."""
    from src.dataset import LMDataset

    if log is not None:
        log.info(f"Loading training data: {train_file}")
    train_dataset = LMDataset(
        train_file, context_length=context_length, tokenizer=tokenizer,
        stride=(context_length // 2) if stride is None else stride, max_chunks=max_chunks
    )
    if require_nonempty and len(train_dataset) < batch_size:
        raise ValueError("Training data produces zero complete batches")
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory,
        drop_last=True
    )

    test_dataset, test_loader = None, None
    if test_file and (not skip_missing_test or os.path.exists(test_file)):
        if log is not None:
            log.info(f"Loading test data: {test_file}")
        test_dataset = LMDataset(
            test_file, context_length=context_length, tokenizer=tokenizer, stride=context_length, max_chunks=max_chunks
        )
        if require_nonempty and not len(test_dataset):
            raise ValueError("Validation data produces zero batches")
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        )
    return train_dataset, train_loader, test_dataset, test_loader


def record_step_metrics(
    losses: List[float], learning_rates: List[float], steps: List[int], *, step: int, avg_loss: float,
    lr: float
) -> None:
    """Append synchronized step index, running average loss, and learning rate."""
    steps.append(step)
    losses.append(avg_loss)
    learning_rates.append(lr)


def top_p_sample_next_token(logits_1d: Any, *, temperature: float = 0.7, top_p: float = 0.9) -> int:
    """Sample a single token ID from 1-D logits with temperature scaling and nucleus (top-p) filtering."""
    scaled = logits_1d / temperature
    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cut = sorted_probs.cumsum(-1) - sorted_probs >= top_p
        probs[sorted_indices[cut]] = 0
    return int(torch.multinomial(probs, num_samples=1).item())


def log_architecture_summary(
    log: Any, arch: ModelArchitectureConfig, *, device_type: Optional[str] = None
) -> None:
    """Log concise, non-speculative architecture configuration diagnostics."""
    log.info(f"Model architecture: {arch.mode} mode")
    if arch.mode != "modern":
        return
    if arch.use_mla:
        log.info(f"  - MLA enabled: rank={arch.mla_latent_dim}, groups={arch.mla_num_latent_heads}")
    elif arch.num_kv_heads and arch.num_kv_heads < arch.nhead:
        log.info(f"  - GQA enabled: {arch.nhead} query heads, {arch.num_kv_heads} KV heads")
    if arch.use_moe:
        log.info(f"  - MoE enabled: {arch.num_experts} experts, top-{arch.top_k} routing")
    if device_type is not None:
        log.info(f"  - Flash Attention: {'enabled' if device_type == 'cuda' else 'disabled (CPU)'}")


__all__ = [
    "atomic_torch_save",
    "attach_mla_metadata",
    "build_adamw_optimizer",
    "build_adamw_param_groups",
    "build_clm_dataloaders",
    "clip_and_step_optimizer",
    "compute_clm_loss",
    "compute_resume_fingerprint",
    "extract_checkpoint_state_dict",
    "load_classical_tokenizer",
    "load_pretrained_checkpoint",
    "log_architecture_summary",
    "prepare_device_batch",
    "record_step_metrics",
    "resolve_device",
    "sha256_file",
    "top_p_sample_next_token",
    "unpack_clm_batch",
    "unwrap_logits",
]

"""Shared low-level runtime helpers across ``src.trainer`` and ``src.training``."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.model_config import ModelArchitectureConfig


def resolve_device(
    device: Optional[Any] = None,
    *,
    no_cuda: bool = False,
) -> Any:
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


def build_adamw_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> List[Dict[str, Any]]:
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


def atomic_torch_save(checkpoint: Dict[str, Any], path: Path) -> None:
    """Atomically write a PyTorch checkpoint via temp file + fsync + os.replace."""
    path = Path(path)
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


def load_classical_tokenizer(tokenizer_path: str) -> Any:
    """Load ``ClassicalTokenizer`` from disk."""
    from tokenizer import ClassicalTokenizer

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


def log_architecture_summary(
    log: Any,
    arch: ModelArchitectureConfig,
    *,
    device_type: Optional[str] = None,
) -> None:
    """Log concise, non-speculative architecture configuration diagnostics."""
    log.info(f"Model architecture: {arch.mode} mode")
    if arch.mode != "modern":
        return
    if arch.use_mla:
        log.info(
            f"  - MLA enabled: rank={arch.mla_latent_dim}, groups={arch.mla_num_latent_heads}"
        )
    elif arch.num_kv_heads and arch.num_kv_heads < arch.nhead:
        log.info(f"  - GQA enabled: {arch.nhead} query heads, {arch.num_kv_heads} KV heads")
    if arch.use_moe:
        log.info(f"  - MoE enabled: {arch.num_experts} experts, top-{arch.top_k} routing")
    if device_type is not None:
        log.info(
            f"  - Flash Attention: {'enabled' if device_type == 'cuda' else 'disabled (CPU)'}"
        )

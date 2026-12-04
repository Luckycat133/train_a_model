"""Training loop, evaluation, and checkpoint utilities for the public CLI path."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
import hashlib
import os
from pathlib import Path
import signal
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import psutil

try:
    import torch
    import torch.nn as nn
    from torch.amp import GradScaler, autocast
    from torch.utils.data import DataLoader
except Exception:  # pragma: no cover
    torch = None
    nn = None
    GradScaler = None

    def autocast(*a, **k):  # type: ignore[misc]
        from contextlib import contextmanager

        @contextmanager
        def _null():
            yield

        return _null()


try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(it, **k):  # type: ignore[misc]
        return it


from src.config import (
    DEFAULT_ACCUMULATION_STEPS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_D_MODEL,
    DEFAULT_DIM_FEEDFORWARD,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS,
    DEFAULT_WEIGHT_DECAY,
    LABEL_SMOOTHING,
    MIN_LR_RATIO,
    MODEL_SAVE_DIR,
    NIGHT_MODE_END_HOUR,
    NIGHT_MODE_GPU_MEMORY_FRAC,
    NIGHT_MODE_START_HOUR,
    NUM_KV_HEADS,
    SWA_WINDOW_SIZE,
    TOTAL_TRAINING_STEPS,
    USE_CHECKPOINT,
    USE_COMPILE,
    USE_FUSED_ADAMW,
    USE_GRADIENT_CHECKPOINTING,
    USE_SLIDING_WINDOW,
    USE_WEIGHT_TYING,
    VERSION,
    WARMUP_STEPS,
)
from src.dataset import LMDataset
from src.logger import get_logger
from src.model import MLA_LATENT_DIM, MLA_NUM_LATENT_HEADS, PositionalEncoding, SimpleTransformer
from src.model_config import ModelArchitectureConfig
from src.training.runtime import (
    atomic_torch_save as _atomic_torch_save,
    build_adamw_param_groups,
    load_classical_tokenizer,
    log_architecture_summary,
    resolve_device,
)

logger = get_logger("LingmaoMoyun.Trainer")

TERMINATE_TRAINING = False
SAVE_CHECKPOINT_SIGNAL = False


def get_system_memory_info() -> Dict[str, Any]:
    mem = psutil.virtual_memory()
    return {"total": mem.total, "used": mem.used, "free": mem.free, "percent": mem.percent, "available": mem.available}


def get_gpu_info() -> Optional[List[Dict[str, Any]]]:
    if torch is None or not torch.cuda.is_available():
        return None
    gpu_info = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        mem_reserved = torch.cuda.memory_reserved(idx)
        gpu_info.append({
            "device_id": idx,
            "name": props.name,
            "total_memory": props.total_memory,
            "memory_allocated": torch.cuda.memory_allocated(idx),
            "memory_reserved": mem_reserved,
            "memory_free": props.total_memory - mem_reserved,
            "utilization": torch.cuda.utilization(idx) if hasattr(torch.cuda, "utilization") else None,
        })
    return gpu_info


def log_system_stats() -> Dict[str, Any]:
    mem_info, gpu_info = get_system_memory_info(), get_gpu_info()
    stats_log = [f"System Memory: {mem_info['used'] / 1024**3:.2f} GB / {mem_info['total'] / 1024**3:.2f} GB ({mem_info['percent']}%)"]
    if gpu_info:
        for gpu in gpu_info:
            entry = (
                f"GPU {gpu['device_id']}: {gpu['name']} - "
                f"Allocated: {gpu['memory_allocated'] / 1024**3:.2f} GB / Total: {gpu['total_memory'] / 1024**3:.2f} GB"
            )
            if gpu["utilization"] is not None:
                entry += f" | Utilization: {gpu['utilization']}%"
            stats_log.append(entry)
    logger.info(" | ".join(stats_log))
    return {"memory": mem_info, "gpu": gpu_info}


def _is_night_mode() -> bool:
    hour = datetime.now().hour
    return hour >= NIGHT_MODE_START_HOUR or hour < NIGHT_MODE_END_HOUR


def _set_cpu_limit(night_mode: bool = True) -> bool:
    try:
        cores = psutil.cpu_count(logical=False) or 2
        psutil.Process().cpu_affinity(list(range(max(2, cores // 2) if night_mode else cores)))
        return True
    except Exception as exc:
        logger.warning(f"Cannot set CPU limit: {exc}")
        return False


def _limit_gpu_memory(fraction: float) -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        torch.cuda.set_per_process_memory_fraction(fraction)
        return True
    except Exception as exc:
        logger.warning(f"Cannot set GPU memory limit: {exc}")
        return False


def _apply_night_mode(night_mode: bool, device: torch.device, batch_size: int, accumulation_steps: int) -> Tuple[int, int]:
    if not (night_mode and _is_night_mode()):
        return batch_size, accumulation_steps
    logger.info("🌙 Night mode: applying low-power settings")
    _set_cpu_limit(night_mode=True)
    if device.type == "cuda":
        _limit_gpu_memory(NIGHT_MODE_GPU_MEMORY_FRAC)
        orig_bs = batch_size
        batch_size = max(2, batch_size // 2)
        accumulation_steps = max(1, accumulation_steps * orig_bs // batch_size)
    return batch_size, accumulation_steps


def _build_signal_handler() -> None:
    def handler(sig: int, frame) -> None:  # type: ignore[no-untyped-def]
        global TERMINATE_TRAINING, SAVE_CHECKPOINT_SIGNAL
        TERMINATE_TRAINING = SAVE_CHECKPOINT_SIGNAL = True
        logger.warning("Termination signal received; preserving the last completed checkpoint")

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def find_latest_checkpoint(model_save_dir: str) -> Optional[str]:
    files = [p for p in Path(model_save_dir).glob("model_epoch_*.pt") if p.stem.removeprefix("model_epoch_").isdigit()]
    return str(max(files, key=lambda p: int(p.stem.removeprefix("model_epoch_")))) if files else None


def _resume_fingerprint(tokenizer_path, datasets, parameters) -> str:
    with Path(tokenizer_path).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256")
    digest.update(repr(parameters).encode("utf-8"))
    for dataset in datasets:
        digest.update(str(len(dataset) if dataset is not None else "absent").encode("ascii") + b":")
        if dataset is not None:
            for sample in dataset.samples:
                digest.update(sample["input_ids"].tobytes())
                digest.update(sample["target_ids"].tobytes())
    return digest.hexdigest()


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    scaler: Optional[GradScaler],
    stats: Dict[str, List[Any]],
    save_dir: Union[str, Path],
    *,
    best_loss: Optional[float] = None,
    name: Optional[str] = None,
    is_best: bool = False,
    fingerprint: Optional[str] = None,
) -> Path:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / f"{name or f'checkpoint_epoch_{epoch + 1}'}.pt"
    checkpoint: Dict[str, Any] = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "stats": stats,
        "resume_fingerprint": fingerprint,
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
        "best_loss": best_loss if best_loss is not None else float("inf"),
    }
    mla_config = getattr(model, "mla_config", None)
    if mla_config is not None:
        checkpoint["mla_config"] = mla_config

    _atomic_torch_save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved → {checkpoint_path}")
    if is_best:
        best_path = save_dir / "best_model.pt"
        _atomic_torch_save(checkpoint, best_path)
        logger.info(f"Best model saved → {best_path}")
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[object] = None,
    device: Optional[torch.device] = None,
    *,
    scaler: Optional[GradScaler] = None,
    stats: Optional[Dict[str, List[Any]]] = None,
    fingerprint: Optional[str] = None,
) -> Tuple[int, float]:
    device = device or torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if fingerprint is not None and ckpt.get("resume_fingerprint") != fingerprint:
        raise ValueError("Checkpoint is not a compatible completed-epoch training checkpoint")
    if scaler is not None and ckpt.get("scaler_state_dict") is None:
        raise ValueError("Checkpoint has no required AMP scaler state")
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if stats is not None:
        stats.update(ckpt["stats"])
    if fingerprint is not None:
        torch.set_rng_state(ckpt["cpu_rng_state"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng_state"]])
    return ckpt.get("epoch", 0), ckpt.get("best_loss", float("inf"))


def _unpack_batch(
    batch: Union[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        return batch["input_ids"].to(device), batch["target_ids"].to(device)
    if isinstance(batch, tuple) and len(batch) == 2:
        return batch[0].to(device), batch[1].to(device)
    raise ValueError(f"Unknown batch type: {type(batch)}")


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
) -> float:
    model.eval()
    total_loss = 0.0
    use_autocast = use_amp and device.type == "cuda"
    eval_dtype = amp_dtype if (use_autocast and amp_dtype) else None
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Evaluating", colour="blue", ncols=100, leave=False)
        for step, batch in enumerate(pbar):
            try:
                input_ids, target_ids = _unpack_batch(batch, device)
            except Exception as exc:
                logger.warning(f"Skipping batch {step}: {exc}")
                continue
            with autocast(device_type=device.type, dtype=eval_dtype) if use_autocast else nullcontext():
                outputs = model(input_ids)
                loss = criterion(outputs.view(-1, outputs.size(-1)), target_ids.view(-1))
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{total_loss / (step + 1):.4f}"})
    return total_loss / max(len(test_loader), 1)


def make_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = MIN_LR_RATIO
) -> torch.optim.lr_scheduler.SequentialLR:
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR

    warmup_scheduler = LinearLR(optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=optimizer.defaults["lr"] * min_lr_ratio)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])


def _create_pretrain_dataloaders(
    train_file: str, test_file: Optional[str], tok: Any, context_length: int, batch_size: int, num_workers: int, device: torch.device
) -> Tuple[LMDataset, DataLoader, Optional[LMDataset], Optional[DataLoader]]:
    logger.info(f"Loading training data: {train_file}")
    train_dataset = LMDataset(train_file, context_length=context_length, tokenizer=tok, stride=context_length // 2)
    if len(train_dataset) < batch_size:
        raise ValueError("Training data produces zero complete batches")
    pin_memory = device.type != "cpu"
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True
    )
    test_dataset, test_loader = None, None
    if test_file:
        logger.info(f"Loading test data: {test_file}")
        test_dataset = LMDataset(test_file, context_length=context_length, tokenizer=tok, stride=context_length)
        if not len(test_dataset):
            raise ValueError("Validation data produces zero batches")
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_dataset, train_loader, test_dataset, test_loader


def _build_optimizer_and_amp(
    model: nn.Module, device: torch.device, learning_rate: float, weight_decay: float, use_amp: bool
) -> Tuple[torch.optim.Optimizer, Optional[torch.dtype], Optional[GradScaler]]:
    optimizer_groups = build_adamw_param_groups(model, weight_decay)
    optimizer = None
    if USE_FUSED_ADAMW and device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(optimizer_groups, lr=learning_rate, fused=True, foreach=False)
            logger.info("Using fused AdamW optimizer")
        except (TypeError, AttributeError):
            optimizer = None
    if optimizer is None:
        optimizer = torch.optim.AdamW(optimizer_groups, lr=learning_rate)

    amp_dtype, scaler = None, None
    if use_amp and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            scaler = GradScaler("cuda")
    return optimizer, amp_dtype, scaler


def _record_step_stats(
    stats: Dict[str, List[Any]], *, current_step: int, avg_loss: float, cur_lr: float, updates: int, tokens: int, step: int, log_stats_interval: int
) -> None:
    stats["steps"].append(current_step)
    stats["losses"].append(avg_loss)
    stats["learning_rates"].append(cur_lr)
    stats["optimizer_updates"].append(updates)
    stats["tokens"].append(tokens)
    if step % log_stats_interval == 0:
        sys_stats = log_system_stats()
        stats["system_memory"].append(sys_stats["memory"]["percent"])
        if sys_stats["gpu"]:
            stats["gpu_usage"].append(sys_stats["gpu"][0].get("utilization", 0))
    if torch is not None and torch.cuda.is_available() and "gpu_memory_usage" in stats:
        stats["gpu_memory_usage"].append(torch.cuda.memory_allocated(0))


def train_model(
    train_file: str,
    test_file: Optional[str] = None,
    model_save_dir: str = MODEL_SAVE_DIR,
    tokenizer_path: str = "tokenizer.json",
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    epochs: int = DEFAULT_EPOCHS,
    d_model: int = DEFAULT_D_MODEL,
    nhead: int = DEFAULT_NHEAD,
    num_layers: int = DEFAULT_NUM_LAYERS,
    dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD,
    dropout: float = DEFAULT_DROPOUT,
    use_amp: bool = True,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    accumulation_steps: int = DEFAULT_ACCUMULATION_STEPS,
    device: Optional[torch.device] = None,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    resume_from: Optional[str] = None,
    auto_resume: bool = True,
    night_mode: bool = True,
    use_gradient_checkpointing: bool = USE_GRADIENT_CHECKPOINTING,
    use_checkpoint: bool = USE_CHECKPOINT,
    use_compile: bool = USE_COMPILE,
    use_weight_tying: bool = USE_WEIGHT_TYING,
    use_sliding_window: bool = USE_SLIDING_WINDOW,
    window_size: int = SWA_WINDOW_SIZE,
    mode: str = "modern",
    num_kv_heads: Optional[int] = NUM_KV_HEADS,
    use_moe: bool = False,
    num_experts: int = 8,
    top_k: int = 2,
    log_stats_interval: int = 100,
    seed: Optional[int] = None,
    num_workers: int = 0,
    use_mla: bool = False,
    mla_latent_dim: int = MLA_LATENT_DIM,
    mla_num_latent_heads: int = MLA_NUM_LATENT_HEADS,
) -> nn.Module:
    """Train a causal language model end-to-end with verified completed-epoch resume."""
    global TERMINATE_TRAINING, SAVE_CHECKPOINT_SIGNAL
    TERMINATE_TRAINING = SAVE_CHECKPOINT_SIGNAL = False
    if min(batch_size, context_length, epochs, checkpoint_every, accumulation_steps) < 1 or num_workers < 0:
        raise ValueError("Training sizes and checkpoint interval must be positive, workers non-negative")
    if seed is not None:
        torch.manual_seed(seed)

    device = resolve_device(device)
    logger.info(f"Training device: {device}")
    logger.info("Initial system statistics:")
    log_system_stats()

    batch_size, accumulation_steps = _apply_night_mode(night_mode, device, batch_size, accumulation_steps)
    os.makedirs(model_save_dir, exist_ok=True)

    logger.info(f"Loading tokenizer from {tokenizer_path}")
    tok = load_classical_tokenizer(tokenizer_path)
    vocab_size = len(tok.token_to_id)
    logger.info(f"Tokenizer loaded, vocab size: {vocab_size}")

    train_dataset, train_loader, test_dataset, test_loader = _create_pretrain_dataloaders(
        train_file, test_file, tok, context_length, batch_size, num_workers, device
    )

    arch = ModelArchitectureConfig(
        vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers,
        dim_feedforward=dim_feedforward, dropout=dropout, mode=mode, num_kv_heads=num_kv_heads,
        use_moe=use_moe, num_experts=num_experts, top_k=top_k, use_weight_tying=use_weight_tying,
        use_sliding_window=use_sliding_window, window_size=window_size, use_mla=use_mla,
        mla_latent_dim=mla_latent_dim, mla_num_latent_heads=mla_num_latent_heads,
    )
    logger.info(f"Creating model in {mode} mode")
    model = SimpleTransformer.from_config(arch, use_checkpoint=use_checkpoint or use_gradient_checkpointing).to(device)
    log_architecture_summary(logger, arch, device_type=device.type)

    if use_compile:
        logger.info("Compiling model with torch.compile()")
        model = torch.compile(model)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer, amp_dtype, scaler = _build_optimizer_and_amp(model, device, learning_rate, weight_decay, use_amp)
    scheduler = make_cosine_schedule_with_warmup(optimizer, warmup_steps=WARMUP_STEPS, total_steps=TOTAL_TRAINING_STEPS, min_lr_ratio=MIN_LR_RATIO)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    stats: Dict[str, List[Any]] = {
        "losses": [], "learning_rates": [], "epoch_times": [], "test_losses": [],
        "steps": [], "optimizer_updates": [], "tokens": [], "system_memory": [], "gpu_usage": [],
    }
    if torch is not None and torch.cuda.is_available():
        stats["gpu_memory_usage"] = []

    fingerprint = _resume_fingerprint(
        tokenizer_path,
        (train_dataset, test_dataset),
        (
            context_length, batch_size, num_workers, accumulation_steps, learning_rate, max_grad_norm, weight_decay,
            d_model, nhead, num_layers, dim_feedforward, dropout, device.type, amp_dtype,
            use_checkpoint, use_gradient_checkpointing, use_compile, use_weight_tying, use_sliding_window,
            window_size, mode, num_kv_heads, use_moe, num_experts, top_k,
            LABEL_SMOOTHING, WARMUP_STEPS, TOTAL_TRAINING_STEPS, MIN_LR_RATIO,
        )
        + (("modern-uncached-attention-v2",) if mode == "modern" else ())
        + (("mla-v1", mla_latent_dim, mla_num_latent_heads) if use_mla else ()),
    )
    initial_epoch, best_loss = 0, float("inf")
    resume = resume_from or (find_latest_checkpoint(model_save_dir) if auto_resume else None)
    if resume:
        initial_epoch, best_loss = load_checkpoint(
            resume, model, optimizer, scheduler, device, scaler=scaler, stats=stats, fingerprint=fingerprint
        )
        if initial_epoch >= epochs:
            raise ValueError("Checkpoint already reached the requested total epochs")
        logger.info(f"Restored complete epoch {initial_epoch} from {resume}")
    updates = stats["optimizer_updates"][-1] if stats["optimizer_updates"] else 0
    tokens = stats["tokens"][-1] if stats["tokens"] else 0

    _build_signal_handler()
    logger.info(f"Starting training: {epochs} epochs from epoch {initial_epoch + 1}")

    for epoch in range(initial_epoch, epochs):
        model.train()
        total_loss = 0.0
        epoch_start_time = time.time()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", ncols=100, leave=True, dynamic_ncols=True)
        optimizer.zero_grad()

        for step, batch in enumerate(pbar):
            if TERMINATE_TRAINING:
                raise InterruptedError("Training interrupted; only completed-epoch checkpoints can be resumed")
            input_ids, target_ids = _unpack_batch(batch, device)
            tokens += target_ids.numel()
            window_start = step - step % accumulation_steps
            window_size_steps = min(accumulation_steps, len(train_loader) - window_start)
            with autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype else nullcontext():
                outputs, _, aux_loss = model(input_ids, return_aux_loss=True)
                ce_loss = criterion(outputs.view(-1, outputs.size(-1)), target_ids.view(-1))
                loss = (ce_loss + aux_loss) / window_size_steps

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            (scaler.scale(loss) if scaler is not None else loss).backward()

            if (step + 1) % accumulation_steps == 0 or (step + 1) == len(train_loader):
                if max_grad_norm > 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=scaler is None)
                performed_update = True
                if scaler is not None:
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    performed_update = scaler.get_scale() >= old_scale
                else:
                    optimizer.step()
                optimizer.zero_grad()
                if performed_update:
                    scheduler.step()
                    updates += 1

            total_loss += loss.item() * window_size_steps
            avg_loss = total_loss / max(step + 1, 1)
            cur_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{cur_lr:.8f}"})
            _record_step_stats(
                stats, current_step=epoch * len(train_loader) + step, avg_loss=avg_loss,
                cur_lr=cur_lr, updates=updates, tokens=tokens, step=step, log_stats_interval=log_stats_interval,
            )

        epoch_loss = total_loss / max(len(train_loader), 1)
        epoch_elapsed = time.time() - epoch_start_time
        stats["epoch_times"].append(epoch_elapsed)
        logger.info(
            f"Epoch {epoch + 1}/{epochs} done – loss={epoch_loss:.4f}, "
            f"time={epoch_elapsed:.1f}s, optimizer_updates={updates}, tokens={tokens}"
        )
        logger.info("End of epoch system statistics:")
        log_system_stats()

        if TERMINATE_TRAINING:
            raise InterruptedError("Training interrupted; only completed-epoch checkpoints can be resumed")

        is_best = False
        if test_loader is not None:
            test_loss = evaluate_model(
                model, test_loader, criterion, device, use_amp=(use_amp and device.type == "cuda"), amp_dtype=amp_dtype
            )
            logger.info(f"Test loss: {test_loss:.4f}")
            stats["test_losses"].append(test_loss)
            if test_loss < best_loss:
                best_loss, is_best = test_loss, True

        if (epoch + 1) % checkpoint_every == 0 or is_best or epoch + 1 == epochs:
            save_checkpoint(
                epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                stats=stats, save_dir=model_save_dir, best_loss=best_loss,
                name=f"model_epoch_{epoch + 1}", is_best=is_best, fingerprint=fingerprint,
            )

    save_checkpoint(
        epoch=epochs - 1, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        stats=stats, save_dir=model_save_dir, best_loss=best_loss,
        name=f"final_model_v{VERSION}", fingerprint=fingerprint,
    )
    logger.info("✅ Training complete. Final model saved.")
    return model

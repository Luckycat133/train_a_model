"""Shared experimental trainer lifecycle, with optional Hugging Face Accelerate.

CPU tests cover optimizer accumulation and completed-epoch resume. Device-specific
precision and distributed execution require their own hardware validation.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
import glob
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional

from src.config import (
    DEFAULT_ACCUMULATION_STEPS, DEFAULT_BATCH_SIZE, DEFAULT_CHECKPOINT_EVERY, DEFAULT_CONTEXT_LENGTH,
    DEFAULT_D_MODEL, DEFAULT_DIM_FEEDFORWARD, DEFAULT_DROPOUT, DEFAULT_EPOCHS, DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_GRAD_NORM, DEFAULT_NHEAD, DEFAULT_NUM_LAYERS, DEFAULT_VOCAB_SIZE, DEFAULT_WEIGHT_DECAY,
    MIN_LR_RATIO, MLA_LATENT_DIM, MLA_NUM_LATENT_HEADS, MODEL_SAVE_DIR, TOTAL_TRAINING_STEPS, VERSION,
    WARMUP_STEPS
)
from src.logger import get_logger
from src.model_config import ModelArchitectureConfig
from src.training.runtime import (
    atomic_torch_save, sha256_file
)

try:
    import torch
    import torch.nn as nn
    from torch.amp import GradScaler
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LambdaLR
except Exception:  # pragma: no cover
    torch = None
    nn = None
    GradScaler = None

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(it, **k):  # type: ignore[misc]
        return it

try:
    from accelerate import Accelerator
    ACCELERATE_AVAILABLE = True
except ImportError:  # pragma: no cover
    Accelerator = None
    ACCELERATE_AVAILABLE = False

logger = get_logger("LingmaoMoyun.Training")


@dataclass
class TrainingConfig:
    """Unified training loop configuration with explicit architecture projection."""

    context_length: int = DEFAULT_CONTEXT_LENGTH
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    epochs: int = DEFAULT_EPOCHS
    accumulation_steps: int = DEFAULT_ACCUMULATION_STEPS
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    warmup_steps: int = WARMUP_STEPS
    total_steps: int = TOTAL_TRAINING_STEPS
    min_lr_ratio: float = MIN_LR_RATIO
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY
    log_interval: int = 100
    eval_interval: int = 500
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 0.001
    use_amp: bool = True
    amp_dtype: str = "bf16"
    seed: int = 42
    model_save_dir: str = MODEL_SAVE_DIR
    resume_from: Optional[str] = None
    auto_resume: bool = True

    d_model: int = DEFAULT_D_MODEL
    nhead: int = DEFAULT_NHEAD
    num_layers: int = DEFAULT_NUM_LAYERS
    dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD
    dropout: float = DEFAULT_DROPOUT
    vocab_size: int = DEFAULT_VOCAB_SIZE
    max_len: int = 4096

    mode: str = "modern"
    num_kv_heads: Optional[int] = None
    use_moe: bool = False
    num_experts: int = 8
    top_k: int = 2
    use_gradient_checkpointing: bool = False
    gradient_checkpointing_ratio: float = 1.0
    use_weight_tying: bool = True
    use_sliding_window: bool = False
    window_size: int = 512
    use_mla: bool = False
    mla_latent_dim: int = MLA_LATENT_DIM
    mla_num_latent_heads: int = MLA_NUM_LATENT_HEADS

    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    compile_backend: str = "inductor"
    compile_dynamic: bool = True

    def architecture_config(self, *, vocab_size: Optional[int] = None, **overrides: Any) -> ModelArchitectureConfig:
        """Extract pure ``ModelArchitectureConfig`` decoupled from training loop settings."""
        return ModelArchitectureConfig.from_source(
            self, vocab_size=self.vocab_size if vocab_size is None else vocab_size, **overrides
        )

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "TrainingConfig":
        """Create config from dictionary, supporting both prefixed and section-grouped nested keys."""
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        flat_config: Dict[str, Any] = {}

        def flatten(mapping: Dict[str, Any], prefix: str = "") -> None:
            for key, value in mapping.items():
                new_key = f"{prefix}_{key}" if prefix else key
                if isinstance(value, dict):
                    flatten(value, new_key)
                else:
                    if new_key in field_names:
                        flat_config[new_key] = value
                    elif key in field_names and key not in flat_config:
                        flat_config[key] = value

        flatten(config)
        return cls(**flat_config)


@dataclass
class TrainingStats:
    """Container for tracking training statistics."""

    losses: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)
    eval_losses: List[float] = field(default_factory=list)
    steps: List[int] = field(default_factory=list)
    best_loss: float = float("inf")
    current_epoch: int = 0
    current_step: int = 0
    optimizer_updates: int = 0
    best_epoch_loss: float = float("inf")
    patience_counter: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CheckpointManager:
    """Manages manual and Accelerate checkpoint save/load operations."""

    _CORE_KEYS = frozenset({
        "epoch", "step", "model_state_dict", "optimizer_state_dict",
        "scheduler_state_dict", "scaler_state_dict", "stats", "best_loss", "version",
    })

    def __init__(self, save_dir: str, version: str = VERSION):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.version = version

    def save(
        self, model: nn.Module, optimizer: Optional[Optimizer], scheduler: Optional[LambdaLR],
        scaler: Optional[GradScaler], stats: TrainingStats, epoch: int, step: int,
        extra_state: Optional[Dict[str, Any]] = None, is_best: bool = False
    ) -> Path:
        path = self.save_dir / f"checkpoint_epoch_{epoch + 1}_step_{step}.pt"
        checkpoint: Dict[str, Any] = {
            "epoch": epoch,
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "stats": stats.to_dict(),
            "best_loss": stats.best_loss,
            "version": self.version,
        }
        if extra_state:
            checkpoint.update(extra_state)
        atomic_torch_save(checkpoint, path)
        if is_best:
            atomic_torch_save(checkpoint, self.save_dir / "best_model.pt")
        return path

    def load(
        self, path: str, model: nn.Module, optimizer: Optional[Optimizer] = None,
        scheduler: Optional[LambdaLR] = None, device: Optional[torch.device] = None, *,
        expected_fingerprint: Optional[str] = None, restore_rng: bool = False
    ) -> tuple[int, int, float, Dict[str, Any]]:
        resolved_device = device or torch.device("cpu")
        ckpt = torch.load(path, map_location=resolved_device, weights_only=True)
        if expected_fingerprint is not None and ckpt.get("resume_fingerprint") != expected_fingerprint:
            raise ValueError("Checkpoint fingerprint does not match expected training contract")
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer and ckpt.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as exc:
                raise RuntimeError(f"Failed to restore optimizer state from checkpoint: {exc}") from exc
        if scheduler and ckpt.get("scheduler_state_dict") is not None:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as exc:
                raise RuntimeError(f"Failed to restore scheduler state from checkpoint: {exc}") from exc
        if restore_rng and torch is not None:
            cpu_rng_state = ckpt.get("cpu_rng_state")
            if cpu_rng_state is not None:
                torch.set_rng_state(cpu_rng_state.cpu() if hasattr(cpu_rng_state, "cpu") else cpu_rng_state)
            cuda_rng_state = ckpt.get("cuda_rng_state")
            if resolved_device.type == "cuda" and cuda_rng_state is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([
                    state.cpu() if hasattr(state, "cpu") else state for state in cuda_rng_state
                ])
        extra_state = {k: v for k, v in ckpt.items() if k not in self._CORE_KEYS}
        return ckpt.get("epoch", 0), ckpt.get("step", 0), ckpt.get("best_loss", float("inf")), extra_state

    def find_latest(self) -> Optional[str]:
        files = glob.glob(str(self.save_dir / "checkpoint_epoch_*.pt"))
        if not files:
            return None
        # Restoring backed-up files can change mtimes without changing progress.
        progress = []
        for filename in files:
            match = re.fullmatch(
                r"checkpoint_epoch_([1-9][0-9]*)_step_(0|[1-9][0-9]*)[.]pt",
                Path(filename).name,
            )
            if match is None:
                continue
            progress.append((int(match[1]), int(match[2]), filename))
        if len(progress) == len(files):
            return max(progress)[2]

        # Historical/custom or mixed names still use their original ordering.
        files.sort(key=os.path.getmtime, reverse=True)
        return files[0]

    def save_accelerate(self, accelerator: Any, name: str, contract: Dict[str, Any], stats: TrainingStats) -> Path:
        if name == "final":
            return self._save_final_accelerate(accelerator, contract, stats)
        target = self.save_dir / name
        marker = target / "trainer-manifest.json"
        if target.exists():
            self.validate_accelerate(target, contract)
            if accelerator.is_main_process:
                marker.unlink()
        accelerator.wait_for_everyone()
        accelerator.save_state(str(target))
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            self._write_accelerate_manifest(target, contract, stats)
        accelerator.wait_for_everyone()
        return target

    @staticmethod
    @contextmanager
    def _final_phase(accelerator: Any, phase: str):
        """Propagate an ordinary local failure before peers enter the next phase."""
        failed = True
        try:
            yield
            failed = False
        finally:
            if getattr(accelerator, "num_processes", 1) > 1:
                flag = torch.tensor(int(failed), device=accelerator.device)
                failures = accelerator.reduce(flag, reduction="sum").item()
                if failures and not failed:
                    raise RuntimeError(f"Final checkpoint {phase} failed on another process")

    def _save_final_accelerate(self, accelerator: Any, contract: Dict[str, Any], stats: TrainingStats) -> Path:
        """Keep existing finals immutable. A repeated save returns a fresh sibling, not a latest pointer."""
        processes = getattr(accelerator, "num_processes", 1)
        main = getattr(accelerator, "process_index", 0) == 0
        names = ["", ""]
        with ExitStack() as cleanup:
            with self._final_phase(accelerator, "preflight"):
                project = getattr(accelerator, "project_configuration", None)
                if getattr(project, "automatic_checkpoint_naming", False):
                    raise ValueError("Final checkpoint requires an explicit Accelerate output directory")
                if (getattr(project, "save_on_each_node", False) and not main
                        and accelerator.is_local_main_process):
                    raise ValueError("Final checkpoint requires one shared writer across nodes")
                target = self.save_dir / "final"
                if target.is_symlink():
                    raise ValueError("Final checkpoint must not be a symlink")
                existing = target.exists()
                if existing:
                    self.validate_accelerate(target, contract)
                if main:
                    folder = cleanup.enter_context(TemporaryDirectory(dir=self.save_dir, prefix=".final-"))
                    # Broadcast leaf names; each rank can mount the shared root at a different path.
                    names[0] = Path(folder).name
                    names[1] = names[0][1:] if existing else "final"

            if processes > 1:
                from accelerate.utils import broadcast_object_list
                broadcast_object_list(names)
            stage = self.save_dir / names[0] / "state"
            target = self.save_dir / names[1]
            with self._final_phase(accelerator, "shared directory check"):
                if not stage.parent.is_dir():
                    raise OSError("Final checkpoint requires a shared save directory")

            accelerator.wait_for_everyone()
            with self._final_phase(accelerator, "write"):
                actual = accelerator.save_state(str(stage))
                if actual is not None and not stage.samefile(actual):
                    raise ValueError("Accelerate wrote outside the requested staging directory")
            accelerator.wait_for_everyone()

            with self._final_phase(accelerator, "publication"):
                if main:
                    self._write_accelerate_manifest(stage, contract, stats)
                    manifest = self.validate_accelerate(stage, contract)
                    if any(f"random_states_{i}.pkl" not in manifest["artifacts"] for i in range(processes)):
                        raise ValueError("Final checkpoint is missing per-process RNG state")
                    if target.exists() or target.is_symlink():
                        raise FileExistsError(target)
                    stage.rename(target)
            accelerator.wait_for_everyone()
            return target

    def _write_accelerate_manifest(self, target: Path, contract: Dict[str, Any], stats: TrainingStats) -> None:
        marker = target / "trainer-manifest.json"
        artifacts = {item.name: sha256_file(item) for item in sorted(target.iterdir()) if item.is_file()}
        manifest = {
            "format": "lingmao-base-trainer-accelerate",
            "schema_version": 1,
            "version": self.version,
            "contract": contract,
            "completed_epoch": stats.current_epoch,
            "current_step": stats.current_step,
            "optimizer_updates": stats.optimizer_updates,
            "artifacts": artifacts,
        }
        temporary = target / ".trainer-manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, marker)

    def validate_accelerate(self, path: Path, contract: Dict[str, Any]) -> Dict[str, Any]:
        path = Path(path)
        marker = path / "trainer-manifest.json"
        try:
            manifest = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("Exact resume requires a valid completed-epoch trainer manifest") from error
        if (
            not isinstance(manifest, dict) or manifest.get("format") != "lingmao-base-trainer-accelerate"
            or type(manifest.get("schema_version")) is not int or manifest.get("schema_version") != 1
            or manifest.get("contract") != contract
        ):
            raise ValueError("Checkpoint trainer/configuration contract does not match this run")
        for key in ("completed_epoch", "current_step", "optimizer_updates"):
            if type(manifest.get(key)) is not int or manifest[key] < 0:
                raise ValueError("Checkpoint has invalid completed-epoch progress")
        artifacts = manifest.get("artifacts")
        required = {"optimizer.bin", "scheduler.bin"}
        if (
            not isinstance(artifacts, dict) or not required.issubset(artifacts)
            or not {"model.safetensors", "pytorch_model.bin"}.intersection(artifacts)
        ):
            raise ValueError("Checkpoint is missing required training state")
        # Ignore transient/external dotfiles and temp artifacts (.DS_Store, *.tmp, .*)
        # while still rejecting unexpected non-hidden checkpoint artifacts.
        observed = {
            item.name
            for item in path.iterdir()
            if item.name != marker.name and not item.name.startswith(".") and not item.name.endswith(".tmp")
        }
        if observed != set(artifacts):
            raise ValueError("Checkpoint artifact inventory does not match its manifest")
        for name, digest in artifacts.items():
            artifact = path / name
            if Path(name).name != name or artifact.is_symlink() or not artifact.is_file() or sha256_file(artifact) != digest:
                raise ValueError(f"Checkpoint artifact integrity check failed: {name}")
        return manifest

    def find_latest_accelerate(self, contract: Dict[str, Any]) -> Optional[str]:
        candidates = []
        for path in self.save_dir.glob("epoch_*_step_*"):
            if not path.is_dir() or path.is_symlink():
                continue
            try:
                manifest = self.validate_accelerate(path, contract)
            except ValueError:
                continue
            candidates.append((manifest["completed_epoch"], manifest["current_step"], str(path)))
        return max(candidates)[2] if candidates else None



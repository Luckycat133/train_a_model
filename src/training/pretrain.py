"""Pretraining trainer for causal language modeling built on ``BaseTrainer`` and ``runtime``."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Dict, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.config import (
    DEFAULT_ACCUMULATION_STEPS, DEFAULT_BATCH_SIZE, DEFAULT_CHECKPOINT_EVERY, DEFAULT_CONTEXT_LENGTH,
    DEFAULT_D_MODEL, DEFAULT_DIM_FEEDFORWARD, DEFAULT_DROPOUT, DEFAULT_EPOCHS, DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_GRAD_NORM, DEFAULT_NHEAD, DEFAULT_NUM_LAYERS, DEFAULT_WEIGHT_DECAY, LABEL_SMOOTHING,
    MODEL_SAVE_DIR, NUM_KV_HEADS, SWA_WINDOW_SIZE, USE_GRADIENT_CHECKPOINTING, USE_SLIDING_WINDOW,
    USE_WEIGHT_TYING
)
from src.logger import get_logger
from src.model import SimpleTransformer
from src.training.runtime import (
    attach_mla_metadata, build_clm_dataloaders, compute_clm_loss, load_classical_tokenizer,
    log_architecture_summary
)
from .base_trainer import BaseTrainer, TrainingConfig

logger = get_logger("LingmaoMoyun.Pretrain")


@dataclass
class CausalLMTrainingConfig(TrainingConfig):
    """Configuration for causal language model pretraining."""

    tokenizer_path: str = "tokenizer.json"
    train_file: Optional[str] = None
    test_file: Optional[str] = None
    stride: Optional[int] = None
    max_chunks: Optional[int] = None
    label_smoothing: float = LABEL_SMOOTHING


class CausalLanguageModelTrainer(BaseTrainer):
    """Causal LM pretraining trainer sharing ``SimpleTransformer.from_config`` and ``runtime`` helpers."""

    def __init__(
        self, config: Optional[CausalLMTrainingConfig] = None, model: Optional[nn.Module] = None,
        train_loader: Optional[DataLoader] = None, eval_loader: Optional[DataLoader] = None,
        accelerator: Optional[Any] = None, tokenizer: Optional[Any] = None,
        device: Optional[torch.device] = None, use_accelerate: bool = True
    ):
        if config is None:
            config = CausalLMTrainingConfig()
        super().__init__(
            config=config, model=model, train_loader=train_loader, eval_loader=eval_loader, device=device,
            use_accelerate=use_accelerate, accelerator=accelerator
        )
        self.tokenizer = tokenizer
        self._vocab_size = config.vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @vocab_size.setter
    def vocab_size(self, value: int) -> None:
        if value != self._vocab_size:
            self._vocab_size = value
            if self.model is not None:
                logger.info(f"Vocab size changed to {value}, model will be rebuilt")

    def _ensure_tokenizer_if_available(self) -> None:
        tokenizer_path = getattr(self.config, "tokenizer_path", "tokenizer.json")
        if self.tokenizer is None and tokenizer_path and os.path.exists(tokenizer_path):
            try:
                self.tokenizer = load_classical_tokenizer(tokenizer_path)
            except Exception as exc:
                logger.warning(f"Failed to load tokenizer: {exc}")
        if self.tokenizer is not None and hasattr(self.tokenizer, "token_to_id"):
            self._vocab_size = len(self.tokenizer.token_to_id)

    def build_model(self) -> nn.Module:
        if self.model is not None:
            return self.model
        if getattr(self.config, "train_file", None) or self.tokenizer is not None:
            self._ensure_tokenizer_if_available()

        arch = self.config.architecture_config(vocab_size=self._vocab_size)
        model = SimpleTransformer.from_config(
            arch, use_checkpoint=self.config.use_gradient_checkpointing,
            gradient_checkpointing_ratio=self.config.gradient_checkpointing_ratio
        )
        logger.info(f"Model built with {sum(p.numel() for p in model.parameters()):,} parameters")
        log_architecture_summary(logger, arch, device_type=self.device.type)
        return model

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.criterion is None:
            self.criterion = nn.CrossEntropyLoss(
                label_smoothing=getattr(self.config, "label_smoothing", 0.0)
            )
        loss, accuracy = compute_clm_loss(
            self.model, batch["input_ids"], batch["target_ids"], self.criterion, include_aux_loss=True,
            compute_accuracy=True
        )
        return loss, {"loss": loss.item(), "accuracy": accuracy or 0.0}

    def _get_extra_checkpoint_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {"vocab_size": self._vocab_size, "trainer_type": "causal_lm"}
        if self.model is not None:
            attach_mla_metadata(state, self.model)
        return state

    def create_dataloaders(
        self, train_file: str, test_file: Optional[str] = None, batch_size: Optional[int] = None,
        num_workers: int = 0
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        self._ensure_tokenizer_if_available()
        effective_bs = self.config.batch_size if batch_size is None else batch_size
        _, train_loader, _, eval_loader = build_clm_dataloaders(
            train_file, test_file, tokenizer=self.tokenizer, context_length=self.config.context_length,
            batch_size=effective_bs, num_workers=num_workers, pin_memory=self.device.type == "cuda",
            stride=getattr(self.config, "stride", None),
            max_chunks=getattr(self.config, "max_chunks", None), skip_missing_test=True, log=logger
        )
        return train_loader, eval_loader

    @classmethod
    def from_config_file(
        cls, config_path: str, accelerator: Optional[Any] = None
    ) -> "CausalLanguageModelTrainer":
        import yaml

        with open(config_path, "r", encoding="utf-8") as handle:
            config_dict = yaml.safe_load(handle) or {}
        merged = {**config_dict.get("model", {}), **config_dict.get("training", {})}
        config = CausalLMTrainingConfig.from_dict(merged)
        trainer = cls(config=config, accelerator=accelerator)
        if config.train_file:
            trainer.train_loader, trainer.eval_loader = trainer.create_dataloaders(
                train_file=config.train_file, test_file=config.test_file
            )
        return trainer


def create_pretrain_trainer(
    train_file: str, test_file: Optional[str] = None, model_save_dir: str = MODEL_SAVE_DIR,
    tokenizer_path: str = "tokenizer.json", context_length: int = DEFAULT_CONTEXT_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE, learning_rate: float = DEFAULT_LEARNING_RATE,
    epochs: int = DEFAULT_EPOCHS, d_model: int = DEFAULT_D_MODEL, nhead: int = DEFAULT_NHEAD,
    num_layers: int = DEFAULT_NUM_LAYERS, dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD,
    dropout: float = DEFAULT_DROPOUT, accumulation_steps: int = DEFAULT_ACCUMULATION_STEPS,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM, weight_decay: float = DEFAULT_WEIGHT_DECAY,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY, use_amp: bool = True, mode: str = "modern",
    num_kv_heads: Optional[int] = NUM_KV_HEADS, use_moe: bool = False, num_experts: int = 8, top_k: int = 2,
    use_gradient_checkpointing: bool = USE_GRADIENT_CHECKPOINTING,
    use_weight_tying: bool = USE_WEIGHT_TYING, use_sliding_window: bool = USE_SLIDING_WINDOW,
    window_size: int = SWA_WINDOW_SIZE, accelerator: Optional[Any] = None, num_workers: int = 0,
    device: Optional[torch.device] = None, use_accelerate: bool = True, **kwargs
) -> CausalLanguageModelTrainer:
    field_names = set(CausalLMTrainingConfig.__dataclass_fields__)
    extra = {k: v for k, v in kwargs.items() if k in field_names}
    config = CausalLMTrainingConfig(
        train_file=train_file, test_file=test_file, model_save_dir=model_save_dir, tokenizer_path=tokenizer_path,
        context_length=context_length, batch_size=batch_size, learning_rate=learning_rate, epochs=epochs,
        accumulation_steps=accumulation_steps, max_grad_norm=max_grad_norm, weight_decay=weight_decay,
        checkpoint_every=checkpoint_every, use_amp=use_amp, d_model=d_model, nhead=nhead,
        num_layers=num_layers, dim_feedforward=dim_feedforward, dropout=dropout, mode=mode,
        num_kv_heads=num_kv_heads, use_moe=use_moe, num_experts=num_experts, top_k=top_k,
        use_gradient_checkpointing=use_gradient_checkpointing, use_weight_tying=use_weight_tying,
        use_sliding_window=use_sliding_window, window_size=window_size, **extra
    )
    trainer = CausalLanguageModelTrainer(
        config=config, accelerator=accelerator, device=device, use_accelerate=use_accelerate
    )
    trainer.train_loader, trainer.eval_loader = trainer.create_dataloaders(
        train_file=train_file, test_file=test_file, num_workers=num_workers
    )
    return trainer

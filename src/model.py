"""Model architecture definitions for the Lingmao Moyun training system.

Supports modern causal Transformer components (RoPE, SwiGLU, GQA, SWA, MoE, and
Multi-Head Latent Attention) alongside the legacy sinusoidal encoder baseline.
"""

from __future__ import annotations

import math
from typing import Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.utils.checkpoint
except Exception:  # pragma: no cover - fallback for lightweight non-PyTorch environments
    torch = None
    F = None

    class nn:  # type: ignore[no-redef]
        class Module: pass
        class Embedding: pass
        class Linear: pass
        class Dropout: pass
        class TransformerEncoderLayer: pass
        class TransformerEncoder: pass
        class CrossEntropyLoss: pass


TORCH_AVAILABLE = torch is not None

from src.config import (
    DEFAULT_D_MODEL, DEFAULT_DIM_FEEDFORWARD, DEFAULT_DROPOUT, DEFAULT_MAX_LEN, DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS, MLA_LATENT_DIM, MLA_NUM_LATENT_HEADS, SWA_WINDOW_SIZE, USE_SLIDING_WINDOW, USE_WEIGHT_TYING
)
from src.model_config import ModelArchitectureConfig


from src.model_layers import (
    MoELayer,
    ModernAttention,
    ModernTransformerBlock,
    MultiHeadLatentAttention,
    PositionalEncoding,
    RotaryEmbedding,
    SwiGLUFFN,
    _masked_attention_weights,
    _to_additive_mask,
    _validate_and_reshape_mask,
)

__all__ = [
    "MoELayer",
    "ModernAttention",
    "ModernTransformerBlock",
    "MultiHeadLatentAttention",
    "PositionalEncoding",
    "RotaryEmbedding",
    "SimpleTransformer",
    "SwiGLUFFN",
    "TORCH_AVAILABLE",
    "_masked_attention_weights",
    "_to_additive_mask",
    "_validate_and_reshape_mask",
]

class SimpleTransformer(nn.Module):
    """Causal Transformer language model supporting decoupled ``ModelArchitectureConfig``."""

    def __init__(
        self, vocab_size: Optional[int] = None, d_model: int = DEFAULT_D_MODEL, nhead: int = DEFAULT_NHEAD,
        num_layers: int = DEFAULT_NUM_LAYERS, dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD,
        dropout: float = DEFAULT_DROPOUT, max_len: int = DEFAULT_MAX_LEN, mode: str = "modern",
        num_kv_heads: Optional[int] = None, use_moe: bool = False, num_experts: int = 8, top_k: int = 2,
        rope_scaling: Optional[dict] = None, use_checkpoint: bool = False,
        use_weight_tying: bool = USE_WEIGHT_TYING, use_sliding_window: bool = USE_SLIDING_WINDOW,
        window_size: int = SWA_WINDOW_SIZE, use_mla: bool = False, mla_latent_dim: int = MLA_LATENT_DIM,
        mla_num_latent_heads: int = MLA_NUM_LATENT_HEADS, gradient_checkpointing: Optional[bool] = None,
        gradient_checkpointing_ratio: float = 1.0, *, arch_config: Optional[ModelArchitectureConfig] = None
    ) -> None:
        super().__init__()
        if arch_config is None:
            if vocab_size is None:
                raise TypeError("SimpleTransformer requires vocab_size or arch_config")
            arch = ModelArchitectureConfig(
                vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward,
                dropout=dropout, max_len=max_len, mode=mode, num_kv_heads=num_kv_heads, use_moe=use_moe,
                num_experts=num_experts, top_k=top_k, rope_scaling=rope_scaling,
                use_weight_tying=use_weight_tying, use_sliding_window=use_sliding_window,
                window_size=window_size, use_mla=use_mla, mla_latent_dim=mla_latent_dim,
                mla_num_latent_heads=mla_num_latent_heads
            )
        else:
            arch = ModelArchitectureConfig.from_source(arch_config, vocab_size=vocab_size) if vocab_size is not None else arch_config
        arch.validate()

        self.arch_config = arch
        self.mode = arch.mode
        self.mla_config = arch.mla_metadata()
        self.d_model = arch.d_model
        self.gradient_checkpointing = use_checkpoint if gradient_checkpointing is None else gradient_checkpointing
        self.set_gradient_checkpointing_ratio(gradient_checkpointing_ratio)
        self.use_weight_tying = arch.use_weight_tying
        self._tied_weights = False

        if arch.mode == "legacy":
            self.embedding = nn.Embedding(arch.vocab_size, arch.d_model)
            self.pos_encoder = PositionalEncoding(arch.d_model, arch.dropout, max_len=arch.max_len)
            encoder_layer = nn.TransformerEncoderLayer(
                arch.d_model, arch.nhead, arch.dim_feedforward, arch.dropout, batch_first=True
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, arch.num_layers)
        else:
            self.embedding = nn.Embedding(arch.vocab_size, arch.d_model)
            block_kwargs = arch.to_block_kwargs()
            self.transformer_blocks = nn.ModuleList([ModernTransformerBlock(**block_kwargs) for _ in range(arch.num_layers)])
            self.norm = nn.RMSNorm(arch.d_model)

        self.output_layer = nn.Linear(arch.d_model, arch.vocab_size)
        self.max_len = arch.max_len
        if arch.use_weight_tying and arch.mode == "modern":
            self.tie_weights()
        self._init_parameters()

    @classmethod
    def from_config(
        cls, arch_config: ModelArchitectureConfig, *, use_checkpoint: bool = False,
        gradient_checkpointing: Optional[bool] = None, gradient_checkpointing_ratio: float = 1.0
    ) -> "SimpleTransformer":
        return cls(
            arch_config=arch_config, use_checkpoint=use_checkpoint, gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_ratio=gradient_checkpointing_ratio
        )

    @property
    def use_checkpoint(self) -> bool:
        return self.gradient_checkpointing

    @use_checkpoint.setter
    def use_checkpoint(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False

    def set_gradient_checkpointing_ratio(self, ratio: float) -> None:
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("gradient checkpointing ratio must be between 0 and 1")
        if self.mode == "legacy" and ratio not in (0.0, 1.0):
            raise ValueError("legacy checkpointing ratio must be 0 or 1")
        self.gradient_checkpointing_ratio = ratio

    def _init_parameters(self) -> None:
        if self.mode == "modern":
            for name, param in self.named_parameters():
                if param.dim() > 1:
                    nn.init.normal_(param, mean=0.0, std=0.01 if "w2" in name else 0.02)
        else:
            for param in self.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)

    def tie_weights(self) -> None:
        if not self._tied_weights:
            self.output_layer.weight = self.embedding.weight
            self._tied_weights = True

    def untie_weights(self) -> None:
        if self._tied_weights:
            self.output_layer.weight = nn.Parameter(self.output_layer.weight.clone())
            self._tied_weights = False

    def forward(
        self, src: torch.Tensor, attention_mask=None, use_cache: bool = False,
        past_key_values: Optional[tuple] = None, return_aux_loss: bool = False
    ):
        present = None
        total_aux_loss = torch.tensor(0.0, device=src.device, dtype=src.dtype) if torch is not None else 0.0

        if self.mode == "legacy":
            src = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
            causal_mask = torch.triu(torch.ones(src.shape[1], src.shape[1], device=src.device, dtype=torch.bool), diagonal=1)
            if self.training and torch.is_grad_enabled() and self.gradient_checkpointing and self.gradient_checkpointing_ratio > 0:
                output = torch.utils.checkpoint.checkpoint(
                    self.transformer_encoder, src, mask=causal_mask, is_causal=True, use_reentrant=False
                )
            else:
                output = self.transformer_encoder(src, mask=causal_mask, is_causal=True)
        else:
            src = self.embedding(src)
            checkpoint_blocks = (
                self.training and torch.is_grad_enabled() and self.gradient_checkpointing and not use_cache and past_key_values is None
            )
            new_past_key_values = []
            checkpoint_count = int(len(self.transformer_blocks) * self.gradient_checkpointing_ratio)
            for idx, block in enumerate(self.transformer_blocks):
                if checkpoint_blocks and idx < checkpoint_count:
                    src, present_i, aux_loss = torch.utils.checkpoint.checkpoint(block, src, attention_mask, use_reentrant=False)
                else:
                    past = past_key_values[idx] if past_key_values is not None else None
                    src, present_i, aux_loss = block(src, attention_mask=attention_mask, use_cache=use_cache, past_key_values=past)
                total_aux_loss = total_aux_loss + aux_loss
                if use_cache:
                    new_past_key_values.append(present_i)
            present = tuple(new_past_key_values) if use_cache else None
            output = self.norm(src)

        output = self.output_layer(output)
        if return_aux_loss:
            return output, present, total_aux_loss
        return (output, present) if use_cache else output

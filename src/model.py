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
    DEFAULT_NUM_LAYERS, MLA_LATENT_DIM, MLA_NUM_LATENT_HEADS, SWA_WINDOW_SIZE, USE_FLASH_ATTENTION,
    USE_SLIDING_WINDOW, USE_WEIGHT_TYING
)
from src.model_config import ModelArchitectureConfig


def _validate_and_reshape_mask(
    attention_mask: torch.Tensor, *, batch: int, heads: int, query_len: int, key_len: int, device: torch.device
) -> torch.Tensor:
    """Validate rank/prefix coverage of an attention mask and reshape to ``[B, H, Q, K]`` broadcastable."""
    mask = attention_mask.to(device=device)
    if mask.ndim == 2:
        mask = mask[:, None, None, :]
    elif mask.ndim == 3:
        mask = mask[:, None, :, :]
    elif mask.ndim != 4:
        raise ValueError("Attention mask must have rank 2, 3, or 4")
    if (
        mask.shape[-1] != key_len or mask.shape[-2] not in (1, query_len) or mask.shape[0] not in (1, batch)
        or mask.shape[1] not in (1, heads)
    ):
        raise ValueError("Attention mask must cover current queries and the full KV prefix")
    return mask


def _to_additive_mask(
    attention_mask: torch.Tensor, *, batch: int, heads: int, query_len: int, key_len: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Convert validated rank-2/3/4 boolean, integer, or additive float masks to ``dtype`` additive biases."""
    raw = _validate_and_reshape_mask(
        attention_mask, batch=batch, heads=heads, query_len=query_len, key_len=key_len, device=device
    )
    if raw.is_floating_point():
        return raw.to(dtype=dtype)
    return torch.zeros(raw.shape, dtype=dtype, device=device).masked_fill(~raw.to(dtype=torch.bool), float("-inf"))


def _masked_attention_weights(
    scores: torch.Tensor, *, is_causal: bool, query_offset: int, dropout_p: float, training: bool
) -> torch.Tensor:
    """Apply optional causal masking, guard fully masked query rows, and compute attention weights."""
    if is_causal:
        q_len, k_len = scores.shape[-2], scores.shape[-1]
        q_pos = torch.arange(query_offset, query_offset + q_len, device=scores.device)
        k_pos = torch.arange(k_len, device=scores.device)
        scores = scores.masked_fill(k_pos[None, :] > q_pos[:, None], float("-inf"))
    valid = scores.ne(float("-inf")).any(dim=-1, keepdim=True)
    weights = F.softmax(scores.masked_fill(~valid, 0), dim=-1).masked_fill(~valid, 0)
    return F.dropout(weights, p=dropout_p, training=training)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding retained for legacy mode compatibility."""

    def __init__(self, d_model: int, dropout: float = DEFAULT_DROPOUT, max_len: int = DEFAULT_MAX_LEN) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class RotaryEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE) with optional YaRN-style context scaling."""

    def __init__(
        self, dim: int, max_seq_len: int = DEFAULT_MAX_LEN, base: float = 10000.0, rope_scaling: Optional[dict] = None
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.rope_scaling = rope_scaling
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        if self.rope_scaling is not None:
            factor = self.rope_scaling.get("factor", 1.0)
            original_max = self.rope_scaling.get("original_max_len", self.max_seq_len)
            scale = (t >= original_max).float().unsqueeze(-1)
            freqs = freqs * (1 - scale) + freqs * (1.0 / factor) * scale
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        cos, sin = self.cos_cached[:seq_len], self.sin_cached[:seq_len]
        return (cos.to(device), sin.to(device)) if device is not None else (cos, sin)

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def apply_rotary_qk(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_b, sin_b = cos.unsqueeze(0).unsqueeze(2), sin.unsqueeze(0).unsqueeze(2)
        return (q * cos_b) + (self.rotate_half(q) * sin_b), (k * cos_b) + (self.rotate_half(k) * sin_b)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network ``W2(SiLU(W1 x) * W3 x)``."""

    def __init__(self, d_model: int, dim_feedforward: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.w2 = nn.Linear(dim_feedforward, d_model, bias=False)
        self.w3 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.act(self.w1(x)) * self.w3(x))


class MoELayer(nn.Module):
    """Top-k Mixture-of-Experts FFN with normalized load-balancing auxiliary loss."""

    def __init__(
        self, d_model: int, dim_feedforward: int, num_experts: int = 8, top_k: int = 2, router_bias: bool = False,
        aux_loss_coef: float = 0.01
    ) -> None:
        super().__init__()
        if num_experts < 1 or top_k < 1 or top_k > num_experts:
            raise ValueError("MoE requires 1 <= top_k <= num_experts")
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_coef = aux_loss_coef
        self.router = nn.Linear(d_model, num_experts, bias=router_bias)
        self.experts = nn.ModuleList(SwiGLUFFN(d_model, dim_feedforward) for _ in range(num_experts))
        self.register_buffer("expert_load", torch.zeros(num_experts), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, dim = x.shape
        x_flat = x.view(-1, dim)
        num_tokens = batch * length

        router_probs = F.softmax(self.router(x_flat), dim=-1).to(x.dtype)
        weights, indices = torch.topk(router_probs, self.top_k, dim=-1)
        weights = weights.to(x.dtype)
        out = torch.zeros_like(x_flat)

        token_load = router_probs.mean(dim=0)
        if self.aux_loss_coef > 0 and self.training:
            selected_load = (
                torch.bincount(indices.reshape(-1), minlength=self.num_experts).to(router_probs.dtype)
                / (num_tokens * self.top_k)
            )
            aux_loss = (token_load * selected_load).sum() * self.num_experts * self.aux_loss_coef
        else:
            aux_loss = torch.zeros(1, device=x.device, dtype=x.dtype)

        for k_idx in range(self.top_k):
            expert_weights, expert_ids = weights[:, k_idx], indices[:, k_idx]
            for expert_id in range(self.num_experts):
                token_mask = expert_ids == expert_id
                if token_mask.any():
                    out[token_mask] += self.experts[expert_id](x_flat[token_mask]) * expert_weights[token_mask].unsqueeze(-1)

        with torch.no_grad():
            self.expert_load = token_load.detach() if self.training else self.expert_load
        return out.view(batch, length, dim), aux_loss


class ModernAttention(nn.Module):
    """Causal attention with PyTorch SDPA, RoPE, compact GQA KV cache, and SWA."""

    def __init__(
        self, d_model: int, num_heads: int, num_kv_heads: Optional[int] = None, dropout: float = 0.0,
        max_seq_len: int = DEFAULT_MAX_LEN, rope_scaling: Optional[dict] = None,
        attention_dropout: float = 0.05, use_flash_attention: bool = USE_FLASH_ATTENTION,
        use_sliding_window: bool = USE_SLIDING_WINDOW, window_size: int = SWA_WINDOW_SIZE
    ) -> None:
        super().__init__()
        if num_heads < 1 or d_model < num_heads or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if num_kv_heads is not None and num_kv_heads < 1:
            raise ValueError("num_kv_heads must be positive when specified")
        self.num_heads = num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if self.num_kv_heads > self.num_heads or self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads and >= num_kv_heads")
        self.head_dim = d_model // num_heads
        self.use_sliding_window = use_sliding_window
        self.window_size = window_size

        self.q_proj = nn.Linear(d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = attention_dropout
        self.use_flash_attention = use_flash_attention
        self.rotary = RotaryEmbedding(dim=self.head_dim, max_seq_len=max_seq_len, rope_scaling=rope_scaling)

    def _naive_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, is_causal: bool = True
    ) -> torch.Tensor:
        length, head_dim, key_length = q.shape[1], q.shape[3], k.shape[1]
        scores = torch.matmul(q.transpose(1, 2), k.transpose(1, 2).transpose(-2, -1)) / math.sqrt(head_dim)
        if is_causal:
            q_pos = torch.arange(key_length - length, key_length, device=q.device)
            k_pos = torch.arange(key_length, device=q.device)
            scores = scores.masked_fill(k_pos[None, :] > q_pos[:, None], float("-inf"))
        if attention_mask is not None:
            scores = scores + attention_mask
        attn_weights = _masked_attention_weights(
            scores, is_causal=False, query_offset=0, dropout_p=self.attention_dropout, training=self.training
        )
        return torch.matmul(attn_weights, v.transpose(1, 2)).transpose(1, 2)

    def _attend(self, q, k, v, attention_mask, is_causal):
        batch, length, heads, _ = q.shape
        key_length = k.shape[1]
        past_length = key_length - length
        attn_mask = (
            _to_additive_mask(
            attention_mask, batch=batch, heads=heads, query_len=length, key_len=key_length, device=q.device, dtype=q.dtype
            ) if attention_mask is not None else None
        )

        if self.use_sliding_window or (is_causal and (attn_mask is not None or past_length)):
            q_pos = torch.arange(past_length, key_length, device=q.device)
            k_pos = torch.arange(key_length, device=q.device)
            offset = q_pos[:, None] - k_pos[None, :]
            allowed = offset >= 0 if is_causal else torch.ones_like(offset, dtype=torch.bool)
            if self.use_sliding_window:
                allowed = allowed & (offset < self.window_size)
            if attn_mask is None:
                attn_mask = torch.zeros((length, key_length), device=q.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(~allowed, float("-inf"))
            is_causal = False

        if not self.use_flash_attention:
            return self._naive_attention(q, k, v, attn_mask, is_causal)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask,
            dropout_p=self.attention_dropout if self.training else 0.0, is_causal=is_causal
        ).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, is_causal: bool = True,
        use_cache: bool = False, past_key_values: Optional[tuple] = None
    ) -> tuple[torch.Tensor, Optional[tuple]]:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)

        past_length = 0
        if past_key_values is not None:
            if (
                not isinstance(past_key_values, tuple) or len(past_key_values) != 2 or past_key_values[0].ndim != 4
                or past_key_values[1].shape != past_key_values[0].shape
                or past_key_values[0].shape[0] != batch
                or past_key_values[0].shape[2:] != (self.num_kv_heads, self.head_dim)
            ):
                raise ValueError("Invalid KV cache shape")
            past_length = past_key_values[0].shape[1]

        cos, sin = self.rotary(past_length + length, device=x.device)
        q, k = self.rotary.apply_rotary_qk(q, k, cos[past_length : past_length + length], sin[past_length : past_length + length])

        if past_key_values is not None:
            past_k, past_v = past_key_values
            k, v = torch.cat([past_k, k], dim=1), torch.cat([past_v, v], dim=1)

        present_key_values = (k, v) if use_cache else None
        if self.num_kv_heads < self.num_heads:
            reps = self.num_heads // self.num_kv_heads
            k, v = k.repeat_interleave(reps, dim=2), v.repeat_interleave(reps, dim=2)

        output = self._attend(q, k, v, attention_mask, is_causal)
        return self.o_proj(output.reshape(batch, length, -1)), present_key_values


class MultiHeadLatentAttention(nn.Module):
    """Joint low-rank K/V attention with a decoupled shared RoPE key."""

    def __init__(
        self, d_model: int, num_heads: int, latent_dim: int = MLA_LATENT_DIM,
        num_latent_heads: int = MLA_NUM_LATENT_HEADS, dropout: float = 0.0,
        max_seq_len: int = DEFAULT_MAX_LEN, rope_scaling: Optional[dict] = None,
        attention_dropout: Optional[float] = None
    ) -> None:
        super().__init__()
        if num_heads < 1 or d_model < num_heads or d_model % num_heads:
            raise ValueError("MLA requires d_model divisible by num_heads")
        if (
            num_latent_heads < 1 or latent_dim < num_latent_heads or latent_dim % num_latent_heads
            or num_heads % num_latent_heads
        ):
            raise ValueError("MLA latent_dim and num_heads must divide evenly into latent groups")
        self.num_heads = num_heads
        self.num_latent_heads = num_latent_heads
        self.head_dim = d_model // num_heads
        self.pos_dim = max(2, 2 * (self.head_dim // 4))
        self.latent_dim = latent_dim
        self.group_dim = latent_dim // num_latent_heads
        self.heads_per_group = num_heads // num_latent_heads
        self.use_sliding_window = False
        self.attention_dropout = dropout if attention_dropout is None else attention_dropout

        self.q_content = nn.Linear(d_model, d_model, bias=False)
        self.q_position = nn.Linear(d_model, num_heads * self.pos_dim, bias=False)
        self.k_position = nn.Linear(d_model, self.pos_dim, bias=False)
        self.kv_down = nn.Linear(d_model, latent_dim, bias=False)
        self.k_up = nn.Linear(self.group_dim, d_model, bias=False)
        self.v_up = nn.Linear(self.group_dim, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rotary = RotaryEmbedding(self.pos_dim, max_seq_len, rope_scaling=rope_scaling)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, is_causal: bool = True,
        use_cache: bool = False, past_key_values: Optional[tuple] = None
    ) -> tuple[torch.Tensor, Optional[tuple]]:
        batch, length, _ = x.shape
        groups, heads, rank = self.num_latent_heads, self.heads_per_group, self.group_dim
        latent = self.kv_down(x).reshape(batch, length, groups, rank)
        q_pos = self.q_position(x).reshape(batch, length, self.num_heads, self.pos_dim)
        k_pos = self.k_position(x)

        offset = 0
        if past_key_values is not None:
            if not isinstance(past_key_values, tuple) or len(past_key_values) != 2:
                raise ValueError("Invalid MLA cache shape")
            past_latent, past_pos = past_key_values
            if (
                past_latent.ndim != 4 or past_latent.shape[0] != batch or past_latent.shape[2:] != (groups, rank)
                or past_pos.shape != (batch, past_latent.shape[1], self.pos_dim)
            ):
                raise ValueError("Invalid MLA cache shape")
            offset = past_latent.shape[1]

        total = offset + length
        cos, sin = self.rotary(total, device=x.device)
        q_pos, k_pos = self.rotary.apply_rotary_qk(
            q_pos, k_pos.unsqueeze(2), cos[offset:].to(q_pos.dtype), sin[offset:].to(q_pos.dtype)
        )
        k_pos = k_pos.squeeze(2)
        if past_key_values is not None:
            latent = torch.cat((past_latent, latent), dim=1)
            k_pos = torch.cat((past_pos, k_pos), dim=1)

        q = self.q_content(x).reshape(batch, length, groups, heads, self.head_dim)
        k_weight = self.k_up.weight.reshape(groups, heads, self.head_dim, rank)
        v_weight = self.v_up.weight.reshape(groups, heads, self.head_dim, rank)
        q_latent = torch.einsum("blghd,ghdr->blghr", q, k_weight)
        content = torch.einsum("blghr,btgr->bghlt", q_latent, latent)
        position = torch.einsum("blhp,btp->bhlt", q_pos, k_pos).reshape(batch, groups, heads, length, total)
        scores = ((content + position) / math.sqrt(self.head_dim + self.pos_dim)).reshape(
            batch, self.num_heads, length, total
        )

        if attention_mask is not None:
            scores = scores + _to_additive_mask(
                attention_mask, batch=batch, heads=self.num_heads, query_len=length, key_len=total, device=x.device,
                dtype=scores.dtype
            )

        weights = _masked_attention_weights(
            scores, is_causal=is_causal, query_offset=offset, dropout_p=self.attention_dropout, training=self.training
        )
        mixed = torch.einsum("bghlt,btgr->blghr", weights.reshape(batch, groups, heads, length, total), latent)
        output = torch.einsum("blghr,ghdr->blghd", mixed, v_weight).reshape(batch, length, -1)
        return self.o_proj(output), (latent, k_pos) if use_cache else None


class ModernTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with ModernAttention/MLA and SwiGLU/MoE."""

    def __init__(
        self, d_model: int, num_heads: int, num_kv_heads: Optional[int] = None,
        dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD, dropout: float = DEFAULT_DROPOUT,
        use_moe: bool = False, num_experts: int = 8, top_k: int = 2, activation: str = "silu",
        max_seq_len: int = DEFAULT_MAX_LEN, rope_scaling: Optional[dict] = None,
        attention_dropout: float = 0.05, use_sliding_window: bool = USE_SLIDING_WINDOW,
        window_size: int = SWA_WINDOW_SIZE, use_mla: bool = False, mla_latent_dim: int = MLA_LATENT_DIM,
        mla_num_latent_heads: int = MLA_NUM_LATENT_HEADS
    ) -> None:
        super().__init__()
        if use_mla:
            if use_sliding_window:
                raise ValueError("Sliding-window attention is not supported with MLA")
            self.attention = MultiHeadLatentAttention(
                d_model=d_model, num_heads=num_heads, latent_dim=mla_latent_dim, num_latent_heads=mla_num_latent_heads,
                max_seq_len=max_seq_len, rope_scaling=rope_scaling, attention_dropout=attention_dropout
            )
        else:
            self.attention = ModernAttention(
                d_model=d_model, num_heads=num_heads, num_kv_heads=num_kv_heads, dropout=dropout, max_seq_len=max_seq_len,
                rope_scaling=rope_scaling, attention_dropout=attention_dropout,
                use_sliding_window=use_sliding_window, window_size=window_size
            )
        self.attention_norm = nn.RMSNorm(d_model)
        self.feed_forward = (
            MoELayer(d_model=d_model, dim_feedforward=dim_feedforward, num_experts=num_experts, top_k=top_k) if use_moe
            else SwiGLUFFN(d_model=d_model, dim_feedforward=dim_feedforward)
        )
        self.ffn_norm = nn.RMSNorm(d_model)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False,
        past_key_values: Optional[tuple] = None
    ) -> tuple[torch.Tensor, Optional[tuple], torch.Tensor]:
        attn_out, present = self.attention(
            self.attention_norm(x), attention_mask, use_cache=use_cache, past_key_values=past_key_values
        )
        x = x + self.dropout_layer(attn_out)
        ffn_out = self.feed_forward(self.ffn_norm(x))
        if isinstance(ffn_out, tuple):
            ffn_out, aux_loss = ffn_out
            return x + ffn_out, present, aux_loss
        return x + ffn_out, present, torch.tensor(0.0, device=x.device, dtype=x.dtype)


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

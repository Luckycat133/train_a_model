"""Inkcat 0.2 decoder-only causal language model (PyTorch, lazy torch import).

Built directly from a :class:`inkcat.config.ModelSpec`: token embedding +
``num_layers`` of Pre-RMSNorm Transformer blocks (FusedGQAAttention + RoPE +
FusedSwiGLU) + final FusedRMSNorm + weight-tied LM head option.

Imports cleanly without torch; constructing/running the model requires torch.
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    _HAS_TORCH = True
except Exception:  # torch not installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    checkpoint = None  # type: ignore[assignment]
    _HAS_TORCH = False

_TORCH_MODULE = nn.Module if _HAS_TORCH else object  # type: ignore[assignment]
_NO_GRAD = torch.no_grad if _HAS_TORCH else lambda func: func  # type: ignore[assignment]

from .config import ModelSpec
from .kernels import (
    FusedGQAAttention,
    FusedRMSNorm,
    FusedSwiGLU,
    chunked_cross_entropy,
)


class InkcatBlock(_TORCH_MODULE):
    """Pre-RMSNorm Transformer block: attention + residual, MLP + residual."""

    def __init__(self, spec: ModelSpec, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = FusedRMSNorm(spec.hidden_size, eps=1e-6)
        self.self_attn = FusedGQAAttention(
            spec.hidden_size, spec.num_attention_heads, spec.num_key_value_heads
        )
        self.post_attention_layernorm = FusedRMSNorm(spec.hidden_size, eps=1e-6)
        self.mlp = FusedSwiGLU(spec.hidden_size, spec.intermediate_size)

    def forward(self, hidden_states, causal: bool = True, past_key_values=None, use_cache: bool = False):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for InkcatBlock")
        attn_out, present = self.self_attn(
            self.input_layernorm(hidden_states),
            causal=causal,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden_states = hidden_states + attn_out
        mlp_out = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = hidden_states + mlp_out
        return hidden_states, present


class InkcatForCausalLM(_TORCH_MODULE):
    """Decoder-only causal LM built from a :class:`ModelSpec`.

    Supports gradient checkpointing
    (``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``),
    KV-cached decoding, and lossless sequence-chunked cross-entropy.
    """

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.embed_tokens = nn.Embedding(spec.vocab_size, spec.hidden_size)
        self.layers = nn.ModuleList(
            InkcatBlock(spec, i) for i in range(spec.num_layers)
        )
        self.norm = FusedRMSNorm(spec.hidden_size, eps=1e-6)
        if spec.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
        self.gradient_checkpointing = False
        if _HAS_TORCH:
            self._init_weights()

    def _init_weights(self) -> None:
        """Initialize embeddings and linear projections with N(0, 0.02), zero any
        bias, and scale residual output projections down so each block's residual
        branch starts with smaller output variance (GPT-2 / GPT-NeoX style).

        Residual output projections (self-attention ``o_proj`` and SwiGLU
        ``w_down``) use ``std = 0.02 / sqrt(2 * num_layers)``.
        """
        if not _HAS_TORCH:
            return
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        std = 0.02 / math.sqrt(2 * max(self.spec.num_layers, 1))
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.w_down.weight, mean=0.0, std=std)

    @property
    def lm_head_weight(self):
        if self.lm_head is not None:
            return self.lm_head.weight
        return self.embed_tokens.weight

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids,
        labels=None,
        past_key_values=None,
        use_cache: bool = False,
        chunk_size: int = 256,
    ):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for InkcatForCausalLM")
        if labels is not None and past_key_values is not None:
            raise ValueError("labels training with a KV cache is not supported")
        hidden_states = self.embed_tokens(input_ids)
        layer_presents = []
        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training:
                _bound_layer = layer

                def _layer_forward(hidden, past=None, _layer=_bound_layer):
                    out, present = _layer(
                        hidden, causal=True, past_key_values=past, use_cache=use_cache
                    )
                    return out, present

                hidden_states, present = checkpoint(
                    _layer_forward, hidden_states, layer_past, use_reentrant=False
                )
            else:
                hidden_states, present = layer(
                    hidden_states,
                    causal=True,
                    past_key_values=layer_past,
                    use_cache=use_cache,
                )
            if use_cache:
                layer_presents.append(present)
        hidden_states = self.norm(hidden_states)
        weight = self.lm_head_weight
        if labels is not None:
            loss = chunked_cross_entropy(hidden_states, weight, labels, chunk_size=chunk_size)
            return loss, None
        logits = hidden_states @ weight.T
        return logits, tuple(layer_presents) if use_cache else None

    @_NO_GRAD
    def generate(
        self,
        input_ids,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_token_id: Optional[int] = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ):
        """KV-cached autoregressive generation."""
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for InkcatForCausalLM.generate")
        if not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p!r}")
        if float(repetition_penalty) < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {repetition_penalty!r}"
            )
        self.eval()
        input_ids = input_ids.clone()
        past_key_values = None
        finished = torch.zeros(
            input_ids.size(0), dtype=torch.bool, device=input_ids.device
        )
        def _cuda_amp_ctx(is_cuda: bool):
            if is_cuda and torch.cuda.is_available():
                return torch.amp.autocast("cuda", dtype=torch.float16)
            return contextlib.nullcontext()

        rep_penalty = float(repetition_penalty)
        top_p_val = float(top_p)
        for _ in range(int(max_new_tokens)):
            with _cuda_amp_ctx(bool(input_ids.is_cuda)):
                if past_key_values is None:
                    logits, past_key_values = self.forward(input_ids, use_cache=True)
                    next_logits = logits[:, -1, :]
                else:
                    logits, past_key_values = self.forward(
                        input_ids[:, -1:], past_key_values=past_key_values, use_cache=True
                    )
                    next_logits = logits[:, -1, :]
            next_logits = next_logits.float()
            if rep_penalty != 1.0:
                for row_idx in range(input_ids.size(0)):
                    prev_tokens = torch.unique(input_ids[row_idx])
                    prev_tokens = prev_tokens[
                        (prev_tokens >= 0) & (prev_tokens < next_logits.size(-1))
                    ]
                    if prev_tokens.numel() > 0:
                        row_logits = next_logits[row_idx, prev_tokens]
                        penalized = torch.where(
                            row_logits > 0,
                            row_logits / rep_penalty,
                            row_logits * rep_penalty,
                        )
                        next_logits[row_idx, prev_tokens] = penalized
            if temperature is not None and temperature > 0:
                next_logits = next_logits / float(temperature)
            if top_k is not None and top_k > 0:
                k = min(int(top_k), next_logits.size(-1))
                topk_vals = torch.topk(next_logits, k, dim=-1).values[..., -1:]
                next_logits = torch.where(
                    next_logits < topk_vals,
                    torch.full_like(next_logits, float("-inf")),
                    next_logits,
                )
            if top_p_val < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    next_logits, descending=True, dim=-1
                )
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_remove = cumulative_probs > top_p_val
                sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                sorted_remove[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(
                    sorted_remove, float("-inf")
                )
                next_logits = torch.full_like(next_logits, float("-inf")).scatter(
                    -1, sorted_indices, sorted_logits
                )
            if temperature is not None and temperature == 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if eos_token_id is not None:
                finished = finished | (next_token.squeeze(-1) == int(eos_token_id))
                if bool(finished.all().item()):
                    break
        return input_ids

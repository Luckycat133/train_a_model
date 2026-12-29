"""Inkcat 0.2 decoder-only causal language model (PyTorch, lazy torch import).

Built directly from a :class:`inkcat.config.ModelSpec`: token embedding +
``num_layers`` of Pre-RMSNorm Transformer blocks (FusedGQAAttention + RoPE +
FusedSwiGLU) + final FusedRMSNorm + weight-tied LM head option.

Imports cleanly without torch; constructing/running the model requires torch.
"""
from __future__ import annotations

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

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_token_id: Optional[int] = None,
    ):
        """KV-cached autoregressive generation."""
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for InkcatForCausalLM.generate")
        self.eval()
        input_ids = input_ids.clone()
        past_key_values = None
        finished = torch.zeros(
            input_ids.size(0), dtype=torch.bool, device=input_ids.device
        )
        for _ in range(int(max_new_tokens)):
            if past_key_values is None:
                logits, past_key_values = self.forward(input_ids, use_cache=True)
                next_logits = logits[:, -1, :]
            else:
                logits, past_key_values = self.forward(
                    input_ids[:, -1:], past_key_values=past_key_values, use_cache=True
                )
                next_logits = logits[:, -1, :]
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

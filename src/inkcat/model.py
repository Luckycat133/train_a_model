"""Inkcat 0.2 decoder-only causal language model (PyTorch, lazy torch import).

Built directly from a :class:`inkcat.config.ModelSpec`: token embedding +
``num_layers`` of Pre-RMSNorm Transformer blocks (FusedGQAAttention + RoPE +
FusedSwiGLU) + final FusedRMSNorm + weight-tied LM head option.

Imports cleanly without torch; constructing/running the model requires torch.
"""
from __future__ import annotations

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
from .device_runtime import autocast_context
from .evaluation import validate_generation_options
from .kernels import (
    FusedGQAAttention,
    FusedRMSNorm,
    FusedSwiGLU,
    chunked_cross_entropy,
    validate_kv_cache,
)


class InkcatBlock(_TORCH_MODULE):
    """Pre-RMSNorm Transformer block: attention + residual, MLP + residual."""

    def __init__(self, spec: ModelSpec, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = FusedRMSNorm(spec.hidden_size, eps=1e-6)
        self.self_attn = FusedGQAAttention(
            spec.hidden_size, spec.num_attention_heads, spec.num_key_value_heads,
            max_seq_len=spec.max_position_embeddings,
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
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for InkcatForCausalLM")
        super().__init__()
        for name in ("vocab_size", "hidden_size", "num_layers", "num_attention_heads", "num_key_value_heads",
                     "intermediate_size", "max_position_embeddings"):
            value = getattr(spec, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if spec.hidden_size % spec.num_attention_heads or spec.num_attention_heads % spec.num_key_value_heads:
            raise ValueError("model attention dimensions/head counts are not divisible")
        if (spec.hidden_size // spec.num_attention_heads) % 2:
            raise ValueError("model head dimension must be even for RoPE")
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

    def _validate_input_ids(self, input_ids) -> None:
        if (not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2
                or not input_ids.shape[0] or not input_ids.shape[1]):
            raise ValueError("input_ids must be a nonempty [batch, sequence] tensor")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must contain integer token IDs")

    def _past_length(self, input_ids, past_key_values) -> int:
        if past_key_values is None:
            return 0
        if not isinstance(past_key_values, (tuple, list)) or len(past_key_values) != len(self.layers):
            raise ValueError("KV cache must contain exactly the model's attention layers")
        lengths = [
            validate_kv_cache(pair, batch=input_ids.shape[0], num_kv_heads=self.spec.num_key_value_heads,
                              head_dim=self.spec.hidden_size // self.spec.num_attention_heads,
                              device=input_ids.device)
            for pair in past_key_values
        ]
        if len(set(lengths)) != 1:
            raise ValueError("KV cache sequence length must agree across all attention layers")
        return lengths[0]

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
        self._validate_input_ids(input_ids)
        if labels is not None and (past_key_values is not None or use_cache):
            raise ValueError("labels training with a KV cache is not supported")
        if labels is not None:
            if not isinstance(labels, torch.Tensor) or labels.shape != input_ids.shape:
                raise ValueError("labels shape must match input_ids")
            if labels.dtype != torch.long:
                raise ValueError("labels must have torch.long dtype")
        past_len = self._past_length(input_ids, past_key_values)
        if past_len + input_ids.shape[1] > self.spec.max_position_embeddings:
            raise ValueError(f"sequence and cache exceed model context limit {self.spec.max_position_embeddings}")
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
        use_amp: Optional[bool] = None,
        generator=None,
    ):
        """KV-cached generation; rectangular batches fill finished rows with EOS."""
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for InkcatForCausalLM.generate")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        temperature = 1.0 if temperature is None else temperature
        top_k = 0 if top_k is None else top_k
        validate_generation_options(max_new_tokens=max(1, max_new_tokens), temperature=temperature, top_k=top_k,
                                    top_p=top_p, repetition_penalty=repetition_penalty)
        temperature, top_p_val, rep_penalty = float(temperature), float(top_p), float(repetition_penalty)
        if eos_token_id is not None and (type(eos_token_id) is not int or not 0 <= eos_token_id < self.spec.vocab_size):
            raise ValueError("eos_token_id must be an integer in the model vocabulary")
        self._validate_input_ids(input_ids)
        if generator is not None and (not isinstance(generator, torch.Generator) or generator.device != input_ids.device):
            raise ValueError("sampling generator must be a torch.Generator on the input device")
        if input_ids.shape[1] + max_new_tokens > self.spec.max_position_embeddings:
            raise ValueError(f"prompt and generation budget exceed model context limit {self.spec.max_position_embeddings}")
        if use_amp is not None and type(use_amp) is not bool:
            raise ValueError("use_amp must be a bool or None")
        amp_enabled = bool(input_ids.is_cuda) if use_amp is None else use_amp
        if amp_enabled and not input_ids.is_cuda:
            raise ValueError("FP16 AMP requires CUDA")
        input_ids = input_ids.clone()
        if max_new_tokens == 0:
            return input_ids

        past_key_values = None
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)

        def _require_sampleable(logits):
            # Negative infinity can be a deliberate mask; NaN, positive
            # infinity or an entirely masked candidate row cannot be sampled.
            invalid = (torch.isnan(logits) | torch.isposinf(logits)).any() | (~torch.isfinite(logits).any(dim=-1)).any()
            if bool(invalid.item()):
                raise RuntimeError("non-finite or entirely masked generation logits")

        was_training = self.training
        self.eval()
        try:
            # Hold one AMP scope across decoding so cached weight casts are
            # not discarded and recreated for every generated token.
            with autocast_context(torch, input_ids.device, use_amp=amp_enabled):
                for _ in range(max_new_tokens):
                    if past_key_values is None:
                        logits, past_key_values = self.forward(input_ids, use_cache=True)
                    else:
                        logits, past_key_values = self.forward(
                            input_ids[:, -1:], past_key_values=past_key_values, use_cache=True
                        )
                    next_logits = logits[:, -1, :].float()

                    # Finished rows remain in the cache for a rectangular tensor,
                    # but never draw more tokens or reveal content beyond EOS.
                    active = ~finished if eos_token_id is not None else None
                    active_logits = next_logits if active is None else next_logits[active]
                    active_ids = input_ids if active is None else input_ids[active]
                    if rep_penalty != 1.0:
                        for row_idx in range(active_ids.size(0)):
                            prev_tokens = torch.unique(active_ids[row_idx])
                            prev_tokens = prev_tokens[
                                (prev_tokens >= 0) & (prev_tokens < active_logits.size(-1))
                            ]
                            if prev_tokens.numel() > 0:
                                row_logits = active_logits[row_idx, prev_tokens]
                                penalized = torch.where(row_logits > 0, row_logits / rep_penalty, row_logits * rep_penalty)
                                active_logits[row_idx, prev_tokens] = penalized
                    if temperature > 0:
                        active_logits = active_logits / temperature
                    _require_sampleable(active_logits)

                    if top_k > 0:
                        k = min(top_k, active_logits.size(-1))
                        topk_vals = torch.topk(active_logits, k, dim=-1).values[..., -1:]
                        active_logits = torch.where(
                            active_logits < topk_vals, torch.full_like(active_logits, float("-inf")), active_logits
                        )
                    if top_p_val < 1.0:
                        sorted_logits, sorted_indices = torch.sort(active_logits, descending=True, dim=-1)
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                        sorted_remove = cumulative_probs > top_p_val
                        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                        sorted_remove[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
                        active_logits = torch.full_like(active_logits, float("-inf")).scatter(
                            -1, sorted_indices, sorted_logits
                        )

                    if temperature == 0:
                        selected = torch.argmax(active_logits, dim=-1, keepdim=True)
                    else:
                        selected = torch.multinomial(F.softmax(active_logits, dim=-1), num_samples=1, generator=generator)
                    if active is None:
                        next_token = selected
                    else:
                        next_token = torch.full((input_ids.size(0), 1), eos_token_id,
                                                dtype=selected.dtype, device=input_ids.device)
                        next_token[active] = selected
                    input_ids = torch.cat([input_ids, next_token], dim=1)
                    if eos_token_id is not None:
                        finished = finished | (next_token.squeeze(-1) == eos_token_id)
                        if bool(finished.all().item()):
                            break
            return input_ids
        finally:
            self.train(was_training)

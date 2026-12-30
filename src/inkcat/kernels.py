"""Targeted Tesla T4 (sm_75) PyTorch operator kernels with lazy torch imports.

The module imports cleanly with **zero** third-party dependencies: torch is
imported lazily behind a feature flag, so the pure-stdlib ``inkcat`` CLI and
test suite keep running on Python 3.9-3.12 without torch installed.
"""
from __future__ import annotations

from typing import Optional

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # torch not installed (CPU-only / stdlib environments)
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

_TORCH_MODULE = nn.Module if _HAS_TORCH else object  # type: ignore[assignment]
_OPTIMIZER_BASE = torch.optim.Optimizer if _HAS_TORCH else object  # type: ignore[assignment]
_NO_GRAD = torch.no_grad if _HAS_TORCH else lambda func: func  # type: ignore[assignment]


def _parse_compute_capability(value) -> Optional[tuple[int, int]]:
    """Parse a compute capability like ``"7.5"``, ``(7, 5)`` or ``7.5``."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return (int(value[0]), int(value[1]))
    if isinstance(value, str):
        parts = value.split(".")
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return (major, minor)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        major = int(value)
        minor = int(round((float(value) - major) * 10))
        return (major, minor)
    return None


def detect_t4_kernel_policy(device_name: str, compute_capability=None) -> dict:
    """Pure-Python kernel policy detection for Tesla T4 / Turing ``sm_75``.

    Returns a policy dict describing the device class, whether FP16 Tensor
    Core kernels are recommended, the preferred SDPA backend, and the
    cross-entropy chunk size to use.
    """
    name = str(device_name or "").lower()
    is_t4 = "t4" in name
    sm = _parse_compute_capability(compute_capability)
    sm_75 = sm == (7, 5)
    turing_plus = sm is not None and sm >= (7, 0)
    is_cuda_t4 = is_t4 and sm_75
    return {
        "device_name": device_name,
        "compute_capability": sm,
        "is_t4": is_t4,
        "is_sm_75": sm_75,
        "is_turing_or_later": turing_plus,
        "supports_fp16": turing_plus,
        "supports_bf16": sm is not None and sm >= (8, 0),
        "recommended_precision": "fp16" if turing_plus else "fp32",
        "preferred_sdpa_backend": "efficient_attention" if is_cuda_t4 else None,
        "recommended_chunk_size": 256,
        "kv_cache_recommended": True,
    }


class FusedRMSNorm(_TORCH_MODULE):
    """RMSNorm using ``torch.nn.functional.rms_norm`` (PyTorch >= 2.4) with an
    FP32-upcast fast path on older releases."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedRMSNorm")
        if hasattr(F, "rms_norm"):
            return F.rms_norm(hidden_states, self.weight.shape, self.weight, self.eps)
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return (self.weight * hidden_states).to(input_dtype)


class RotaryEmbedding:
    """Pre-computed contiguous cos/sin RoPE buffers.

    Buffers are auto-extended only when ``seq_len`` exceeds the cache, so
    there is zero per-step trig recomputation during generation.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.base = float(base)
        self.cos = None
        self.sin = None
        self._cached_len = 0
        if _HAS_TORCH:
            self._build_cached(self.max_seq_len)

    def _build_cached(self, seq_len: int) -> None:
        inv_freq = 1.0 / (
            self.base
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos = emb.cos().contiguous()
        self.sin = emb.sin().contiguous()
        self._cached_len = seq_len

    def get_cos_sin(self, seq_len: int, device=None, dtype=None) -> tuple:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for RotaryEmbedding")
        if dtype is None:
            dtype = torch.float32
        target = max(int(seq_len), self._cached_len or self.max_seq_len)
        if self.cos is None or target > self._cached_len:
            self._build_cached(target)
        cos = self.cos[: int(seq_len)]
        sin = self.sin[: int(seq_len)]
        if device is not None:
            cos = cos.to(device=device)
            sin = sin.to(device=device)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


def apply_rotary_emb(q, k, cos, sin):
    """Apply RoPE to queries/keys.

    ``q``/``k``: ``[B, H, T, D]``; ``cos``/``sin``: ``[T, D]`` full-dim
    interleaved (matches :class:`RotaryEmbedding` buffers).
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for apply_rotary_emb")
    cos = cos.view(1, 1, cos.shape[0], cos.shape[1]).to(device=q.device, dtype=q.dtype)
    sin = sin.view(1, 1, sin.shape[0], sin.shape[1]).to(device=q.device, dtype=q.dtype)

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


class FusedSwiGLU(_TORCH_MODULE):
    """Fused SwiGLU MLP: single gated GEMM + silu(gate) * up + down GEMM.

    Higher Tensor Core occupancy on Turing ``sm_75`` vs three separate GEMMs.
    """

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedSwiGLU")
        gate_up = self.w_gate_up(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class FusedGQAAttention(_TORCH_MODULE):
    """Fused GQA attention: single QKV GEMM + RoPE + GQA KV expansion +
    ``F.scaled_dot_product_attention`` with ``SDPBackend.EFFICIENT_ATTENTION``
    preference on CUDA ``sm_75`` (clean fallback on CPU/other backends).

    Optional KV cache for fast chat generation.
    """

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.dropout = float(dropout)
        self.w_qkv = nn.Linear(
            hidden_size, (num_heads + 2 * num_kv_heads) * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rotary = RotaryEmbedding(self.head_dim)
        self._sdpa_backend = None
        self._sdpa_kernel_fn = None
        if _HAS_TORCH:
            try:
                # PyTorch >= 2.14 moved ``sdpa_kernel``/``SDPBackend`` out of
                # ``torch.backends.cuda`` into ``torch.nn.attention``.
                from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: WPS440
            except Exception:
                try:
                    from torch.backends.cuda import SDPBackend, sdpa_kernel  # noqa: WPS440
                except Exception:
                    SDPBackend = None  # type: ignore[assignment]
                    sdpa_kernel = None  # type: ignore[assignment]
            if SDPBackend is not None and sdpa_kernel is not None:
                self._sdpa_backend = SDPBackend.EFFICIENT_ATTENTION
                self._sdpa_kernel_fn = sdpa_kernel

    def forward(self, hidden_states, causal: bool = True, past_key_values=None, use_cache: bool = False):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedGQAAttention")
        bsz, tgt_len, _ = hidden_states.shape
        qkv = self.w_qkv(hidden_states)
        q_len = self.num_heads * self.head_dim
        kv_len = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_len, kv_len, kv_len], dim=-1)
        q = q.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        past_len = past_key_values[0].shape[2] if past_key_values is not None else 0
        total_len = past_len + tgt_len
        cos, sin = self.rotary.get_cos_sin(total_len, device=q.device, dtype=torch.float32)
        pos_cos = cos[past_len:total_len]
        pos_sin = sin[past_len:total_len]
        q, k = apply_rotary_emb(q, k, pos_cos, pos_sin)

        if past_key_values is not None:
            k = torch.cat([past_key_values[0], k], dim=2)
            v = torch.cat([past_key_values[1], v], dim=2)
        present_key_values = (k, v)

        if self.num_kv_heads != self.num_heads:
            expand = self.num_heads // self.num_kv_heads
            k = torch.repeat_interleave(k, expand, dim=1)
            v = torch.repeat_interleave(v, expand, dim=1)

        dropout_p = self.dropout if self.training else 0.0
        if past_len == 0:
            attn_mask = None
            use_is_causal = bool(causal)
        elif tgt_len == 1 or not causal:
            # A single new token attends to every cached key (past_len + 1).
            attn_mask = None
            use_is_causal = False
        else:
            # Causal mask over the full (past + new) KV sequence: the query at
            # absolute position ``past_len + i`` may attend only to keys
            # ``0 .. past_len + i``.  Allow exactly those keys (SDPA treats a
            # BoolTensor ``True`` entry as "allowed to attend").
            query_pos = torch.arange(tgt_len, device=q.device)
            key_pos = torch.arange(total_len, device=q.device)
            attn_mask = key_pos[None, :] <= past_len + query_pos[:, None]
            use_is_causal = False

        if (
            q.is_cuda
            and self._sdpa_backend is not None
            and self._sdpa_kernel_fn is not None
        ):
            with self._sdpa_kernel_fn(self._sdpa_backend):
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=use_is_causal,
                )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=use_is_causal,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, tgt_len, self.hidden_size)
        attn_out = self.o_proj(attn_out)
        return attn_out, present_key_values


def chunked_cross_entropy(hidden_states, lm_head_weight, labels, *, chunk_size: int = 256, ignore_index: int = -100):
    """Lossless sequence-chunked LM-head cross-entropy.

    Aligns ``hidden_states[:, :-1]`` with ``labels[:, 1:]`` and returns the
    mean loss over valid (non-ignored) tokens.  Matches
    ``F.cross_entropy(lm_head(hidden_states[:, :-1]), labels[:, 1:])`` to
    well under 1e-5 in both value and gradients while never materializing the
    full ``[B, L, V]`` logits buffer (only ``[B, chunk_size, V]`` at a time).

    An all-ignored batch returns a ``0.0`` tensor attached to the graph
    (finite, no ``NaN``).
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for chunked_cross_entropy")
    shifted_hidden = hidden_states[:, :-1, :].contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    _batch_size, seq_len, _dim = shifted_hidden.shape
    chunk_size = max(1, int(chunk_size))
    total_sum = None
    total_valid = 0
    for start in range(0, seq_len, chunk_size):
        h_chunk = shifted_hidden[:, start:start + chunk_size, :]
        l_chunk = shifted_labels[:, start:start + chunk_size].reshape(-1)
        logits = h_chunk @ lm_head_weight.T
        chunk_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            l_chunk,
            reduction="none",
            ignore_index=ignore_index,
        )
        valid = int((l_chunk != ignore_index).sum().item())
        total_valid += valid
        chunk_sum = chunk_loss.sum()
        total_sum = chunk_sum if total_sum is None else total_sum + chunk_sum
    if total_valid == 0:
        return shifted_hidden.sum() * 0.0
    return total_sum / total_valid


class MemoryEfficientAdafactor(_OPTIMIZER_BASE):
    """Lightweight Adafactor with ~1 byte/param optimizer state.

    Factored second moment (row/col vectors) for 2D weight matrices, standard
    EMA second moment for 1D biases/norms.  No ``bitsandbytes`` dependency.
    """

    def __init__(self, params, lr=3e-4, beta2_decay=-0.8, eps=1e-30, weight_decay=0.01) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for MemoryEfficientAdafactor")
        defaults = dict(lr=lr, beta2_decay=beta2_decay, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @_NO_GRAD
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            eps = group["eps"]
            beta2_decay = group["beta2_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MemoryEfficientAdafactor does not support sparse gradients")
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    if p.dim() == 2:
                        state["row"] = torch.zeros(p.shape[0], dtype=torch.float32, device=p.device)
                        state["col"] = torch.zeros(p.shape[1], dtype=torch.float32, device=p.device)
                    else:
                        state["exp_avg_sq"] = torch.zeros(
                            p.shape, dtype=torch.float32, device=p.device
                        )
                state["step"] += 1
                step = state["step"]
                beta2 = 1.0 - step ** beta2_decay
                beta2 = min(max(beta2, 0.0), 1.0)
                g = grad.to(torch.float32)
                g2 = g * g
                if p.dim() == 2:
                    row_mean = g2.mean(dim=1)
                    col_mean = g2.mean(dim=0)
                    state["row"].lerp_(row_mean, weight=1.0 - beta2)
                    state["col"].lerp_(col_mean, weight=1.0 - beta2)
                    row_mean_val = state["row"].mean().clamp_min(eps)
                    r_row = (state["row"] / row_mean_val).clamp_min(eps).rsqrt()
                    r_col = state["col"].clamp_min(eps).rsqrt()
                    update = g * r_row[:, None] * r_col[None, :]
                else:
                    state["exp_avg_sq"].lerp_(g2, weight=1.0 - beta2)
                    update = g / (state["exp_avg_sq"].sqrt() + eps)
                if wd:
                    update = update + wd * p.to(torch.float32)
                p.add_(update, alpha=-lr)
        return loss


def build_t4_optimizer(
    model,
    *,
    optimizer_name: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    is_cuda: bool = False,
):
    """Build a T4-appropriate optimizer with decay/no-decay separation.

    No weight decay on 1D norms/biases.  ``fused=True`` for CUDA AdamW when
    supported.  ``adafactor`` is the bitsandbytes-free path; ``adamw8bit``
    uses bitsandbytes when available and falls back to ``MemoryEfficientAdafactor``.
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for build_t4_optimizer")
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.dim() == 1
            or name.endswith((".bias", ".norm"))
            or "rms_norm" in name
            or "layernorm" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if g["params"]]

    if optimizer_name == "adafactor":
        return MemoryEfficientAdafactor(param_groups, lr=lr, weight_decay=weight_decay)
    if optimizer_name == "adamw8bit":
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.AdamW8bit(param_groups, lr=lr, weight_decay=weight_decay)
        except Exception:
            # bitsandbytes not available: fall back to the dependency-free
            # factored second-moment optimizer.
            return MemoryEfficientAdafactor(param_groups, lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, weight_decay=weight_decay)
    # adamw: fused=True on CUDA when supported.
    fused = bool(is_cuda)
    try:
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=fused)
    except (TypeError, ValueError):
        if fused:
            return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=False)
        raise

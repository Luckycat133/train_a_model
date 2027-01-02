"""Targeted Tesla T4 (sm_75) PyTorch operator kernels with lazy torch imports.

The module imports cleanly with **zero** third-party dependencies: torch is
imported lazily behind a feature flag, so the pure-stdlib ``inkcat`` CLI and
test suite keep running on Python 3.9-3.12 without torch installed.
"""
from __future__ import annotations

import contextlib
import math
import re
import struct
import threading
import warnings
from typing import Optional

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    _HAS_TORCH = True
except Exception:  # torch not installed (CPU-only / stdlib environments)
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    checkpoint = None  # type: ignore[assignment]
    _HAS_TORCH = False

_TORCH_MODULE = nn.Module if _HAS_TORCH else object  # type: ignore[assignment]
_OPTIMIZER_BASE = torch.optim.Optimizer if _HAS_TORCH else object  # type: ignore[assignment]
_NO_GRAD = torch.no_grad if _HAS_TORCH else lambda func: func  # type: ignore[assignment]

from .optimizer_state import (live_parameter_layout, step_number, validate_adafactor_group,
                              validate_optimizer_snapshot)
from .config import SUPPORTED_OPTIMIZERS


def _parse_compute_capability(value) -> Optional[tuple[int, int]]:
    """Accept only a nonnegative major and single decimal minor, without rounding."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) == 2 and all(type(part) is int for part in value):
            major, minor = value
            if major > 0 and 0 <= minor <= 9:
                return (major, minor)
    elif type(value) in (str, int, float):
        match = re.fullmatch(r"([0-9]+)(?:\.([0-9]))?", str(value))
        if match and int(match.group(1)) > 0:
            return (int(match.group(1)), int(match.group(2) or 0))
    raise ValueError(f"invalid compute capability: {value!r}")


def detect_t4_kernel_policy(device_name: str, compute_capability=None) -> dict:
    """Pure-Python kernel policy detection for Tesla T4 / Turing ``sm_75``.

    Returns a policy dict describing the device class, whether FP16 Tensor
    Core kernels are recommended, the preferred SDPA backend, and the
    cross-entropy chunk size to use.
    """
    name = str(device_name or "").lower()
    is_t4 = re.search(r"(?<![a-z0-9])t4(?![a-z0-9])", name) is not None
    sm = _parse_compute_capability(compute_capability)
    sm_75 = sm == (7, 5)
    tensor_core_class = sm is not None and sm >= (7, 0)
    turing_plus = sm is not None and sm >= (7, 5)
    is_cuda_t4 = is_t4 and sm_75
    return {
        "device_name": device_name,
        "compute_capability": sm,
        "is_t4": is_t4,
        "is_sm_75": sm_75,
        "is_turing_or_later": turing_plus,
        "supports_fp16": tensor_core_class,
        "supports_bf16": sm is not None and sm >= (8, 0),
        "recommended_precision": "fp16" if tensor_core_class else "fp32",
        "preferred_sdpa_backend": "efficient_attention" if is_cuda_t4 else None,
        "recommended_chunk_size": 256,
        "kv_cache_recommended": True,
    }


class FusedRMSNorm(_TORCH_MODULE):
    """RMSNorm using ``torch.nn.functional.rms_norm`` (PyTorch >= 2.4) with an
    FP32-upcast fast path on older releases."""

    def __init__(self, dim: int, eps: float = 1e-6, *, device=None, dtype=None) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedRMSNorm")
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, hidden_states):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedRMSNorm")
        if hasattr(F, "rms_norm"):
            return F.rms_norm(hidden_states, self.weight.shape, self.weight, self.eps)
        input_dtype = hidden_states.dtype
        # Preserve double precision on legacy Torch; half/bfloat inputs use
        # FP32 accumulation and return the input dtype, like the native path.
        accumulation_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
        values = hidden_states.to(accumulation_dtype)
        variance = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.eps)
        return (self.weight * normalized).to(input_dtype)


class RotaryEmbedding(_TORCH_MODULE):
    """Immutable FP32 CPU angles and one lazy, nonpersistent typed cache.

    A native decoder shares one provider across layers with the same RoPE
    configuration. Standalone attention modules own their own provider.
    Returned slices remain usable when a later request rebuilds the cache.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        if type(head_dim) is not int or head_dim <= 0 or head_dim % 2:
            raise ValueError("RoPE head_dim must be a positive even integer")
        if type(max_seq_len) is not int or max_seq_len <= 0:
            raise ValueError("RoPE max_seq_len must be a positive integer")
        try:
            base = float(base)
            base32 = struct.unpack("f", struct.pack("f", base))[0]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("RoPE base must be finite, positive and representable in FP32") from exc
        if not math.isfinite(base32) or base32 <= 0:
            raise ValueError("RoPE base must be finite, positive and representable in FP32")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.cos = None
        self.sin = None
        self._cached_len = 0
        self._active_key = None
        self._cache_lock = threading.RLock()
        if _HAS_TORCH:
            # The CPU FP32 master stays outside Module._apply. The typed
            # buffers are disposable derived values, never serialized.
            self.register_buffer("_active_cos", None, persistent=False)
            self.register_buffer("_active_sin", None, persistent=False)
            self._build_cached(self.max_seq_len)

    def __getstate__(self):
        # Module deepcopy/pickle must not attempt to copy a thread lock.
        with self._cache_lock:
            state = super().__getstate__()
            state.pop("_cache_lock", None)
            return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._cache_lock = threading.RLock()

    def _invalidate_typed(self) -> None:
        self._active_cos = self._active_sin = None
        self._active_key = None

    def _apply(self, fn, recurse=True):
        # Letting .half().double() transform a double cache in place can
        # resurrect its old key even though its values were rounded through
        # half precision. Discard before any device/dtype remap instead.
        with self._cache_lock:
            self._invalidate_typed()
            return super()._apply(fn, recurse=recurse)

    def _build_cached(self, seq_len: int) -> None:
        # Inference-mode tensors cannot subsequently be saved by autograd.
        # Build both values locally before publishing the new pair/length.
        with self._cache_lock, torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            inv_freq = 1.0 / (
                self.base
                ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device="cpu") / self.head_dim)
            )
            t = torch.arange(seq_len, dtype=torch.float32, device="cpu")
            freqs = torch.outer(t, inv_freq)
            if not bool(torch.isfinite(freqs).all()):
                raise ValueError("RoPE FP32 frequencies must be finite")
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos().contiguous(), emb.sin().contiguous()
            self.cos, self.sin = cos, sin
            self._cached_len = seq_len
            self._invalidate_typed()

    def get_cos_sin(self, seq_len: int, device=None, dtype=None) -> tuple:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for RotaryEmbedding")
        if type(seq_len) is not int or seq_len < 0:
            raise ValueError("RoPE sequence length must be a non-negative integer")
        if dtype is None:
            dtype = torch.float32
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("RoPE dtype must be floating point")
        device = torch.device("cpu" if device is None else device)
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with self._cache_lock:
            target = max(seq_len, self._cached_len or self.max_seq_len)
            if self.cos is None or target > self._cached_len:
                self._build_cached(target)
            if device.type == "cpu" and dtype == torch.float32:
                self._invalidate_typed()
                return self.cos[:seq_len], self.sin[:seq_len]
            key = (device, dtype, self._cached_len)
            if self._active_key != key or any(
                value is None or value.device != device or value.dtype != dtype or value.is_inference()
                for value in (self._active_cos, self._active_sin)
            ):
                with torch.inference_mode(False), torch.no_grad():
                    cos = self.cos.to(device=device, dtype=dtype)
                    sin = self.sin.to(device=device, dtype=dtype)
                self._active_cos, self._active_sin = cos, sin
                self._active_key = key
            return self._active_cos[:seq_len], self._active_sin[:seq_len]


def apply_rotary_emb(q, k, cos, sin):
    """Apply RoPE to queries/keys.

    ``q``/``k``: ``[B, H, T, D]``; ``cos``/``sin``: ``[T, D]`` full-dim
    duplicated half frequencies (matches :class:`RotaryEmbedding` buffers).
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for apply_rotary_emb")
    if (q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]
            or q.shape[-1] % 2 or cos.shape != q.shape[2:] or sin.shape != cos.shape):
        raise ValueError("RoPE query/key/frequency shapes must agree with an even head dimension")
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

    def __init__(self, hidden_size: int, intermediate_size: int, *, device=None, dtype=None) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedSwiGLU")
        super().__init__()
        self.w_gate_up = nn.Linear(hidden_size, 2 * intermediate_size, bias=False, device=device, dtype=dtype)
        self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, hidden_states):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedSwiGLU")
        gate_up = self.w_gate_up(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def validate_kv_cache(past_key_values, *, batch: int, num_kv_heads: int, head_dim: int,
                      device=None, dtype=None) -> int:
    """Validate a compressed per-layer KV cache before using its positions."""
    if past_key_values is None:
        return 0
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for KV cache validation")
    if not isinstance(past_key_values, (tuple, list)) or len(past_key_values) != 2:
        raise ValueError("KV cache must contain exactly one key and one value tensor")
    key, value = past_key_values
    if (not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor)
            or key.ndim != 4 or key.shape != value.shape or key.shape[0] != batch
            or key.shape[1] != num_kv_heads or key.shape[-1] != head_dim):
        raise ValueError("KV cache shape must be [batch, num_kv_heads, sequence, head_dim] for matching keys/values")
    if (key.layout != torch.strided or value.layout != torch.strided or key.is_meta or value.is_meta
            or not key.is_floating_point() or not value.is_floating_point()):
        raise ValueError("KV cache must contain dense real floating-point tensors")
    if key.device != value.device or (device is not None and key.device != device):
        raise ValueError("KV cache device differs from its key/value or input device")
    if key.dtype != value.dtype or (dtype is not None and key.dtype != dtype):
        raise ValueError("KV cache dtype differs from its key/value or current projection dtype")
    return key.shape[2]


_UNSPECIFIED_PREFIX = object()


def _same_cache_view(left, right) -> bool:
    """Identity and layout, not an O(history) comparison of tensor values."""
    return (isinstance(left, torch.Tensor) and left.shape == right.shape
            and left.dtype == right.dtype and left.device == right.device
            and left.layout == right.layout and not left.is_meta
            and left.storage_offset() == right.storage_offset()
            and left.stride() == right.stride()
            and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr())


class _GenerationKVBuffer:
    """Request-local compressed KV storage with bounded amortized growth.

    Native forwards bind each supplied prefix to its owning buffer; external
    public caches remain ordinary K/V tuples. Only no-grad generation uses
    this private mutable path. No content hash or arbitrary external mutation
    isolation is implied by its storage/view checks.
    """
    def __init__(self, limit: int, reserve: int) -> None:
        if type(limit) is not int or limit <= 0 or type(reserve) is not int or reserve < 0:
            raise ValueError("generation KV cache limit/reserve must be valid integer capacities")
        self.limit = limit
        self.reserve = min(limit, reserve)
        self.length = 0
        self.key = self.value = None

    def validate_prefix(self, past_key_values, past_len: int, incoming_len: int) -> None:
        """Check private position, capacity and supplied-prefix ownership."""
        if type(past_len) is not int or self.length != past_len:
            raise ValueError("generation KV cache position differs from the forward prefix")
        if type(incoming_len) is not int or incoming_len <= 0 or past_len + incoming_len > self.limit:
            raise ValueError("generation KV cache exceeds its request capacity or has no new positions")
        if (self.key is None) != (self.value is None) or (past_len and self.key is None):
            raise ValueError("generation KV cache backing storage is missing")
        if self.key is not None:
            if (not isinstance(self.key, torch.Tensor) or self.key.ndim != 4
                    or not past_len <= self.key.shape[2] <= self.limit):
                raise ValueError("generation KV cache backing storage shape differs")
            validate_kv_cache((self.key, self.value), batch=self.key.shape[0],
                              num_kv_heads=self.key.shape[1], head_dim=self.key.shape[3])
        if past_len and past_key_values is not _UNSPECIFIED_PREFIX:
            expected = (self.key[:, :, :past_len], self.value[:, :, :past_len])
            if (not isinstance(past_key_values, (tuple, list)) or len(past_key_values) != 2
                    or not all(_same_cache_view(given, own) for given, own in zip(past_key_values, expected))):
                raise ValueError("generation KV cache prefix is not owned by this buffer")

    def append(self, key, value, past_len: int, *, past_key_values=_UNSPECIFIED_PREFIX):
        if not isinstance(key, torch.Tensor) or key.ndim != 4:
            raise ValueError("generation KV cache input shape must be [batch, heads, sequence, head_dim]")
        validate_kv_cache((key, value), batch=key.shape[0], num_kv_heads=key.shape[1], head_dim=key.shape[3])
        self.validate_prefix(past_key_values, past_len, key.shape[2])
        new_length = past_len + key.shape[2]
        capacity = self.key.shape[2] if self.key is not None else 0
        if self.key is not None:
            if (self.key.shape[:2] != key.shape[:2] or self.key.shape[-1] != key.shape[-1]
                    or self.key.dtype != key.dtype or self.key.device != key.device):
                raise ValueError("generation KV cache input shape/dtype/device differs from stored prefix")
        if new_length > capacity:
            new_capacity = min(self.limit, max(new_length, self.reserve, 2 * capacity))
            shape = (key.shape[0], key.shape[1], new_capacity, key.shape[3])
            next_key, next_value = key.new_empty(shape), value.new_empty(shape)
            if past_len:
                next_key[:, :, :past_len].copy_(self.key[:, :, :past_len])
                next_value[:, :, :past_len].copy_(self.value[:, :, :past_len])
            # Publish new backing only once both previous and new K/V copies
            # succeed. With no growth, writes affect only the uncommitted tail.
            next_key[:, :, past_len:new_length].copy_(key)
            next_value[:, :, past_len:new_length].copy_(value)
            self.key, self.value = next_key, next_value
        else:
            self.key[:, :, past_len:new_length].copy_(key)
            self.value[:, :, past_len:new_length].copy_(value)
        self.length = new_length
        return self.key[:, :, :new_length], self.value[:, :, :new_length]


class FusedGQAAttention(_TORCH_MODULE):
    """Fused GQA attention: single QKV GEMM + RoPE + grouped SDPA +
    ``F.scaled_dot_product_attention`` with ``SDPBackend.EFFICIENT_ATTENTION``
    preference on CUDA ``sm_75`` (clean fallback on CPU/other backends).

    Optional KV cache for fast chat generation.
    """

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0,
                 *, max_seq_len: int = 4096, _rotary=None, device=None, dtype=None) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedGQAAttention")
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (hidden_size, num_heads, num_kv_heads)):
            raise ValueError("attention dimensions/head counts must be positive integers")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        if self.head_dim % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if not math.isfinite(dropout) or not 0 <= dropout <= 1:
            raise ValueError("attention dropout must be finite and in [0, 1]")
        self.dropout = float(dropout)
        self.w_qkv = nn.Linear(
            hidden_size, (num_heads + 2 * num_kv_heads) * self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        if _rotary is not None and (
            not isinstance(_rotary, RotaryEmbedding) or _rotary.head_dim != self.head_dim
            or _rotary.max_seq_len != max_seq_len
        ):
            raise ValueError("shared RoPE provider differs from attention dimensions")
        self.rotary = (_rotary if _rotary is not None
                       else RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len))
        self._sdpa_backends = None
        self._sdpa_kernel_fn = None
        self._legacy_sdpa_kernel = None
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            # PyTorch 2.1 exposed the older plural-flag context manager.
            self._legacy_sdpa_kernel = getattr(torch.backends.cuda, "sdp_kernel", None)
        else:
            self._sdpa_backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            self._sdpa_kernel_fn = sdpa_kernel

    def _attention_context(self, query):
        if not query.is_cuda or torch.cuda.get_device_capability(query.device) != (7, 5):
            return contextlib.nullcontext()
        if self._sdpa_kernel_fn is not None:
            return self._sdpa_kernel_fn(self._sdpa_backends)
        if self._legacy_sdpa_kernel is not None:
            return self._legacy_sdpa_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=True)
        return contextlib.nullcontext()

    def forward(self, hidden_states, causal: bool = True, past_key_values=None, use_cache: bool = False,
                *, _generation_cache=None):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for FusedGQAAttention")
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("attention hidden states must have shape [batch, sequence, hidden_size]")
        bsz, tgt_len, _ = hidden_states.shape
        past_len = validate_kv_cache(past_key_values, batch=bsz, num_kv_heads=self.num_kv_heads,
                                     head_dim=self.head_dim, device=hidden_states.device)
        if _generation_cache is not None:
            if (not isinstance(_generation_cache, _GenerationKVBuffer) or not use_cache
                    or torch.is_grad_enabled() or self.training):
                raise ValueError("mutable generation KV cache is for no-grad evaluation only")
            _generation_cache.validate_prefix(past_key_values, past_len, tgt_len)
        qkv = self.w_qkv(hidden_states)
        q_len = self.num_heads * self.head_dim
        kv_len = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_len, kv_len, kv_len], dim=-1)
        q = q.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if past_key_values is not None and past_key_values[0].dtype != k.dtype:
            raise ValueError("KV cache dtype differs from current projection dtype")
        total_len = past_len + tgt_len
        cos, sin = self.rotary.get_cos_sin(total_len, device=q.device, dtype=q.dtype)
        pos_cos = cos[past_len:total_len]
        pos_sin = sin[past_len:total_len]
        q, k = apply_rotary_emb(q, k, pos_cos, pos_sin)

        if _generation_cache is not None:
            k, v = _generation_cache.append(k, v, past_len, past_key_values=past_key_values)
        elif past_key_values is not None:
            k = torch.cat([past_key_values[0], k], dim=2)
            v = torch.cat([past_key_values[1], v], dim=2)
        elif use_cache:
            # The initial V is a split view of the fused QKV allocation. A
            # contiguous-looking 1-token view can still retain that allocation;
            # clone explicitly so a public cache owns only compressed KV bytes.
            v = v.clone(memory_format=torch.contiguous_format)
        present_key_values = (k, v) if use_cache else None

        dropout_p = self.dropout if self.training else 0.0
        group = self.num_heads // self.num_kv_heads
        folded = group > 1 and tgt_len == 1 and dropout_p == 0.0
        if folded:
            # All query heads at this one absolute position attend the same
            # compressed KV history. SDPA treats its query rows independently;
            # fold the heads within each KV group into those rows instead of
            # materializing G copies of every historical key and value.
            # No GQA-specific backend support or handwritten softmax needed.
            q = q.reshape(bsz, self.num_kv_heads, group, self.head_dim)
        elif group > 1:
            # Preserve the existing multi-token causal and stochastic-dropout
            # routes, including the T4 efficient/math fallback policy.
            k = torch.repeat_interleave(k, group, dim=1)
            v = torch.repeat_interleave(v, group, dim=1)

        if folded:
            # Folded query rows are heads at the SAME position, not successive
            # time steps; all see the whole available prefix, even at position 0.
            attn_mask = None
            use_is_causal = False
        elif past_len == 0:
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

        with self._attention_context(q):
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=use_is_causal,
            )
        if folded:
            attn_out = attn_out.reshape(bsz, 1, self.hidden_size)
        else:
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, tgt_len, self.hidden_size)
        attn_out = self.o_proj(attn_out)
        return attn_out, present_key_values


def _projected_ce_sum(hidden, weight, targets, ignore_index: int, indices=None, normalizer=None):
    if indices is not None:
        # Gather only supervised source positions. Reshaping a strided
        # [B, chunk, H] view could first copy *all* ignored hidden rows.
        length = hidden.shape[1]
        hidden = hidden[indices // length, indices % length]
    if normalizer is not None:
        hidden = normalizer(hidden)
    logits = hidden @ weight.T
    # Autocast already promotes CE to FP32; explicit half/BF16 models need
    # the same safe accumulation even outside an autocast context.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets,
                           reduction="sum", ignore_index=ignore_index)


def chunked_cross_entropy(hidden_states, lm_head_weight, labels, *, chunk_size: int = 256,
                          ignore_index: int = -100, _normalizer=None):
    """Lossless, target-aware rematerialized sequence-chunked LM-head CE.

    Align hidden_states[:, :-1] with labels[:, 1:] and normalize by
    the global count of non-ignored targets. Entire masked chunks need no
    vocabulary projection; partial chunks gather only the supervised rows
    before optional per-token final normalization and projection. Dense
    chunks retain the original sequence-chunked matmul path.

    Projection+CE (and the native model's final RMSNorm) is rematerialized
    during backward, so vocabulary activations are never kept across chunks.
    Low-precision logits have an FP32 CE/sum, including explicit half models.
    All-ignored input returns a graph-connected exact zero without projecting
    or reading any ignored hidden value.
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for chunked_cross_entropy")
    if (not isinstance(hidden_states, torch.Tensor) or not isinstance(lm_head_weight, torch.Tensor)
            or hidden_states.ndim != 3 or lm_head_weight.ndim != 2
            or hidden_states.shape[-1] != lm_head_weight.shape[-1]
            or not hidden_states.is_floating_point() or not lm_head_weight.is_floating_point()):
        raise ValueError("cross-entropy hidden states and LM-head weight shapes/dtypes are incompatible")
    if not isinstance(labels, torch.Tensor) or labels.ndim != 2 or labels.shape != hidden_states.shape[:2]:
        raise ValueError("cross-entropy labels shape must match hidden batch/sequence dimensions")
    if labels.dtype != torch.long:
        raise ValueError("cross-entropy labels must have torch.long dtype")
    if labels.device != hidden_states.device or lm_head_weight.device != hidden_states.device:
        raise ValueError("cross-entropy labels, hidden states and LM-head weight must share a device")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if type(ignore_index) is not int:
        raise ValueError("ignore_index must be an integer")
    # Do not create an entire second shifted hidden buffer. The batch/sequence
    # slices remain views; any compact selection happens inside rematerialized
    # chunks, not as new retained full-sequence activations.
    shifted_hidden = hidden_states[:, :-1, :]
    shifted_labels = labels[:, 1:]
    batch_size, seq_len, _dim = shifted_hidden.shape
    valid = shifted_labels != ignore_index
    total_valid = int(valid.sum().item())
    if total_valid == 0:
        empty_hidden = shifted_hidden[:, :0, :]
        if _normalizer is not None:
            empty_hidden = _normalizer(empty_hidden)
        zero = empty_hidden.sum() + lm_head_weight[:0, :].sum()
        return zero.float() if zero.dtype in (torch.float16, torch.bfloat16) else zero

    starts = range(0, seq_len, chunk_size)
    # Packed pretraining normally supervises every shifted position. Preserve
    # its dense fast path with only the existing total-count synchronization.
    # Sparse SFT counts all chunks in one host transfer; only partial chunks
    # need a nonzero gather index.
    counts = None
    if total_valid != batch_size * seq_len:
        counts = torch.stack([valid[:, s:s + chunk_size].sum() for s in starts]).tolist()
    normalize_grad = _normalizer is not None and any(p.requires_grad for p in _normalizer.parameters())
    rematerialize = torch.is_grad_enabled() and (
        hidden_states.requires_grad or lm_head_weight.requires_grad or normalize_grad
    )
    total_sum = None
    for idx, start in enumerate(starts):
        h_chunk = shifted_hidden[:, start:start + chunk_size, :]
        l_chunk = shifted_labels[:, start:start + chunk_size].reshape(-1)
        count = l_chunk.numel() if counts is None else counts[idx]
        if not count:
            continue
        indices = None
        if count != l_chunk.numel():
            indices = valid[:, start:start + chunk_size].reshape(-1).nonzero().flatten()
            l_chunk = l_chunk.index_select(0, indices)
        args = (h_chunk, lm_head_weight, l_chunk, ignore_index, indices, _normalizer)
        if rematerialize:
            chunk_sum = checkpoint(_projected_ce_sum, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            chunk_sum = _projected_ce_sum(*args)
        total_sum = chunk_sum if total_sum is None else total_sum + chunk_sum
    return total_sum / total_valid


def _adafactor_step_number(value) -> int:
    return step_number(value, "Adafactor state step", torch)


class MemoryEfficientAdafactor(_OPTIMIZER_BASE):
    """Built-in factored second-moment optimizer with persistent FP32 moments.

    Matrices keep one row and one column vector (not a fixed byte/parameter
    ratio); other tensors keep a dense second moment. One FP32 matrix scratch
    is reused for squared gradients and the update, without changing normal
    factored-gradient/decay semantics or mutating the gradient itself.
    """

    def __init__(self, params, lr=3e-4, beta2_decay=-0.8, eps=1e-30, weight_decay=0.01) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for MemoryEfficientAdafactor")
        defaults = dict(lr=lr, beta2_decay=beta2_decay, eps=eps, weight_decay=weight_decay)
        validate_adafactor_group(defaults)
        super().__init__(params, defaults)

    def add_param_group(self, param_group) -> None:
        validate_adafactor_group({**self.defaults, **param_group})
        super().add_param_group(param_group)

    def validate_state_dict(self, state_dict) -> None:
        """Reject malformed stored state before replacing any live moments."""
        validate_optimizer_snapshot(
            state_dict, "MemoryEfficientAdafactor", torch,
            layout=live_parameter_layout(state_dict, self),
        )

    def load_state_dict(self, state_dict) -> None:
        # The base Torch loader casts floating moments to parameter dtype.
        # Stage the ORIGINAL FP32 values after caller pre-hooks and install
        # them before caller post-hooks; preserve standard group handling
        # without ever creating half-rounded copies or exposing them to hooks.
        staged = {}

        def prepare(_optimizer, incoming):
            self.validate_state_dict(incoming)
            for saved_group, current_group in zip(incoming["param_groups"], self.param_groups):
                for param_id, param in zip(saved_group["params"], current_group["params"]):
                    saved = incoming["state"].get(param_id)
                    if saved is not None:
                        staged[param] = {
                            key: (_adafactor_step_number(value) if key == "step" else
                                  value.detach().to(device=param.device, dtype=torch.float32, copy=True))
                            for key, value in saved.items()
                        }
            return {**incoming, "state": {}}

        def install(optimizer):
            optimizer.state.update(staged)

        prepare_hook = self.register_load_state_dict_pre_hook(prepare)
        install_hook = self.register_load_state_dict_post_hook(install, prepend=True)
        try:
            super().load_state_dict(state_dict)
        finally:
            prepare_hook.remove()
            install_hook.remove()

    @_NO_GRAD
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # Group values may have changed since construction (e.g. scheduler).
        # Reject malformed options/sparse grads before touching any parameter.
        for group in self.param_groups:
            validate_adafactor_group(group)
            for p in group["params"]:
                if p.grad is not None and (p.grad.layout != torch.strided or not p.is_floating_point()):
                    raise RuntimeError("MemoryEfficientAdafactor requires dense real floating-point gradients")
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            eps = group["eps"]
            beta2_decay = group["beta2_decay"]
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    if p.dim() == 2:
                        state["row"] = torch.zeros(p.shape[0], dtype=torch.float32, device=p.device)
                        state["col"] = torch.zeros(p.shape[1], dtype=torch.float32, device=p.device)
                    else:
                        state["exp_avg_sq"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                state["step"] += 1
                beta2 = 1.0 - state["step"] ** beta2_decay
                beta2 = min(max(beta2, 0.0), 1.0)
                g = p.grad.to(torch.float32)
                update = g.square()
                if p.dim() == 2:
                    row_mean = update.mean(dim=1)
                    col_mean = update.mean(dim=0)
                    state["row"].lerp_(row_mean, weight=1.0 - beta2)
                    state["col"].lerp_(col_mean, weight=1.0 - beta2)
                    row_mean_val = state["row"].mean().clamp_min(eps)
                    # Floor both the row moment and its normalization. If a
                    # tiny finite gradient squares to zero, an all-zero row
                    # and column must not each contribute an inverse 1e-15.
                    r_row = (state["row"].clamp_min(eps) / row_mean_val).clamp_min_(eps).rsqrt_()
                    r_col = state["col"].clamp_min(eps).rsqrt_()
                    update.copy_(g).mul_(r_row[:, None]).mul_(r_col[None, :])
                else:
                    state["exp_avg_sq"].lerp_(update, weight=1.0 - beta2)
                    # Same second-moment floor as the matrix path. Preserve
                    # the old additive epsilon for ordinary moments.
                    update.copy_(state["exp_avg_sq"]).clamp_min_(eps).sqrt_().add_(eps)
                    torch.div(g, update, out=update)
                if wd:
                    update.add_(p, alpha=wd)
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
    uses bitsandbytes on CUDA, with an explicit warning and Adafactor fallback
    when the optional dependency cannot be imported. Constructor failures are
    not hidden as a different algorithm.
    """
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for build_t4_optimizer")
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"unsupported optimizer: {optimizer_name!r}")
    for name, value in (("lr", lr), ("weight_decay", weight_decay)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"optimizer {name} must be finite and non-negative")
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
        if not is_cuda:
            warnings.warn("adamw8bit requested outside CUDA; using MemoryEfficientAdafactor", RuntimeWarning, stacklevel=2)
            return MemoryEfficientAdafactor(param_groups, lr=lr, weight_decay=weight_decay)
        try:
            import bitsandbytes as bnb  # type: ignore
        except (ImportError, OSError) as exc:
            warnings.warn(f"bitsandbytes unavailable; using MemoryEfficientAdafactor ({type(exc).__name__})",
                          RuntimeWarning, stacklevel=2)
            return MemoryEfficientAdafactor(param_groups, lr=lr, weight_decay=weight_decay)
        return bnb.optim.AdamW8bit(param_groups, lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, weight_decay=weight_decay)
    # adamw: fused=True on CUDA when supported.
    fused = bool(is_cuda)
    try:
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=fused)
    except (TypeError, ValueError) as exc:
        if fused:
            warnings.warn(f"fused AdamW unavailable; using unfused AdamW ({type(exc).__name__})",
                          RuntimeWarning, stacklevel=2)
            return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=False)
        raise

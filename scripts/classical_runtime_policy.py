"""Fail-closed runtime policy for new classical continuation stages only.

cuDNN determinism alone does not cover all PyTorch CUDA operators. Apply this
policy before CUDA initialization/model execution, including prepare-only
preflights. PyTorch selects deterministic implementations or raises; this is
not a claim of bitwise equality across releases, devices or untested kernels.
"""
from __future__ import annotations

import copy
import os
import sys


POLICY = 'classical-strict-determinism-v1'
CUBLAS_WORKSPACE_CONFIG = ':4096:8'
_configured_cuda_torch = None
_configured_cuda_receipt = None


def _check_workspace(environ):
    current = environ.get('CUBLAS_WORKSPACE_CONFIG')
    if current is not None and current != CUBLAS_WORKSPACE_CONFIG:
        raise ValueError('strict CUDA policy requires CUBLAS_WORKSPACE_CONFIG=' +
                         CUBLAS_WORKSPACE_CONFIG + '; conflicting value is not overwritten')


def _cuda_details(torch):
    matmul = torch.backends.cuda.matmul
    return dict(device_name=torch.cuda.get_device_name(),
        device_capability=list(torch.cuda.get_device_capability()),
        cuda_runtime=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
        matmul_allow_tf32=bool(matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        allow_fp16_reduced_precision_reduction=bool(matmul.allow_fp16_reduced_precision_reduction),
        allow_bf16_reduced_precision_reduction=bool(matmul.allow_bf16_reduced_precision_reduction))


def configure_runtime_policy(device, *, torch_module=None, environ=None):
    """Apply strict algorithms and return the complete fingerprinted policy.

    CUDA's canonical cuBLAS workspace must be configured before initialization.
    First applying this policy to an already initialized CUDA process is
    rejected, even when the environment now looks correct: late assignment
    cannot establish what an earlier cuBLAS handle observed. A process already
    configured by this helper can call it again for preflight/train discovery.
    CPU does not inspect, override or otherwise require CUDA environment flags.
    Optional injected modules/environment test control flow, not GPU numerics.
    """
    global _configured_cuda_torch, _configured_cuda_receipt
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('unsupported runtime policy device')
    if environ is None:
        environ = os.environ
    if torch_module is None:
        # Importing torch does not initialize CUDA, but set this even earlier
        # for an explicitly CUDA-only standalone process when possible.
        if device == 'cuda' and 'torch' not in sys.modules:
            _check_workspace(environ)
            environ.setdefault('CUBLAS_WORKSPACE_CONFIG', CUBLAS_WORKSPACE_CONFIG)
        import torch as torch_module
    torch = torch_module
    resolved = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    cuda = resolved == 'cuda'
    if cuda:
        if torch.cuda.is_initialized() and _configured_cuda_torch is not torch:
            raise RuntimeError('strict runtime policy must be applied before CUDA initialization; start a fresh process')
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if (_configured_cuda_torch is torch and
                environ.get('CUBLAS_WORKSPACE_CONFIG') != CUBLAS_WORKSPACE_CONFIG):
            raise RuntimeError('strict runtime policy changed after configuration; start a fresh process')
        _check_workspace(environ)
        environ.setdefault('CUBLAS_WORKSPACE_CONFIG', CUBLAS_WORKSPACE_CONFIG)
        if _configured_cuda_torch is torch:
            if (not torch.are_deterministic_algorithms_enabled() or
                    torch.is_deterministic_algorithms_warn_only_enabled() or
                    torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic or
                    not torch.utils.deterministic.fill_uninitialized_memory or
                    any(_configured_cuda_receipt[k] != value for k, value in _cuda_details(torch).items())):
                raise RuntimeError('strict runtime policy changed after configuration; start a fresh process')
            return copy.deepcopy(_configured_cuda_receipt)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if (not torch.are_deterministic_algorithms_enabled() or
            torch.is_deterministic_algorithms_warn_only_enabled()):
        raise RuntimeError('strict deterministic algorithms were not enabled')
    torch.utils.deterministic.fill_uninitialized_memory = True
    if cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic:
            raise RuntimeError('strict cuDNN runtime policy was not applied')
    receipt = dict(policy=POLICY, device=resolved, deterministic_algorithms=True,
                   warn_only=False, fill_uninitialized_memory=True,
                   cublas_workspace_config=CUBLAS_WORKSPACE_CONFIG if cuda else None,
                   cudnn_benchmark=False if cuda else None,
                   cudnn_deterministic=True if cuda else None)
    if cuda:
        # Query device/backend details only after the strict policy and cuBLAS
        # workspace are active. Record precision settings rather than silently
        # changing them; any resume-time drift gets a different fingerprint.
        receipt.update(_cuda_details(torch))
        _configured_cuda_torch = torch
        _configured_cuda_receipt = copy.deepcopy(receipt)
    return receipt

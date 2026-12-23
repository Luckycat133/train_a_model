"""Standalone training defaults, including the legacy checkpoint and compile settings."""

from importlib import import_module as _import_module
from pathlib import Path as _Path
from runpy import run_path as _run_path

# Prefer normal package import when available so constants stay aligned with sys.modules;
# fall back to file-based runpy only when loaded standalone outside sys.path.
_defaults_path = _Path(__file__).resolve().with_name("config") / "_defaults.py"
try:
    _defaults_mod = _import_module("src.config._defaults")
    _defaults = {name: getattr(_defaults_mod, name) for name in _defaults_mod.__all__}
except Exception:
    _defaults = _run_path(str(_defaults_path))
globals().update(_defaults)

USE_GRADIENT_CHECKPOINTING = True  # Keep legacy default True for parity with tests/test_cli_contract.py
COMPILE_MODE = "reduce-overhead"  # "reduce-overhead" for training, "max-autotune" for inference
COMPILE_BACKEND = "inductor"  # "inductor" is the default PyTorch 2.0 backend
COMPILE_DYNAMIC = True  # Enable dynamic shapes for flexibility with varying sequence lengths

__all__ = list(_defaults.keys()) + [
    "USE_GRADIENT_CHECKPOINTING",
    "COMPILE_MODE",
    "COMPILE_BACKEND",
    "COMPILE_DYNAMIC",
]

"""Standalone training defaults, including the legacy checkpoint and compile settings."""

from pathlib import Path as _Path
from runpy import run_path as _run_path

# File-based callers can load this module without the repository on sys.path.
_defaults = _run_path(str(_Path(__file__).resolve().with_name("config") / "_defaults.py"))
globals().update({name: _defaults[name] for name in _defaults["__all__"]})

USE_GRADIENT_CHECKPOINTING = True  # Now enabled by default - improves effective depth
COMPILE_MODE = "reduce-overhead"  # "reduce-overhead" for training, "max-autotune" for inference
COMPILE_BACKEND = "inductor"  # "inductor" is the default PyTorch 2.0 backend
COMPILE_DYNAMIC = True  # Enable dynamic shapes for flexibility with varying sequence lengths

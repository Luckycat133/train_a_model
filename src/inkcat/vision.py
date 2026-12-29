"""Vision tiling planning (pure stdlib). Zero external runtime dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VisionEncoderSpec:
    """Vision encoder tiling configuration."""

    image_size: int = 448
    patch_size: int = 14
    spatial_merge: int = 2
    max_tiles: int = 6
    include_thumbnail: bool = True
    hidden_size: int = 1152


@dataclass(frozen=True)
class TilePlan:
    """Deterministic tiling plan for an image."""

    grid_w: int
    grid_h: int
    num_tiles: int
    tokens_per_tile: int
    total_image_tokens: int
    aspect_distortion: float


def _validate_dimension(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    if not float(value).is_integer() or value != value:  # NaN guard for completeness
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def plan_image_tiles(
    width: int,
    height: int,
    spec: Optional[VisionEncoderSpec] = None,
) -> TilePlan:
    """Compute a deterministic image tile grid.

    Picks the (grid_w, grid_h) with grid_w * grid_h <= max_tiles whose aspect
    ratio best matches the image aspect ratio.  Tiles are ordered
    left-to-right, top-to-bottom.
    """
    _validate_dimension(width, "width")
    _validate_dimension(height, "height")
    if spec is None:
        spec = VisionEncoderSpec()

    if not isinstance(spec, VisionEncoderSpec):
        raise TypeError("spec must be a VisionEncoderSpec instance")

    aspect = width / height
    best_w, best_h = 1, 1
    best_error = float("inf")
    for grid_h in range(1, spec.max_tiles + 1):
        for grid_w in range(1, spec.max_tiles + 1):
            if grid_w * grid_h > spec.max_tiles:
                continue
            grid_aspect = grid_w / grid_h
            error = abs(grid_aspect - aspect)
            if error < best_error - 1e-12:
                best_error = error
                best_w, best_h = grid_w, grid_h
            elif abs(error - best_error) <= 1e-12 and grid_w * grid_h < best_w * best_h:
                best_w, best_h = grid_w, grid_h

    grid_w, grid_h = best_w, best_h
    num_tiles = grid_w * grid_h
    if spec.include_thumbnail:
        num_tiles += 1

    tokens_per_tile = (spec.image_size // spec.patch_size // spec.spatial_merge) ** 2
    total_image_tokens = num_tiles * tokens_per_tile
    aspect_distortion = abs(grid_w / grid_h - aspect)

    return TilePlan(
        grid_w=grid_w,
        grid_h=grid_h,
        num_tiles=num_tiles,
        tokens_per_tile=tokens_per_tile,
        total_image_tokens=total_image_tokens,
        aspect_distortion=aspect_distortion,
    )

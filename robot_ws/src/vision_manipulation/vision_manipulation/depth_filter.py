"""Depth validity handling for noisy RGB-D sensors (numpy only).

The Gazebo camera returns ideal depth: every pixel valid, no noise. A real sensor does not. This module turns a raw
metre-valued depth image into one where unusable pixels are NaN, and reports how much of an image region survived,
so that later stages can lower their confidence instead of silently using fewer points.

Removed as invalid:
  * non-finite, zero, negative, or outside [min_depth_m, max_depth_m];
  * flying pixels: a pixel that has a neighbour much closer AND a neighbour much farther in its 3x3 window. These
    appear at depth edges, where the sensor averages foreground and background and reports a depth that belongs to
    neither. Left in, they smear an object's footprint toward the background.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DepthFilterConfig:
    min_depth_m: float = 0.15
    max_depth_m: float = 3.0
    flying_jump_m: float = 0.015     # neighbour difference that makes a pixel a flying-pixel candidate
    remove_flying: bool = True


@dataclass
class DepthStats:
    n_pixels: int
    n_invalid_input: int        # NaN, <= 0, or out of range before any filtering
    n_flying: int               # removed as flying pixels
    valid_fraction: float       # valid pixels / n_pixels after filtering

    def to_dict(self):
        return dict(self.__dict__)


def _neighbour_extremes(depth: np.ndarray):
    """Min and max over the 8 neighbours of each pixel (NaN neighbours ignored)."""
    pad = np.pad(depth, 1, mode='constant', constant_values=np.nan)
    h, w = depth.shape
    stack = np.stack([pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                      for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    with np.errstate(all='ignore'):
        all_nan = np.all(np.isnan(stack), axis=0)
        lo = np.where(all_nan, np.nan, np.nanmin(np.where(np.isnan(stack), np.inf, stack), axis=0))
        hi = np.where(all_nan, np.nan, np.nanmax(np.where(np.isnan(stack), -np.inf, stack), axis=0))
    return lo, hi


def clean_depth(depth_m: np.ndarray, cfg: DepthFilterConfig | None = None):
    """Return (depth with invalid pixels set to NaN, DepthStats)."""
    cfg = cfg or DepthFilterConfig()
    d = np.array(depth_m, dtype=np.float32, copy=True)
    bad = ~np.isfinite(d) | (d < cfg.min_depth_m) | (d > cfg.max_depth_m)
    n_in = int(bad.sum())
    d[bad] = np.nan
    n_fly = 0
    if cfg.remove_flying:
        lo, hi = _neighbour_extremes(d)
        with np.errstate(invalid='ignore'):
            flying = np.isfinite(d) & (d - lo > cfg.flying_jump_m) & (hi - d > cfg.flying_jump_m)
        n_fly = int(flying.sum())
        d[flying] = np.nan
    return d, DepthStats(d.size, n_in, n_fly, float(np.isfinite(d).mean()))


def region_valid_fraction(depth_clean: np.ndarray, mask: np.ndarray) -> float:
    """Share of the pixels inside a mask or box that hold a valid depth."""
    n = int(mask.sum())
    return float(np.isfinite(depth_clean[mask]).sum() / n) if n else 0.0

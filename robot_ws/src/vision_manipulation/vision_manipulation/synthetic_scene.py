"""Synthetic RGB-D scenes with exact ground truth, for measuring localization (numpy only, no ROS, no Gazebo).

This is a ray-cast renderer of boxes on a table plane, plus a sensor-noise model. It is NOT Gazebo and the noise
model is the author's assumption (Gaussian noise growing with the square of depth, random holes, flying pixels
at depth edges), not a measured RealSense or Kinect profile. Results computed on it say how the estimators
behave under that noise; they say nothing about a real sensor.

Everything is in the robot base frame (table top at z = 0), like tests/synthetic.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detection import Detection
from .geometry import CameraIntrinsics

COLOURS = {'red_cube': (200, 40, 40), 'green_cube': (40, 170, 60), 'blue_cube': (50, 70, 210)}
TABLE_RGB = (150, 135, 110)


@dataclass
class SceneObject:
    label: str
    center: tuple          # (x, y, z) box centre in the base frame
    size: float = 0.05     # footprint edge [m]
    yaw: float = 0.0
    height: float | None = None   # None = a cube; a taller box stands in for a bottle, tool or other occluder

    @property
    def size3(self):
        return (self.size, self.size, self.height if self.height else self.size)


@dataclass
class SensorNoise:
    """Depth noise model. All zero = the ideal sensor the Gazebo camera behaves like."""
    sigma0_m: float = 0.0            # constant std [m]
    sigma_per_m2: float = 0.0        # extra std = sigma_per_m2 * z^2 (structured-light/stereo-like growth)
    hole_fraction: float = 0.0       # fraction of pixels dropped to NaN, independent per pixel
    flying_prob: float = 0.0         # at depth edges, probability the pixel is a mix of foreground and background
    edge_jump_m: float = 0.03        # depth difference to a neighbour that counts as an edge

    @property
    def is_ideal(self) -> bool:
        return not (self.sigma0_m or self.sigma_per_m2 or self.hole_fraction or self.flying_prob)


@dataclass
class Frame:
    depth: np.ndarray            # (H, W) float32 metres, NaN invalid, noise applied
    depth_gt: np.ndarray         # (H, W) exact
    rgb: np.ndarray              # (H, W, 3) uint8
    ids: np.ndarray              # (H, W) int: 0 table / background, i + 1 = objects[i]
    alone_px: np.ndarray         # per-object pixel count if rendered alone (no other objects)
    objects: list = field(default_factory=list)

    def mask(self, i: int) -> np.ndarray:
        return self.ids == i + 1

    def visible_fraction(self, i: int) -> float:
        """Share of object i's pixels that are not hidden by other objects (1 = unoccluded)."""
        return float(self.mask(i).sum() / max(self.alone_px[i], 1))


def _ray_box(o, d, center, size, yaw):
    """Entry distance t and entry face normal axis of rays o + t d into a yaw-rotated box; inf where missed."""
    c, s = np.cos(-yaw), np.sin(-yaw)
    Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    ob = Rb @ (o - np.asarray(center))
    db = d @ Rb.T
    half = np.asarray(size) / 2.0
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (-half - ob) / db, (half - ob) / db
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= tmin) & (tmax > 0)
    face = np.nanargmax(np.minimum(t1, t2), axis=-1)
    return np.where(hit, tmin, np.inf), face, Rb


def render(intr: CameraIntrinsics, T_base_cam: np.ndarray, objects: list[SceneObject],
           table_z: float = 0.0, noise: SensorNoise | None = None, rng: np.random.Generator | None = None,
           colours: dict | None = None, table_rgb: tuple | None = None) -> Frame:
    """`colours` (label -> RGB) and `table_rgb` override the defaults; the depth model is unaffected."""
    rng = rng or np.random.default_rng(0)
    colours = COLOURS if colours is None else colours
    us, vs = np.meshgrid(np.arange(intr.width) + 0.0, np.arange(intr.height) + 0.0)
    d_cam = np.stack([(us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, np.ones_like(us)], -1)
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    d = d_cam @ R.T

    with np.errstate(divide='ignore', invalid='ignore'):
        t_plane = (table_z - o[2]) / d[..., 2]
    base_t = np.where(t_plane > 0, t_plane, np.inf)

    hits = [_ray_box(o, d, ob.center, ob.size3, ob.yaw) for ob in objects]
    t_best, ids = base_t.copy(), np.zeros(us.shape, dtype=np.int32)
    rgb = np.empty(us.shape + (3,), np.uint8)
    rgb[:] = TABLE_RGB if table_rgb is None else table_rgb
    for i, (t, face, Rb) in enumerate(hits):
        closer = t < t_best
        t_best = np.where(closer, t, t_best)
        ids = np.where(closer, i + 1, ids)
    for i, ob in enumerate(objects):
        m = ids == i + 1
        t, face, Rb = hits[i]
        # Lambert-like shade: faces whose normal points up are brightest, so the top face is separable by colour
        shade = np.where(face == 2, 1.0, np.where(face == 0, 0.75, 0.6))
        base = np.array(colours.get(ob.label, (180, 180, 180)), float)
        rgb[m] = np.clip(base[None, :] * shade[m][:, None], 0, 255).astype(np.uint8)

    alone = np.array([int(np.isfinite(hits[i][0]).sum() - ((hits[i][0] >= base_t) & np.isfinite(hits[i][0])).sum())
                      for i in range(len(objects))])
    depth_gt = t_best.astype(np.float32)
    depth_gt[~np.isfinite(depth_gt)] = np.nan
    depth = apply_noise(depth_gt, noise or SensorNoise(), rng)
    return Frame(depth=depth, depth_gt=depth_gt, rgb=rgb, ids=ids, alone_px=alone, objects=list(objects))


def apply_noise(depth_gt: np.ndarray, noise: SensorNoise, rng: np.random.Generator) -> np.ndarray:
    depth = depth_gt.copy()
    if noise.is_ideal:
        return depth
    valid = np.isfinite(depth)
    if noise.sigma0_m or noise.sigma_per_m2:
        sigma = noise.sigma0_m + noise.sigma_per_m2 * np.nan_to_num(depth) ** 2
        depth = depth + rng.normal(size=depth.shape).astype(np.float32) * sigma.astype(np.float32)
    if noise.flying_prob:
        pad = np.pad(depth_gt, 1, mode='edge')
        nbrs = np.stack([pad[1 + dy:pad.shape[0] - 1 + dy, 1 + dx:pad.shape[1] - 1 + dx]
                         for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))])
        far = np.nanmax(nbrs, axis=0)
        edge = valid & (far - depth_gt > noise.edge_jump_m)
        pick = edge & (rng.random(depth.shape) < noise.flying_prob)
        mix = rng.random(depth.shape).astype(np.float32)
        depth = np.where(pick, depth_gt + mix * (far - depth_gt), depth)
    if noise.hole_fraction:
        depth[rng.random(depth.shape) < noise.hole_fraction] = np.nan
    return depth.astype(np.float32)


def perturb_mask(mask: np.ndarray, rng: np.random.Generator, boundary_px: float = 1.0,
                 dropout: float = 0.0) -> np.ndarray:
    """A segmentation-model-like mask: a randomly eroded or dilated boundary and a few dropped pixels.

    This is NOT a trained segmenter. It stands in for one with a stated boundary error, so the geometry that
    consumes masks can be tested against imperfect masks.
    """
    out = mask.astype(np.uint8)
    shift = int(round(rng.normal(0.0, boundary_px)))
    if shift:
        k = np.ones((2 * abs(shift) + 1,) * 2, np.uint8)
        out = cv2.dilate(out, k) if shift > 0 else cv2.erode(out, k)
    out = out.astype(bool)
    if dropout:
        out &= rng.random(out.shape) >= dropout
    return out


def mask_bbox(mask: np.ndarray, label: str = 'red_cube', confidence: float = 0.95,
              jitter_px: float = 0.0, rng: np.random.Generator | None = None) -> Detection | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1.0, ys.max() + 1.0
    if jitter_px and rng is not None:
        x1, y1, x2, y2 = (v + rng.normal(0.0, jitter_px) for v in (x1, y1, x2, y2))
    return Detection(label, confidence, float(x1), float(y1), float(x2), float(y2))

"""Point-cloud geometry for a cube of known edge length resting on a table (numpy and OpenCV only).

Input is the 3D points (robot base frame) of ONE object's mask, with the table removed. Output is a pose with
an uncertainty and the evidence behind it. The model is deliberately narrow:

  * the object is a cube of known edge `size`, standing flat on the support plane (the planner assumes that too);
  * only the top-face layer is used for the footprint, so the visible side faces cannot widen it;
  * the cube is symmetric under 90 deg, so yaw is reported in [-45, 45) deg.

Occlusion-aware part. Another object in front of the cube hides one side of the top face. Fitting a rectangle to
what remains puts the centre at the middle of the VISIBLE part, which is biased toward the visible side by half
the hidden width. Because the cube size is known, the missing width is known too (size - observed extent), and
the fix is to anchor the fit to an edge that really is a cube edge. Which edges are real is told by the caller
through `reliable_boundary` (boundary points of the top face that are not next to another object or to missing
depth). With no such flags the hull of the points is trusted, which is correct only for an unoccluded cube.

When neither end of an axis is reliable the centre along that axis is the middle of the feasible interval and
sigma is large, so the decision stage can refuse to act on it.

All uncertainties are heuristics (see `docs/perception_upgrade.md`): they are checked against ground truth on
synthetic scenes, not derived from a sensor model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import apply_transform, deproject, wrap_yaw_quarter_turn


@dataclass
class PoseConfig:
    support_z: float = 0.0
    support_margin_m: float = 0.008
    top_layer_tol_m: float = 0.006      # points within this of the top height form the top-face layer
    edge_tol_m: float = 0.006           # slack when deciding that an extent is shorter than the cube
    min_points: int = 15
    min_top_points: int = 12
    min_boundary_points: int = 6
    yaw_step_deg: float = 1.0
    anchor_edge_min_pts: int = 3
    edge_quantile: float = 0.01
    noise_bias_factor: float = 0.7    # systematic centre bias as a fraction of the vertical noise
    top_band_sigmas: float = 1.5      # half-width of the top-face band in units of the vertical noise
    expected_top_slack_m: float = 0.02  # how far the data's top may be from support_z + size before the prior is dropped


@dataclass
class PoseEstimate:
    ok: bool
    reason: str = 'ok'
    position: np.ndarray | None = None       # box centre in the base frame
    yaw: float = 0.0                          # about +Z, folded to [-pi/4, pi/4)
    tilt_deg: float = 0.0                     # top-face normal vs vertical
    n_points: int = 0
    n_top: int = 0
    top_z: float = float('nan')
    extent_uv: tuple = (0.0, 0.0)             # observed top-face extents along the yaw axes
    missing_uv: tuple = (0.0, 0.0)            # size - extent, clipped at 0
    anchored: tuple = ('mid', 'mid')          # per axis: 'mid' (full extent), 'min', 'max', or 'ambiguous'
    visible_fraction: float = 0.0             # observed top-face area / size^2 (hull area, capped at 1)
    sigma_xy: float = float('inf')            # 1-sigma horizontal position uncertainty [m]
    sigma_yaw: float = float('inf')           # 1-sigma yaw uncertainty [rad]
    flags: list = field(default_factory=list)

    def to_dict(self):
        d = dict(self.__dict__)
        d['position'] = None if self.position is None else [float(v) for v in self.position]
        d['extent_uv'] = [float(v) for v in self.extent_uv]
        d['missing_uv'] = [float(v) for v in self.missing_uv]
        d['anchored'] = list(self.anchored)
        return d


def masked_points(depth_clean: np.ndarray, mask: np.ndarray, intr, T_robot_camera: np.ndarray):
    """Valid-depth pixels of a mask as base-frame points. Returns (points (N,3), us (N,), vs (N,))."""
    sel = mask & np.isfinite(depth_clean)
    vs, us = np.nonzero(sel)
    pts = apply_transform(T_robot_camera, deproject(us, vs, depth_clean[sel], intr))
    return pts, us, vs


def _rotate(xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return xy @ np.array([[c, s], [-s, c]]).T  # (x, y) -> (u, v) in the box frame


def _hull_boundary(xy: np.ndarray, step: float = 0.002) -> np.ndarray:
    hull = cv2.convexHull((xy * 1e5).astype(np.int32)).reshape(-1, 2) / 1e5
    if len(hull) < 3:
        return xy
    pts = []
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        n = max(int(np.linalg.norm(b - a) / step), 1)
        pts.append(a + (b - a) * (np.arange(n)[:, None] / n))
    return np.concatenate(pts)


def _outline_yaw(boundary_xy: np.ndarray, step_deg: float) -> float:
    """Yaw at which the boundary points lie closest to the sides of an axis-aligned bounding box."""
    best, best_cost = 0.0, np.inf
    for deg in np.arange(0.0, 90.0, step_deg):
        uv = _rotate(boundary_xy, np.deg2rad(deg))
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        d = np.minimum.reduce([np.abs(uv[:, 0] - lo[0]), np.abs(uv[:, 0] - hi[0]),
                               np.abs(uv[:, 1] - lo[1]), np.abs(uv[:, 1] - hi[1])])
        cost = float(np.mean(d ** 2))
        if cost < best_cost:
            best, best_cost = float(np.deg2rad(deg)), cost
    return best


def estimate_cube_pose(points: np.ndarray, size: float, cfg: PoseConfig,
                       reliable_boundary: np.ndarray | None = None) -> PoseEstimate:
    """Pose of a flat-lying cube from its visible points. `reliable_boundary` is a bool flag per point."""
    pts = np.asarray(points, dtype=float)
    est = PoseEstimate(ok=False)
    keep = pts[:, 2] > cfg.support_z + cfg.support_margin_m
    if reliable_boundary is not None:
        reliable_boundary = np.asarray(reliable_boundary, bool)[keep]
    pts = pts[keep]
    est.n_points = int(len(pts))
    if est.n_points < cfg.min_points:
        est.reason = f'{est.n_points} points above the support plane (need {cfg.min_points})'
        return est

    # Discard points far from the bulk (stray background pixels that slipped into the mask).
    med = np.median(pts, axis=0)
    near = np.linalg.norm(pts[:, :2] - med[:2], axis=1) < 1.5 * size
    pts = pts[near]
    reliable_boundary = None if reliable_boundary is None else reliable_boundary[near]

    # Top-face layer. Selecting "the highest points" would pick the points whose depth noise happens to be upward,
    # which for a camera looking down also drags them toward the camera. A band centred on the plane height has no such
    # selection bias. For a cube standing on the support plane that height is known (support_z + size); the data decide
    # whether to believe it, and otherwise the band is centred on the data's own top height.
    top_ref = float(np.percentile(pts[:, 2], 90))
    expected = cfg.support_z + size
    centre_z = expected if abs(top_ref - expected) <= cfg.expected_top_slack_m else top_ref
    if centre_z is not expected:
        est.flags.append('top_height_differs_from_flat_cube')
    band = cfg.top_layer_tol_m
    for _ in range(2):
        near_band = np.abs(pts[:, 2] - centre_z) < max(band, 0.015)
        sig = max(1.4826 * float(np.median(np.abs(pts[near_band, 2] - np.median(pts[near_band, 2])))), 0.0005) if near_band.sum() > 5 else 0.0005
        band = max(cfg.top_layer_tol_m, cfg.top_band_sigmas * sig)
    top = np.abs(pts[:, 2] - centre_z) < band
    est.n_top = int(top.sum())
    if est.n_top < cfg.min_top_points:
        est.reason = f'only {est.n_top} points on the top face (need {cfg.min_top_points})'
        return est
    top_xyz = pts[top]
    narrow = np.abs(top_xyz[:, 2] - centre_z) < max(0.003, 1.0 * sig)  # side-face points inside the wide band would drag it down
    est.top_z = float(np.median(top_xyz[narrow, 2])) if narrow.sum() >= 5 else float(np.median(top_xyz[:, 2]))
    xy = top_xyz[:, :2]
    z_sigma = max(1.4826 * float(np.median(np.abs(top_xyz[:, 2] - est.top_z))), 0.0005)

    # Tilt of the top face (SVD plane fit). Informational unless the caller gates on it.
    if est.n_top >= 30:
        c = top_xyz - top_xyz.mean(axis=0)
        n = np.linalg.svd(c, full_matrices=False)[2][-1]
        est.tilt_deg = float(np.degrees(np.arccos(min(abs(n[2]), 1.0))))

    if reliable_boundary is not None and int(reliable_boundary[top].sum()) >= cfg.min_boundary_points:
        edge_flags = reliable_boundary[top]
        bxy = xy[edge_flags]
    else:
        bxy = _hull_boundary(xy)
        edge_flags = None
        if reliable_boundary is not None:
            est.flags.append('few_reliable_boundary_points')

    est.yaw = _outline_yaw(bxy, cfg.yaw_step_deg)
    uv = _rotate(xy, est.yaw)
    buv = _rotate(bxy, est.yaw)
    # Edges from the q / (100-q) % quantiles extrapolated under uniform density, so single noisy points do not set the edge.
    q = cfg.edge_quantile
    q_lo, q_hi = np.percentile(uv, 100 * q, axis=0), np.percentile(uv, 100 * (1 - q), axis=0)
    span = (q_hi - q_lo) / (1 - 2 * q)
    lo, hi = q_lo - q * span, q_hi + q * span
    extent = hi - lo
    est.extent_uv = (float(extent[0]), float(extent[1]))
    est.missing_uv = (float(max(size - extent[0], 0.0)), float(max(size - extent[1], 0.0)))
    tol = cfg.edge_tol_m + 2.0 * z_sigma

    centre_uv, anchored, axis_sigma = np.zeros(2), [], np.zeros(2)
    # Random part shrinks with the number of points; the systematic part does not. With depth noise, camera-facing
    # side-face points whose noise happens to be upward fall inside the top band and pull the centre toward the
    # camera, by roughly 0.6 of the vertical noise (measured on synthetic scenes, development seeds). It is not
    # corrected, only carried in sigma.
    edge_sigma = float(np.hypot(1.5 * z_sigma / np.sqrt(max(est.n_top / 10.0, 1.0)), cfg.noise_bias_factor * z_sigma))
    for a in range(2):
        if extent[a] >= size - tol:
            if extent[a] > size + 2 * tol:
                est.flags.append('oversize_extent')  # other pixels merged into the mask
            centre_uv[a] = 0.5 * (lo[a] + hi[a])
            anchored.append('mid')
            axis_sigma[a] = edge_sigma
        else:
            # A confirmed edge is a line of reliable boundary points across the MIDDLE of the other axis; reliable
            # points that only sit near the corners belong to the perpendicular edges, not to this one.
            other = 1 - a
            mid = 0.5 * (lo[other] + hi[other])
            central = np.abs(buv[:, other] - mid) < 0.2 * max(extent[other], 1e-6)
            near_lo = int(((np.abs(buv[:, a] - lo[a]) < cfg.edge_tol_m) & central).sum())
            near_hi = int(((np.abs(buv[:, a] - hi[a]) < cfg.edge_tol_m) & central).sum())
            if edge_flags is None:
                # No reliability information: the points are all we know, so treat the visible part as the whole.
                centre_uv[a] = 0.5 * (lo[a] + hi[a])
                anchored.append('mid')
                axis_sigma[a] = edge_sigma + (size - extent[a]) / np.sqrt(12.0)
            elif near_lo >= cfg.anchor_edge_min_pts and near_lo >= near_hi:
                centre_uv[a] = lo[a] + size / 2.0
                anchored.append('min')
                axis_sigma[a] = edge_sigma + 0.003
            elif near_hi >= cfg.anchor_edge_min_pts:
                centre_uv[a] = hi[a] - size / 2.0
                anchored.append('max')
                axis_sigma[a] = edge_sigma + 0.003
            else:
                centre_uv[a] = 0.5 * (lo[a] + hi[a])
                anchored.append('ambiguous')
                axis_sigma[a] = edge_sigma + (size - extent[a]) / np.sqrt(12.0)
                est.flags.append('ambiguous_axis')
    est.anchored = tuple(anchored)
    c, s = np.cos(est.yaw), np.sin(est.yaw)
    cx, cy = np.array([[c, -s], [s, c]]) @ centre_uv  # back to the base frame
    est.position = np.array([cx, cy, est.top_z - size / 2.0])
    est.sigma_xy = float(np.hypot(*axis_sigma))
    hull = cv2.convexHull((xy * 1e5).astype(np.int32)).reshape(-1, 2) / 1e5
    est.visible_fraction = float(min(cv2.contourArea(hull.astype(np.float32)) / size ** 2, 1.0))
    n_b = len(bxy) if edge_flags is not None else cfg.min_boundary_points
    est.sigma_yaw = float(np.arctan(edge_sigma / (0.5 * max(extent.max(), 1e-3))) / np.sqrt(max(n_b / 10.0, 1.0))
                          + (0.3 if 'ambiguous_axis' in est.flags and n_b < 2 * cfg.min_boundary_points else 0.0))
    est.yaw = wrap_yaw_quarter_turn(est.yaw)
    est.ok = True
    return est

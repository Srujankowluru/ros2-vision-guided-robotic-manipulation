"""Depth-based 3D object localization (numpy/OpenCV only, no ROS imports).

Method
------
The 2D box centre is NOT used as a 3D position. Instead every valid depth pixel
inside the (slightly shrunk) bounding box is back-projected with the camera
intrinsics and transformed into the robot frame. Points on the supporting table
plane are removed; the remaining object points (top face and camera-facing side
faces) all lie inside the object's footprint, so the footprint centre and yaw
are estimated with a minimum-area rectangle of their XY coordinates. The top
height is the 95th percentile of point heights.
For objects of known height the centre height is ``top_z - height / 2``;
otherwise the object is assumed to rest on the table: ``(top_z + table_z) / 2``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detection import Detection, validate_detection
from .geometry import (CameraIntrinsics, apply_transform, check_reachability, deproject,
                       wrap_yaw_quarter_turn)

OK = 'OK'
INVALID_DETECTION = 'INVALID_DETECTION'
MISSING_DEPTH = 'MISSING_DEPTH'
OUT_OF_RANGE = 'OUT_OF_RANGE'
NO_OBJECT_POINTS = 'NO_OBJECT_POINTS'
UNREACHABLE = 'UNREACHABLE'


@dataclass
class LocalizerConfig:
    min_depth_m: float = 0.15
    max_depth_m: float = 3.0
    bbox_shrink: float = 0.03
    min_valid_depth_fraction: float = 0.3
    min_bbox_px: float = 6.0
    min_confidence: float = 0.5
    support_plane_z: float = 0.0
    support_plane_margin_m: float = 0.008
    min_object_points: int = 15
    object_sizes_m: dict = field(default_factory=dict)
    workspace_min: tuple = (0.20, -0.55, -0.02)
    workspace_max: tuple = (0.85, 0.55, 0.30)
    min_reach_m: float = 0.20
    max_reach_m: float = 0.80


@dataclass
class LocalizationResult:
    label: str
    confidence: float
    status: str
    reason: str
    position: np.ndarray | None = None      # object centre in the robot frame [m]
    yaw: float = 0.0                        # rotation about robot Z [rad], cube symmetry folded
    n_points: int = 0
    valid_depth_fraction: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == OK

    def to_dict(self):
        return {
            'label': self.label, 'confidence': self.confidence, 'status': self.status,
            'reason': self.reason,
            'position': None if self.position is None else [float(v) for v in self.position],
            'yaw': self.yaw, 'n_points': self.n_points,
            'valid_depth_fraction': self.valid_depth_fraction,
        }


def localize_detection(det: Detection, depth_m: np.ndarray, intr: CameraIntrinsics,
                       T_robot_camera: np.ndarray, cfg: LocalizerConfig) -> LocalizationResult:
    """Estimate the 3D centre of a detected object in the robot frame.

    ``depth_m`` is float metres with NaN for invalid pixels (see geometry.depth_to_metres),
    ``T_robot_camera`` maps camera-optical-frame points into the robot frame.
    """
    res = LocalizationResult(label=det.label, confidence=det.confidence, status=OK, reason='ok')

    if depth_m.shape[:2] != (intr.height, intr.width):
        res.status, res.reason = INVALID_DETECTION, (
            f'depth image {depth_m.shape[1]}x{depth_m.shape[0]} does not match '
            f'camera info {intr.width}x{intr.height}')
        return res

    ok, reason = validate_detection(det, intr.width, intr.height, cfg.min_confidence, cfg.min_bbox_px)
    if not ok:
        res.status, res.reason = INVALID_DETECTION, reason
        return res

    sx, sy = cfg.bbox_shrink * det.width, cfg.bbox_shrink * det.height
    u0 = int(np.clip(np.floor(det.x1 + sx), 0, intr.width - 1))
    u1 = int(np.clip(np.ceil(det.x2 - sx), u0 + 1, intr.width))
    v0 = int(np.clip(np.floor(det.y1 + sy), 0, intr.height - 1))
    v1 = int(np.clip(np.ceil(det.y2 - sy), v0 + 1, intr.height))
    roi = depth_m[v0:v1, u0:u1]

    finite = np.isfinite(roi)
    in_range = finite & (roi >= cfg.min_depth_m) & (roi <= cfg.max_depth_m)
    res.valid_depth_fraction = float(in_range.mean()) if roi.size else 0.0
    if res.valid_depth_fraction < cfg.min_valid_depth_fraction:
        if finite.mean() >= cfg.min_valid_depth_fraction:
            res.status = OUT_OF_RANGE
            res.reason = (f'depth outside [{cfg.min_depth_m}, {cfg.max_depth_m}] m '
                          f'for {1.0 - res.valid_depth_fraction:.0%} of the box')
        else:
            res.status = MISSING_DEPTH
            res.reason = f'only {res.valid_depth_fraction:.0%} valid depth pixels in the box'
        return res

    vs, us = np.nonzero(in_range)
    pts_cam = deproject(us + u0, vs + v0, roi[in_range], intr)
    pts = apply_transform(T_robot_camera, pts_cam)

    obj = pts[pts[:, 2] > cfg.support_plane_z + cfg.support_plane_margin_m]
    res.n_points = int(len(obj))
    if res.n_points < cfg.min_object_points:
        res.status = NO_OBJECT_POINTS
        res.reason = f'{res.n_points} points above the support plane (need {cfg.min_object_points})'
        return res

    top_z = float(np.percentile(obj[:, 2], 95))
    # Visible top and side faces all project inside the object's footprint, so the
    # minimum-area rectangle of the XY points recovers the footprint centre and yaw.
    xy_pts = obj[:, :2]
    size = cfg.object_sizes_m.get(det.label)
    if size:
        med = np.median(xy_pts, axis=0)
        xy_pts = xy_pts[np.linalg.norm(xy_pts - med, axis=1) < 1.5 * size]
    (cx, cy), _, angle_deg = cv2.minAreaRect(xy_pts.astype(np.float32))
    xy = np.array([cx, cy])
    res.yaw = wrap_yaw_quarter_turn(np.deg2rad(angle_deg))

    # Unknown height: assume the object rests on the support plane.
    z = top_z - size / 2.0 if size else 0.5 * (top_z + cfg.support_plane_z)
    res.position = np.array([xy[0], xy[1], z])

    reachable, why = check_reachability(res.position, cfg.workspace_min, cfg.workspace_max,
                                        cfg.min_reach_m, cfg.max_reach_m)
    if not reachable:
        res.status, res.reason = UNREACHABLE, why
    return res

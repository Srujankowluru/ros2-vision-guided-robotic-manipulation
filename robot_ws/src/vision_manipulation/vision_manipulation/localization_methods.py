"""Four ways to turn a detection into a 3D object pose, built to be compared on the same inputs.

    box_centre_depth      A  depth at the 2D box centre, deprojected. The naive baseline.
    mask_depth_centroid   B  mean of the mask's 3D points (xy), top height from the mask, yaw from a min-area box.
    mask_pointcloud       C  mask -> top-face layer -> known-size square fit anchored to real edges
                             (pointcloud.estimate_cube_pose), with uncertainty. Occlusion-aware.
    box_points_existing   D  the estimator the repository already had (localization.localize_detection): all depth
                             points in the box, table removed, min-area rectangle.

All return a `MethodResult` in the robot base frame. A, B and D give no uncertainty (`sigma_xy` is None); only C
does. See `scripts/evaluate_perception.py` for the comparison and `docs/perception_upgrade.md` for what it shows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .depth_filter import region_valid_fraction
from .detection import Detection
from .geometry import CameraIntrinsics, apply_transform, deproject, wrap_yaw_quarter_turn
from .localization import LocalizerConfig, localize_detection
from .pointcloud import PoseConfig, PoseEstimate, estimate_cube_pose, masked_points


@dataclass
class MethodResult:
    method: str
    ok: bool
    position: np.ndarray | None = None
    yaw: float = 0.0
    reason: str = 'ok'
    sigma_xy: float | None = None
    sigma_yaw: float | None = None
    detail: dict = field(default_factory=dict)


def box_centre_depth(det: Detection, depth_m: np.ndarray, intr: CameraIntrinsics, T_robot_camera: np.ndarray,
                     win: int = 2) -> MethodResult:
    u, v = int(round(det.center[0])), int(round(det.center[1]))
    h, w = depth_m.shape
    if not (0 <= u < w and 0 <= v < h):
        return MethodResult('box_centre_depth', False, reason='box centre outside the image')
    patch = depth_m[max(v - win, 0):v + win + 1, max(u - win, 0):u + win + 1]
    z = np.nanmedian(patch) if np.isfinite(patch).any() else np.nan
    if not np.isfinite(z):
        return MethodResult('box_centre_depth', False, reason='no valid depth at the box centre')
    p = apply_transform(T_robot_camera, deproject([det.center[0]], [det.center[1]], [z], intr))[0]
    return MethodResult('box_centre_depth', True, position=p, yaw=0.0)


def mask_depth_centroid(mask: np.ndarray, depth_clean: np.ndarray, intr: CameraIntrinsics, T_robot_camera: np.ndarray,
                        size: float, support_z: float = 0.0, margin: float = 0.008) -> MethodResult:
    pts, _, _ = masked_points(depth_clean, mask, intr, T_robot_camera)
    pts = pts[pts[:, 2] > support_z + margin] if len(pts) else pts
    if len(pts) < 15:
        return MethodResult('mask_depth_centroid', False, reason=f'{len(pts)} valid masked points')
    xy = pts[:, :2].mean(axis=0)
    (_, _), _, ang = cv2.minAreaRect(pts[:, :2].astype(np.float32))
    top = float(np.percentile(pts[:, 2], 95))
    return MethodResult('mask_depth_centroid', True, position=np.array([xy[0], xy[1], top - size / 2.0]),
                        yaw=wrap_yaw_quarter_turn(np.deg2rad(ang)), detail={'n_points': int(len(pts))})


def reliable_boundary_flags(mask: np.ndarray, depth_clean: np.ndarray, us: np.ndarray, vs: np.ndarray, z: np.ndarray,
                            other_masks: list | None = None, top_tol: float = 0.006, near_m: float = 0.01,
                            reach_px: int = 3) -> np.ndarray:
    """Per point: is it on the boundary of the top face, away from anything that could be hiding the true edge?

    A boundary pixel is NOT reliable when, within `reach_px`, there is a pixel outside the mask that is nearer
    to the camera by more than `near_m` (something in front), or a pixel of another object's mask.
    """
    h, w = mask.shape
    top_ref = float(np.percentile(z, 90))
    top_px = np.zeros((h, w), bool)
    top_px[vs[z > top_ref - top_tol], us[z > top_ref - top_tol]] = True
    k3 = np.ones((3, 3), np.uint8)
    boundary = top_px & ~cv2.erode(top_px.astype(np.uint8), k3).astype(bool)

    outside = np.where(mask, np.inf, np.where(np.isfinite(depth_clean), depth_clean, np.inf)).astype(np.float32)
    ksz = 2 * reach_px + 1
    neg = np.where(np.isfinite(outside), -outside, -1e9).astype(np.float32)  # max of -d is -(min d)
    nearest_outside = -cv2.dilate(neg, np.ones((ksz, ksz), np.uint8))
    nearest_outside = np.where(nearest_outside > 1e8, np.inf, nearest_outside)
    in_front = nearest_outside < (np.where(np.isfinite(depth_clean), depth_clean, np.inf) - near_m)
    blocked = in_front
    if other_masks:
        others = np.zeros((h, w), np.uint8)
        for m in other_masks:
            if m is not None:
                others |= m.astype(np.uint8)
        blocked = blocked | cv2.dilate(others, np.ones((ksz, ksz), np.uint8)).astype(bool)
    return (boundary & ~blocked)[vs, us]


def mask_pointcloud(mask: np.ndarray, depth_clean: np.ndarray, intr: CameraIntrinsics, T_robot_camera: np.ndarray,
                    size: float, cfg: PoseConfig, other_masks: list | None = None) -> MethodResult:
    pts, us, vs = masked_points(depth_clean, mask, intr, T_robot_camera)
    if len(pts) == 0:
        return MethodResult('mask_pointcloud', False, reason='no valid depth inside the mask')
    flags = reliable_boundary_flags(mask, depth_clean, us, vs, pts[:, 2], other_masks)
    est: PoseEstimate = estimate_cube_pose(pts, size, cfg, reliable_boundary=flags)
    est.flags.append(f'valid_depth_in_mask={region_valid_fraction(depth_clean, mask):.2f}')
    return MethodResult('mask_pointcloud', est.ok, position=est.position, yaw=est.yaw, reason=est.reason,
                        sigma_xy=est.sigma_xy if est.ok else None, sigma_yaw=est.sigma_yaw if est.ok else None,
                        detail={'pose': est})


def box_points_existing(det: Detection, depth_m: np.ndarray, intr: CameraIntrinsics, T_robot_camera: np.ndarray,
                        cfg: LocalizerConfig) -> MethodResult:
    r = localize_detection(det, depth_m, intr, T_robot_camera, cfg)
    return MethodResult('box_points_existing', r.ok, position=r.position, yaw=r.yaw, reason=r.reason)

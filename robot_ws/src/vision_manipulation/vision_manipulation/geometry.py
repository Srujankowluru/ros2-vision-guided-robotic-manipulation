"""Camera geometry and rigid-transform helpers (numpy only, no ROS imports).

Conventions
-----------
* Pixel coordinates (u, v): u to the right, v down, origin at the top-left pixel.
* Camera optical frame (REP-103): +Z forward, +X right, +Y down. Units: metres.
* Homogeneous transforms ``T_a_b`` map points expressed in frame ``b`` into frame ``a``.
* Quaternions are (x, y, z, w), the ROS ordering.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self):
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f'focal lengths must be positive, got fx={self.fx}, fy={self.fy}')
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f'image size must be positive, got {self.width}x{self.height}')

    @classmethod
    def from_k(cls, k, width: int, height: int) -> 'CameraIntrinsics':
        """Build from a row-major 3x3 K matrix (sensor_msgs/CameraInfo.k)."""
        k = np.asarray(k, dtype=float).reshape(3, 3)
        return cls(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2],
                   width=int(width), height=int(height))

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_rad: float) -> 'CameraIntrinsics':
        """Ideal pinhole with square pixels (how Gazebo computes its CameraInfo)."""
        fx = width / (2.0 * np.tan(hfov_rad / 2.0))
        return cls(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0, width=width, height=height)

    @property
    def k(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


def depth_to_metres(depth: np.ndarray, encoding: str) -> np.ndarray:
    """Convert a raw depth image to float32 metres; invalid pixels become NaN.

    Supports ``32FC1`` (metres, Gazebo / most ROS drivers) and ``16UC1``/``mono16``
    (millimetres, e.g. RealSense). Zero, negative and non-finite values are invalid.
    """
    enc = encoding.lower()
    if enc == '32fc1':
        out = depth.astype(np.float32, copy=True)
    elif enc in ('16uc1', 'mono16'):
        out = depth.astype(np.float32) * 0.001
    else:
        raise ValueError(f'unsupported depth encoding: {encoding!r}')
    out[~np.isfinite(out) | (out <= 0.0)] = np.nan
    return out


def deproject(u, v, z, intr: CameraIntrinsics) -> np.ndarray:
    """Pixel(s) + depth (metres along optical Z) -> (N, 3) points in the optical frame."""
    u = np.asarray(u, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    x = (u - intr.cx) * z / intr.fx
    y = (v - intr.cy) * z / intr.fy
    return np.stack([x, y, z], axis=1)


def project(points_cam, intr: CameraIntrinsics):
    """(N, 3) optical-frame points -> (N, 2) pixels and a mask of points in front of the camera."""
    p = np.atleast_2d(np.asarray(points_cam, dtype=float))
    in_front = p[:, 2] > 1e-6
    z = np.where(in_front, p[:, 2], np.nan)
    uv = np.stack([intr.fx * p[:, 0] / z + intr.cx, intr.fy * p[:, 1] / z + intr.cy], axis=1)
    return uv, in_front


def quaternion_to_matrix(q) -> np.ndarray:
    """(x, y, z, w) quaternion -> 3x3 rotation matrix. The quaternion is normalised."""
    x, y, z, w = np.asarray(q, dtype=float)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        raise ValueError('zero-norm quaternion')
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_matrix(translation, quaternion) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quaternion_to_matrix(quaternion)
    T[:3, 3] = np.asarray(translation, dtype=float)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def apply_transform(T: np.ndarray, points) -> np.ndarray:
    p = np.atleast_2d(np.asarray(points, dtype=float))
    return p @ T[:3, :3].T + T[:3, 3]


def yaw_to_quaternion(yaw: float):
    return (0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0)))


def top_down_quaternion(yaw: float):
    """Orientation whose +Z axis points straight down (-Z of the reference frame),
    rotated by ``yaw`` about the vertical: q = Rz(yaw) * Rx(pi). Returns (x, y, z, w)."""
    return (float(np.cos(yaw / 2.0)), float(np.sin(yaw / 2.0)), 0.0, 0.0)


def wrap_yaw_quarter_turn(yaw: float) -> float:
    """A cube looks the same every 90 deg; map yaw to [-pi/4, pi/4)."""
    return float((yaw + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0)


def box_corners(center, size, yaw: float = 0.0) -> np.ndarray:
    """8 corners of a box (size = (sx, sy, sz)) rotated by yaw about Z."""
    sx, sy, sz = np.asarray(size, dtype=float) / 2.0
    offsets = np.array([[dx, dy, dz] for dx in (-sx, sx) for dy in (-sy, sy) for dz in (-sz, sz)])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return offsets @ R.T + np.asarray(center, dtype=float)


def check_reachability(point, workspace_min, workspace_max, min_reach: float, max_reach: float):
    """Conservative reachability pre-check in the robot base frame.

    This only rejects obviously bad targets (outside the table workspace or
    outside the arm's annulus). Kinematic feasibility is confirmed later with
    MoveIt inverse kinematics. Returns (ok, reason).
    """
    p = np.asarray(point, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        return False, 'non-finite target'
    lo, hi = np.asarray(workspace_min, dtype=float), np.asarray(workspace_max, dtype=float)
    if np.any(p < lo) or np.any(p > hi):
        return False, f'outside workspace box {lo.tolist()}..{hi.tolist()}'
    r = float(np.hypot(p[0], p[1]))
    if r < min_reach:
        return False, f'too close to the base axis ({r:.3f} m < {min_reach} m)'
    if r > max_reach:
        return False, f'beyond reach ({r:.3f} m > {max_reach} m)'
    return True, 'ok'

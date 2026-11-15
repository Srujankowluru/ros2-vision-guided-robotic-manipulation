"""Synthetic RGB-D test scenes: exact ray-cast depth of a table plane and boxes.

Camera geometry matches the work cell (robot_description/urdf/ur5e_pick_place.urdf.xacro):
camera at world (1.20, 0, 1.55), rpy (0, 0.82, pi); robot base at world (0, 0, 0.75).
Everything here is expressed in the robot base frame (table top at z = 0).
"""
import numpy as np

from vision_manipulation.geometry import CameraIntrinsics


def rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def workcell_camera():
    """(intrinsics, T_base_camera_optical) for the simulated work-cell camera."""
    intr = CameraIntrinsics.from_fov(640, 480, 1.047)
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(0.0, 0.82, np.pi) @ rpy_matrix(-np.pi / 2, 0.0, -np.pi / 2)
    T[:3, 3] = [1.20, 0.0, 1.55 - 0.75]
    return intr, T


def render_depth(intr, T_base_cam, boxes=(), table_z=0.0):
    """Ray-cast depth (metres along optical Z). boxes: iterable of (center, size, yaw)."""
    us, vs = np.meshgrid(np.arange(intr.width) + 0.0, np.arange(intr.height) + 0.0)
    d_cam = np.stack([(us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, np.ones_like(us)], -1)
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    d = d_cam @ R.T                                     # ray direction in base frame, z_cam = 1
    t_best = np.full(us.shape, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_plane = (table_z - o[2]) / d[..., 2]
    t_best = np.where(t_plane > 0, t_plane, t_best)
    for center, size, yaw in boxes:
        c, s = np.cos(-yaw), np.sin(-yaw)
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # base -> box frame
        ob = Rb @ (o - np.asarray(center))
        db = d @ Rb.T
        half = np.asarray(size) / 2.0
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (-half - ob) / db, (half - ob) / db
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= tmin) & (tmax > 0)
        t_best = np.where(hit & (tmin < t_best), tmin, t_best)
    depth = t_best.astype(np.float32)     # t is the optical-Z depth because d_cam has z = 1
    depth[~np.isfinite(depth)] = np.nan
    return depth


def box_pixel_bbox(intr, T_base_cam, center, size, yaw=0.0):
    """Tight 2D box of a 3D box's projected corners (what an ideal detector would output)."""
    from vision_manipulation.geometry import apply_transform, box_corners, invert_transform, project
    uv, _ = project(apply_transform(invert_transform(T_base_cam), box_corners(center, size, yaw)), intr)
    (x1, y1), (x2, y2) = uv.min(0), uv.max(0)
    return float(x1), float(y1), float(x2), float(y2)

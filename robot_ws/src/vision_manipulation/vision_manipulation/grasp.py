"""Top-down grasp candidates for a cube, ranked by a hand-written score (numpy only).

THIS IS A HEURISTIC, NOT A LEARNED OR VALIDATED GRASP PLANNER. It enumerates a few parallel-jaw top-down grasps
around the estimated pose and ranks them with terms a person can read. It does not model friction, contact or
object dynamics, and it has not been run on a physical gripper; in the Gazebo cell the grasp is additionally held
by a DetachableJoint, so a good rank there is not evidence of a physically reliable grasp.

Gripper (robot_description/urdf/simple_gripper.xacro): parallel jaws closing along tool Y, 0.10 m between the pads
when open, pads 0.02 m wide and 0.01 m thick, fingers 0.06 m long. The existing manipulation controller turns
`yaw` into the tool orientation with `top_down_quaternion(yaw)`, so a candidate's `tool_yaw` is exactly the value
the planner expects. A cube is symmetric under 90 deg and the gripper under 180 deg, hence two jaw directions
(`tool_yaw` = object yaw and object yaw + 90 deg) times a few offsets along the jaw-parallel axis.

Terms (each in [0, 1]) and weights are in `GraspConfig`. A candidate is INVALID (not just low) when:
  * the jaw opening minus the cube leaves no margin after the position uncertainty (2 sigma),
  * any neighbouring point lies inside an inflated finger footprint,
  * the target is outside the arm's reach annulus.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GripperSpec:
    open_width_m: float = 0.10
    pad_width_m: float = 0.02
    pad_thickness_m: float = 0.01
    finger_length_m: float = 0.06


@dataclass
class GraspConfig:
    gripper: GripperSpec = field(default_factory=GripperSpec)
    grasp_height_offset_m: float = 0.005      # TCP above the object centre, as pick_place.yaml
    parallel_offsets_m: tuple = (0.0, -0.01, 0.01)
    min_reach_m: float = 0.20
    max_reach_m: float = 0.80
    clearance_full_m: float = 0.02            # neighbour clearance that scores 1
    sigma_margin: float = 2.0                 # uncertainty is inflated by this many sigma before checks
    weights: dict = field(default_factory=lambda: {'width': 0.30, 'collision': 0.30, 'orientation': 0.20,
                                                   'wrist': 0.10, 'reach': 0.10})


@dataclass
class GraspCandidate:
    tool_yaw: float                 # value to hand to top_down_quaternion
    tcp: np.ndarray                 # grasp point in the base frame
    offset_m: float
    valid: bool
    reason: str
    score: float
    terms: dict

    def to_dict(self):
        return {'tool_yaw': float(self.tool_yaw), 'tcp': [float(v) for v in self.tcp], 'offset_m': self.offset_m,
                'valid': self.valid, 'reason': self.reason, 'score': float(self.score),
                'terms': {k: float(v) for k, v in self.terms.items()}}


def _wrap_pm_half_pi(a: float) -> float:
    return float((a + np.pi / 2) % np.pi - np.pi / 2)


def _clearance_to_pads(neigh_xy: np.ndarray, tcp_xy: np.ndarray, tool_yaw: float, cfg: GraspConfig, inflate: float) -> float:
    """Smallest distance from neighbour points to either finger pad footprint (negative = inside a pad)."""
    g = cfg.gripper
    if len(neigh_xy) == 0:
        return np.inf
    c, s = np.cos(tool_yaw), np.sin(tool_yaw)
    # tool frame: X along (c, s), Y (jaw-closing axis) along (-s, c)
    rel = neigh_xy - tcp_xy
    x = rel @ np.array([c, s])
    y = rel @ np.array([-s, c])
    best = np.inf
    for sign in (-1.0, 1.0):
        y0 = sign * (g.open_width_m / 2.0 + g.pad_thickness_m / 2.0)
        dx = np.abs(x) - (g.pad_width_m / 2.0 + inflate)
        dy = np.abs(y - y0) - (g.pad_thickness_m / 2.0 + inflate)
        outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        best = min(best, float((outside + inside).min()))
    return best


def generate_grasps(position, yaw: float, size: float, sigma_xy: float, sigma_yaw: float,
                    neighbour_points: np.ndarray | None, cfg: GraspConfig | None = None) -> list[GraspCandidate]:
    """All candidates, best first (valid ones before invalid ones)."""
    cfg = cfg or GraspConfig()
    g = cfg.gripper
    position = np.asarray(position, float)
    inflate = cfg.sigma_margin * (sigma_xy if np.isfinite(sigma_xy) else 0.05)
    tcp_z = position[2] + cfg.grasp_height_offset_m
    neigh = np.empty((0, 2))
    if neighbour_points is not None and len(neighbour_points):
        nb = np.asarray(neighbour_points, float)
        # only points at finger height matter; the fingers reach from just above the table up to the TCP
        neigh = nb[(nb[:, 2] > 0.005) & (nb[:, 2] < tcp_z + 0.01)][:, :2]
    reach = float(np.hypot(position[0], position[1]))
    out = []
    for k in (0, 1):
        tool_yaw = _wrap_pm_half_pi(yaw + k * np.pi / 2)
        axis = np.array([np.cos(tool_yaw), np.sin(tool_yaw)])  # direction parallel to the pads (tool X)
        for off in cfg.parallel_offsets_m:
            tcp = np.array([position[0] + off * axis[0], position[1] + off * axis[1], tcp_z])
            slack = (g.open_width_m - size) / 2.0 - inflate
            clr = _clearance_to_pads(neigh, tcp[:2], tool_yaw, cfg, inflate)
            terms = {
                'width': float(np.clip(slack / ((g.open_width_m - size) / 2.0), 0.0, 1.0)),
                'collision': 1.0 if np.isinf(clr) else float(np.clip(clr / cfg.clearance_full_m, 0.0, 1.0)),
                'orientation': float(np.clip(1.0 - cfg.sigma_margin * sigma_yaw / (np.pi / 12), 0.0, 1.0)),
                'wrist': float(1.0 - 0.5 * abs(tool_yaw) / (np.pi / 2)),
                'reach': float(np.clip(1.0 - abs(reach - 0.5 * (cfg.min_reach_m + cfg.max_reach_m))
                                       / (0.5 * (cfg.max_reach_m - cfg.min_reach_m)), 0.0, 1.0)),
            }
            reason, valid = 'ok', True
            if slack <= 0.0:
                valid, reason = False, 'jaw margin consumed by position uncertainty'
            elif clr < 0.0:
                valid, reason = False, 'finger pad would overlap a neighbouring object'
            elif not cfg.min_reach_m <= reach <= cfg.max_reach_m:
                valid, reason = False, 'outside the reach annulus'
            score = sum(cfg.weights[n] * terms[n] for n in cfg.weights)
            out.append(GraspCandidate(tool_yaw, tcp, off, valid, reason, score if valid else 0.0, terms))
    out.sort(key=lambda c: (not c.valid, -c.score))
    return out

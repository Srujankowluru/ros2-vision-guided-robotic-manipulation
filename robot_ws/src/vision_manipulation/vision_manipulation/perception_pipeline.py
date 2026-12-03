"""Detection -> mask -> clean depth -> point-cloud pose with uncertainty -> grasp candidates -> decision (no ROS).

    pipe = PerceptionPipeline(intr, T_robot_camera, PipelineConfig(object_sizes_m={'red_cube': 0.05, ...}))
    result = pipe.process(depth_m, detections, rgb=None, provider=..., instruction='pick the red cube')
    result.selection.action        # 'grasp' | 'reobserve' | 'abort'
    result.selection.pose          # the pose to hand to the existing planner (position + tool yaw)

Per object the decision is one of:
    accept     the pose is good enough to act on: uncertainty small relative to the gripper's jaw slack,
               enough of the top face seen, flat on the table, a valid grasp candidate exists
    reobserve  the estimate is uncertain (a hidden edge, much missing depth, large sigma): look again or move the
               occluder first. With a fixed camera this means "wait for a fresh frame or choose another object"
    reject     the estimate cannot be used (no mask, no points, tilted, out of reach, no valid grasp)

The thresholds are in `PipelineConfig` and were set by hand, then checked on synthetic scenes
(`scripts/evaluate_perception.py`): they are a safety margin against that jaw slack, not a calibrated risk model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .depth_filter import DepthFilterConfig, clean_depth, region_valid_fraction
from .detection import Detection
from .geometry import CameraIntrinsics, check_reachability
from .grasp import GraspCandidate, GraspConfig, generate_grasps
from .localization_methods import MethodResult, mask_pointcloud
from .pointcloud import PoseConfig, masked_points
from .segmentation import DepthTableMask, MaskProvider, mask_quality
from .task_relevance import Candidate, rank_candidates

ACCEPT, REOBSERVE, REJECT = 'accept', 'reobserve', 'reject'


@dataclass
class PipelineConfig:
    object_sizes_m: dict = field(default_factory=lambda: {'red_cube': 0.05, 'green_cube': 0.05, 'blue_cube': 0.05})
    depth: DepthFilterConfig = field(default_factory=DepthFilterConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    min_confidence: float = 0.5
    accept_sigma_xy_m: float = 0.008         # 2 sigma = 16 mm, inside the 25 mm per-side jaw slack
    max_tilt_deg: float = 12.0
    min_visible_fraction: float = 0.35
    min_valid_depth_fraction: float = 0.5
    workspace_min: tuple = (0.20, -0.55, -0.02)
    workspace_max: tuple = (0.85, 0.55, 0.30)


@dataclass
class ObjectReport:
    label: str
    detection: Detection
    decision: str
    reasons: list
    method: MethodResult | None = None
    mask_quality: dict | None = None
    valid_depth_fraction: float = 0.0
    grasps: list = field(default_factory=list)
    relevance: float | None = None

    @property
    def best_grasp(self) -> GraspCandidate | None:
        return next((g for g in self.grasps if g.valid), None)

    def to_dict(self):
        pose = self.method.detail.get('pose') if self.method else None
        return {
            'label': self.label, 'decision': self.decision, 'reasons': self.reasons,
            'valid_depth_fraction': self.valid_depth_fraction, 'mask': self.mask_quality,
            'relevance': self.relevance,
            'pose': None if pose is None or not pose.ok else pose.to_dict(),
            'grasps': [g.to_dict() for g in self.grasps[:3]],
        }


@dataclass
class Selection:
    action: str                 # 'grasp' | 'reobserve' | 'abort'
    index: int | None
    reason: str
    position: np.ndarray | None = None
    tool_yaw: float | None = None


@dataclass
class PipelineResult:
    objects: list
    selection: Selection
    depth_stats: dict


@dataclass
class GateResult:
    source: str | None              # 'pointcloud' | 'baseline_fallback' | None (refused)
    position: np.ndarray | None = None
    yaw: float | None = None
    status: str = 'ok'              # refusal reason when source is None
    disagreement_xy_m: float | None = None


def gate(rep: ObjectReport | None, baseline, verify: bool = True, max_disagreement_m: float = 0.015,
         fallback: bool = True) -> GateResult:
    """What may be handed to the planner for one detection, given the pipeline's report and the baseline estimate.

    `baseline` is a localization.LocalizationResult for the same detection (`ok`, `position`, `yaw`, `status`, `reason`).
      * ACCEPT and the baseline agrees within max_disagreement_m (horizontal) -> the point-cloud pose and grasp yaw;
      * ACCEPT but they disagree, or the baseline has no pose to compare     -> refused (VERIFY_FAILED);
      * the pipeline produced NO pose (rep None, no mask, too few points) and `fallback` -> the baseline pose;
      * the pipeline produced a pose and refused it (reobserve, tilt, reach, no grasp) -> refused, no fallback: the
        refusal is about the scene, and the baseline would ignore exactly the evidence that caused it."""
    has_pose = rep is not None and rep.method is not None and rep.method.ok
    if rep is not None and rep.decision == ACCEPT:
        pose, grasp = rep.method.detail['pose'], rep.best_grasp
        dis = float(np.hypot(*(pose.position - baseline.position)[:2])) if baseline.ok else None
        if not verify or (dis is not None and dis <= max_disagreement_m):
            return GateResult('pointcloud', pose.position, grasp.tool_yaw, disagreement_xy_m=dis)
        if dis is None:
            return GateResult(None, status=f'VERIFY_FAILED: baseline cannot check the pose ({baseline.status}: {baseline.reason})')
        return GateResult(None, status=f'VERIFY_FAILED: estimators disagree by {dis * 1000:.1f} mm '
                                       f'(limit {max_disagreement_m * 1000:.0f} mm)', disagreement_xy_m=dis)
    if not has_pose and fallback and baseline.ok:
        return GateResult('baseline_fallback', baseline.position, baseline.yaw,
                          status='; '.join(rep.reasons) if rep is not None else 'point-cloud pipeline unavailable')
    if rep is not None:
        return GateResult(None, status=f"{rep.decision.upper()}: {'; '.join(rep.reasons)}")
    return GateResult(None, status=f'{baseline.status}: {baseline.reason}')


class PerceptionPipeline:
    def __init__(self, intr: CameraIntrinsics, T_robot_camera: np.ndarray, cfg: PipelineConfig | None = None):
        self.intr, self.T, self.cfg = intr, T_robot_camera, cfg or PipelineConfig()

    def process(self, depth_m: np.ndarray, detections: list[Detection], rgb: np.ndarray | None = None,
                provider: MaskProvider | None = None, instruction: str | None = None,
                place_zone=(0.45, 0.30, 0.0)) -> PipelineResult:
        cfg = self.cfg
        depth, stats = clean_depth(depth_m, cfg.depth)
        provider = provider or DepthTableMask(self.intr, self.T, cfg.pose.support_z, cfg.pose.support_margin_m)
        masks = provider.masks(rgb, depth, detections)
        reports = [self._one(det, mask, depth, [m for j, m in enumerate(masks) if j != i])
                   for i, (det, mask) in enumerate(zip(detections, masks))]
        # neighbour clouds for the collision check: the other objects' valid masked points
        clouds = [masked_points(depth, m, self.intr, self.T)[0] if m is not None else np.empty((0, 3)) for m in masks]
        for i, rep in enumerate(reports):
            if rep.decision == REJECT or rep.method is None or not rep.method.ok:
                continue
            pose = rep.method.detail['pose']
            neigh = np.concatenate([c for j, c in enumerate(clouds) if j != i and len(c)] or [np.empty((0, 3))])
            size = cfg.object_sizes_m[rep.label]
            rep.grasps = generate_grasps(pose.position, pose.yaw, size, pose.sigma_xy, pose.sigma_yaw, neigh, cfg.grasp)
            if rep.best_grasp is None:
                rep.decision = REJECT
                rep.reasons.append('no valid grasp candidate: ' + (rep.grasps[0].reason if rep.grasps else 'none generated'))
        selection = self._select(reports, instruction, place_zone)
        return PipelineResult(reports, selection, stats.to_dict())

    def _one(self, det: Detection, mask, depth, others) -> ObjectReport:
        cfg = self.cfg
        rep = ObjectReport(det.label, det, REJECT, [])
        if det.confidence < cfg.min_confidence:
            rep.reasons.append(f'detector confidence {det.confidence:.2f} < {cfg.min_confidence}')
            return rep
        size = cfg.object_sizes_m.get(det.label)
        if size is None:
            rep.reasons.append(f'no known size for {det.label!r}')
            return rep
        if mask is None or not mask.any():
            rep.reasons.append('no mask for this detection')
            return rep
        rep.mask_quality = mask_quality(mask, others, depth)
        rep.valid_depth_fraction = region_valid_fraction(depth, mask)
        res = mask_pointcloud(mask, depth, self.intr, self.T, size, cfg.pose, others)
        rep.method = res
        if not res.ok:
            rep.reasons.append(res.reason)
            return rep
        pose = res.detail['pose']
        ok, why = check_reachability(pose.position, cfg.workspace_min, cfg.workspace_max,
                                     cfg.grasp.min_reach_m, cfg.grasp.max_reach_m)
        if not ok:
            rep.reasons.append(f'unreachable: {why}')
            return rep
        if pose.tilt_deg > cfg.max_tilt_deg:
            rep.reasons.append(f'top face tilted {pose.tilt_deg:.0f} deg (limit {cfg.max_tilt_deg}); not lying flat')
            return rep
        reobs = []
        if rep.valid_depth_fraction < cfg.min_valid_depth_fraction:
            reobs.append(f'only {rep.valid_depth_fraction:.0%} of the mask has valid depth')
        if pose.visible_fraction < cfg.min_visible_fraction:
            reobs.append(f'top face {pose.visible_fraction:.0%} visible (need {cfg.min_visible_fraction:.0%})')
        if 'top_height_differs_from_flat_cube' in pose.flags:
            reobs.append('top height does not match a cube lying on the table: the mask probably includes another object')
        if 'oversize_extent' in pose.flags:
            reobs.append('top face is larger than the cube: another object is probably merged into the mask')
        if 'ambiguous_axis' in pose.flags:
            reobs.append('an edge that fixes the position along one axis is hidden')
        if pose.sigma_xy > cfg.accept_sigma_xy_m:
            reobs.append(f'position sigma {pose.sigma_xy * 1000:.1f} mm > {cfg.accept_sigma_xy_m * 1000:.1f} mm')
        if reobs:
            rep.decision, rep.reasons = REOBSERVE, reobs
        else:
            rep.decision, rep.reasons = ACCEPT, ['uncertainty within the jaw margin']
        return rep

    def _select(self, reports: list[ObjectReport], instruction, place_zone) -> Selection:
        usable = [i for i, r in enumerate(reports) if r.decision == ACCEPT]
        located = [i for i, r in enumerate(reports) if r.method is not None and r.method.ok and r.decision != REJECT]
        if instruction:
            cands = [Candidate(r.label, r.method.position, r.method.detail['pose'].visible_fraction,
                               r.method.sigma_xy or 0.0) if r.method and r.method.ok else Candidate(r.label, np.zeros(3), 0.0)
                     for r in reports]
            ranked, parsed = rank_candidates(instruction, cands, place_zone)
            if not parsed['understood']:
                return Selection('abort', None, f'instruction not understood: {instruction!r}')
            order = [x.index for x in ranked if x.score > 0]
            for x in ranked:
                reports[x.index].relevance = x.score
        else:
            order = sorted(range(len(reports)), key=lambda i: (reports[i].method.sigma_xy if reports[i].method and reports[i].method.ok else 1e9))
        if not order:
            return Selection('abort', None, 'no detected object matches the instruction')
        for i in order:
            if i in usable:
                g = reports[i].best_grasp
                # The controller adds grasp_height_offset_m itself, so hand it the object-centre height.
                centre = np.array([g.tcp[0], g.tcp[1], g.tcp[2] - self.cfg.grasp.grasp_height_offset_m])
                return Selection('grasp', i, f'{reports[i].label}: {reports[i].reasons[0]}', centre, g.tool_yaw)
        if any(i in located for i in order):
            top = next(i for i in order if i in located)
            return Selection('reobserve', top, f'best match {reports[top].label}: ' + '; '.join(reports[top].reasons))
        return Selection('abort', order[0], f'{reports[order[0]].label}: ' + '; '.join(reports[order[0]].reasons))

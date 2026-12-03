"""Scene sampling, method runners and metrics for the localization comparison (numpy only, no ROS, no Gazebo).

Everything measured here is on synthetic ray-cast scenes (`synthetic_scene.py`) with an assumed sensor-noise model.
It compares estimators against each other under controlled noise and occlusion; it does not measure a real camera
or Gazebo. See `scripts/evaluate_perception.py` for the run and `docs/perception_upgrade.md` for how to read it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .depth_filter import clean_depth
from .geometry import CameraIntrinsics
from .localization import LocalizerConfig
from .localization_methods import (MethodResult, box_centre_depth, box_points_existing, mask_depth_centroid,
                                   mask_pointcloud)
from .perception_pipeline import ACCEPT, PerceptionPipeline, PipelineConfig
from .pointcloud import PoseConfig
from .segmentation import DepthTableMask, GroundTruthMask
from .synthetic_scene import Frame, SceneObject, SensorNoise, mask_bbox, perturb_mask

SIZE = 0.05
NOISE_LEVELS = {
    # The ideal level is what the Gazebo camera gives.
    'ideal': SensorNoise(),
    # Assumed, not measured: about 3 mm std at 1.1 m, 2 % holes, some flying pixels at depth edges.
    'moderate': SensorNoise(sigma0_m=0.001, sigma_per_m2=0.002, hole_fraction=0.02, flying_prob=0.3),
    # Assumed, not measured: about 8 mm std at 1.1 m, 8 % holes, many flying pixels.
    'heavy': SensorNoise(sigma0_m=0.002, sigma_per_m2=0.005, hole_fraction=0.08, flying_prob=0.6),
}
METHODS = ('A_box_centre_depth', 'B_mask_depth_gtmask', 'C_mask_pointcloud_gtmask',
           'B_mask_depth_heuristic', 'C_mask_pointcloud_heuristic', 'D_box_points_existing')
OCCLUSION_BUCKETS = ('none', 'light', 'heavy')


@dataclass
class Scene:
    objects: list            # objects[0] is the target
    seed: int


def sample_scene(rng: np.random.Generator, seed: int, p_occluder: float = 0.6) -> Scene:
    """Target cube on the table, maybe a tall occluder toward the camera (+x), and 1-2 distractor cubes."""
    tx, ty = rng.uniform(0.42, 0.70), rng.uniform(-0.28, 0.28)
    target = SceneObject('red_cube', (tx, ty, SIZE / 2), SIZE, float(rng.uniform(-np.pi / 4, np.pi / 4)))
    objs = [target]
    if rng.random() < p_occluder:
        h = float(rng.uniform(0.05, 0.14))
        dist = float(rng.uniform(0.05, 0.17))
        lat = float(rng.uniform(-0.06, 0.06))
        objs.append(SceneObject('green_cube', (tx + dist, ty + lat, h / 2), SIZE, float(rng.uniform(-0.6, 0.6)), h))
    for _ in range(int(rng.integers(1, 3))):
        for _try in range(20):
            c = (rng.uniform(0.40, 0.72), rng.uniform(-0.32, 0.32))
            if all(np.hypot(c[0] - o.center[0], c[1] - o.center[1]) > 0.14 for o in objs):
                objs.append(SceneObject('blue_cube', (c[0], c[1], SIZE / 2), SIZE, float(rng.uniform(-0.7, 0.7))))
                break
    return Scene(objs, seed)


def occlusion_bucket(visible_fraction: float) -> str:
    return 'none' if visible_fraction >= 0.95 else 'light' if visible_fraction >= 0.60 else 'heavy'


def yaw_error_deg(est: float, truth: float) -> float:
    d = (est - truth + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(abs(np.degrees(d)))


def run_methods(frame: Frame, intr: CameraIntrinsics, T: np.ndarray, rng: np.random.Generator,
                boundary_px: float = 1.0, box_jitter_px: float = 1.5) -> dict[str, MethodResult]:
    """All estimators on the same frame for target 0. GT-derived masks are perturbed to stand in for a segmenter."""
    depth, _ = clean_depth(frame.depth)
    truth_mask = frame.mask(0)
    if not truth_mask.any():
        return {m: MethodResult(m, False, reason='target fully hidden') for m in METHODS}
    mask = perturb_mask(truth_mask, rng, boundary_px=boundary_px)
    if not mask.any():
        mask = truth_mask
    others = [perturb_mask(frame.mask(j), rng, boundary_px=boundary_px) for j in range(1, len(frame.objects))]
    det = mask_bbox(mask, 'red_cube', 0.95, jitter_px=box_jitter_px, rng=rng)
    heur = DepthTableMask(intr, T).masks(None, depth, [det])[0]
    heur_others = DepthTableMask(intr, T).masks(None, depth, [mask_bbox(frame.mask(j), 'x') for j in range(1, len(frame.objects))
                                                              if frame.mask(j).any()]) if len(frame.objects) > 1 else []
    pcfg = PoseConfig()
    out = {
        'A_box_centre_depth': box_centre_depth(det, depth, intr, T),
        'B_mask_depth_gtmask': mask_depth_centroid(mask, depth, intr, T, SIZE),
        'C_mask_pointcloud_gtmask': mask_pointcloud(mask, depth, intr, T, SIZE, pcfg, others),
        'D_box_points_existing': box_points_existing(det, depth, intr, T, LocalizerConfig(object_sizes_m={'red_cube': SIZE})),
    }
    for name, fn in (('B_mask_depth_heuristic', lambda m: mask_depth_centroid(m, depth, intr, T, SIZE)),
                     ('C_mask_pointcloud_heuristic', lambda m: mask_pointcloud(m, depth, intr, T, SIZE, pcfg, heur_others))):
        out[name] = fn(heur) if heur is not None else MethodResult(name, False, reason='heuristic mask failed')
    return out


def errors(res: MethodResult, truth: SceneObject) -> dict | None:
    if not res.ok or res.position is None:
        return None
    d = np.asarray(res.position) - np.asarray(truth.center)
    return {'pos_mm': float(np.linalg.norm(d) * 1000), 'xy_mm': float(np.linalg.norm(d[:2]) * 1000),
            'z_mm': float(abs(d[2]) * 1000), 'yaw_deg': yaw_error_deg(res.yaw, truth.yaw)}


def pipeline_decision(frame: Frame, intr, T, rng, boundary_px: float = 1.0, masks_from: str = 'gt') -> dict:
    """Run the full pipeline on target 0. masks_from='gt': perturbed ground-truth masks for every object;
    'heuristic': the pipeline's own DepthTableMask on boxes derived from those masks."""
    n = len(frame.objects)
    masks = [perturb_mask(frame.mask(j), rng, boundary_px=boundary_px) if frame.mask(j).any() else None for j in range(n)]
    dets = [mask_bbox(m, o.label, 0.95, 1.5, rng) if m is not None else None for m, o in zip(masks, frame.objects)]
    keep = [j for j in range(n) if dets[j] is not None]
    if 0 not in keep:
        return {'decision': 'reject', 'reason': 'target not visible'}
    pipe = PerceptionPipeline(intr, T, PipelineConfig())
    provider = GroundTruthMask([masks[j] for j in keep]) if masks_from == 'gt' else None
    res = pipe.process(frame.depth, [dets[j] for j in keep], provider=provider)
    rep = res.objects[keep.index(0)]
    out = {'decision': rep.decision, 'reasons': rep.reasons}
    if rep.method is not None and rep.method.ok:
        out['result'] = rep.method
        g = rep.best_grasp
        out['grasp_tool_yaw'] = None if g is None else g.tool_yaw
    return out


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0, stat=np.mean) -> tuple[float, float]:
    v = np.asarray(values, float)
    if len(v) == 0:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    s = np.sort(stat(v[idx], axis=1))
    return float(s[int(0.025 * n_boot)]), float(s[int(0.975 * n_boot) - 1])


def summarize_errors(rows: list[dict | None], total: int) -> dict:
    """rows: per-scene error dicts (None where the method returned no pose)."""
    ok = [r for r in rows if r is not None]
    if not ok:
        return {'n_scenes': total, 'n_with_pose': 0}
    xy = np.array([r['xy_mm'] for r in ok])
    pos = np.array([r['pos_mm'] for r in ok])
    yaw = np.array([r['yaw_deg'] for r in ok])
    return {
        'n_scenes': total, 'n_with_pose': len(ok), 'pose_rate': len(ok) / total,
        'pos_mm_mean': float(pos.mean()), 'pos_mm_mean_ci95': bootstrap_ci(pos),
        'pos_mm_median': float(np.median(pos)), 'pos_mm_p95': float(np.percentile(pos, 95)),
        'xy_mm_median': float(np.median(xy)),
        'within_10mm_xy': float((xy < 10).mean()), 'within_10mm_xy_of_all_scenes': float((xy < 10).sum() / total),
        'yaw_deg_median': float(np.median(yaw)), 'yaw_deg_p95': float(np.percentile(yaw, 95)),
    }


def is_accepted(decision: dict) -> bool:
    return decision.get('decision') == ACCEPT

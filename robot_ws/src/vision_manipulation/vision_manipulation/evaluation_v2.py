"""Benchmark v2: learned masks next to oracle and rule-based masks, with scene kinds (numpy + optional ultralytics).

Adds to the v1 benchmark (`evaluation.py`, which is left unchanged):
  * scene kinds: isolated, occluded (tall box toward the camera), touching (a cube flush against the target);
  * photometric variation of the rendered RGB (colour, lighting, noise, blur) so a learned segmenter has something to learn;
  * a YOLO-segmentation mask source (fine-tuned on these renders, or the COCO-pretrained model zero-shot);
  * per-scene records with mask IoU/Dice, pose error, uncertainty and the pipeline's accept/reobserve/reject decision.

SYNTHETIC ONLY. The RGB is a simple shaded render, the depth noise is assumed, and the segmenter is trained and
tested on the same generator (disjoint seeds), so its scores are in-domain. They say how perception errors
propagate into the 3D estimate; they do not say how the segmenter does on real images (see evaluate_real_ocid.py).
"""
from __future__ import annotations

import colorsys

import cv2
import numpy as np

from .depth_filter import clean_depth
from .evaluation import SIZE, errors, occlusion_bucket
from .localization import LocalizerConfig
from .localization_methods import box_centre_depth, box_points_existing, mask_depth_centroid
from .perception_pipeline import PerceptionPipeline, PipelineConfig
from .segmentation import DepthTableMask, GroundTruthMask
from .synthetic_scene import Frame, SceneObject, mask_bbox, perturb_mask, render

KINDS = ('isolated', 'occluded', 'touching')
PHOTOMETRIC = ('std', 'shift')


def _colour(rng, muted=False):
    h, s, v = rng.random(), rng.uniform(0.15, 0.4) if muted else rng.uniform(0.55, 1.0), rng.uniform(0.35, 0.9) if muted else rng.uniform(0.55, 1.0)
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, s, v))


def sample_scene_v2(rng: np.random.Generator, kind: str) -> list[SceneObject]:
    """objects[0] is the target. Labels are unique per object so each gets its own colour."""
    tx, ty = rng.uniform(0.42, 0.68), rng.uniform(-0.26, 0.26)
    tyaw = float(rng.uniform(-np.pi / 4, np.pi / 4))
    objs = [SceneObject('obj0', (tx, ty, SIZE / 2), SIZE, tyaw)]

    def free(c, d=0.14):
        return all(np.hypot(c[0] - o.center[0], c[1] - o.center[1]) > d for o in objs)

    if kind == 'occluded':
        h, dist, lat = float(rng.uniform(0.05, 0.14)), float(rng.uniform(0.05, 0.14)), float(rng.uniform(-0.05, 0.05))
        objs.append(SceneObject('obj1', (tx + dist, ty + lat, h / 2), SIZE, float(rng.uniform(-0.6, 0.6)), h))
    elif kind == 'touching':
        # flush neighbour along one of the target's own axes; a gap of 0-3 mm and a few degrees of yaw offset
        k = int(rng.integers(0, 4))
        ang = tyaw + k * np.pi / 2
        gap = float(rng.uniform(0.0, 0.003))
        c = (tx + (SIZE + gap) * np.cos(ang), ty + (SIZE + gap) * np.sin(ang))
        objs.append(SceneObject('obj1', (c[0], c[1], SIZE / 2), SIZE, tyaw + float(rng.normal(0, 0.05))))
    n_extra = int(rng.integers(0, 2)) if kind != 'isolated' else int(rng.integers(1, 3))
    for _ in range(n_extra):
        for _try in range(20):
            c = (rng.uniform(0.40, 0.72), rng.uniform(-0.32, 0.32))
            if free(c):
                objs.append(SceneObject(f'obj{len(objs)}', (c[0], c[1], SIZE / 2), SIZE, float(rng.uniform(-0.7, 0.7))))
                break
    return objs


def render_scene(intr, T, objects, noise, rng, photometric: str = 'std') -> Frame:
    """Render with random colours, then apply photometric variation to the RGB ('shift' = stronger, unseen colour range)."""
    table = _colour(rng, muted=True) if photometric == 'std' else tuple(int(v) for v in rng.integers(20, 120, 3))
    cols = {}
    for o in objects:   # a cube colour at least 70 (RGB distance) from the table, so the cube is visible in the image
        for _ in range(50):
            c = _colour(rng)
            if np.linalg.norm(np.subtract(c, table)) > 70:
                break
        cols[o.label] = c
    fr = render(intr, T, objects, noise=noise, rng=rng, colours=cols, table_rgb=table)
    fr.rgb = photometric_jitter(fr.rgb, rng, photometric)
    return fr


def photometric_jitter(rgb: np.ndarray, rng: np.random.Generator, level: str = 'std') -> np.ndarray:
    strong = level == 'shift'
    h, w = rgb.shape[:2]
    img = rgb.astype(np.float32)
    gain = rng.uniform(0.5, 1.5) if strong else rng.uniform(0.8, 1.2)
    grad_amp = 0.4 if strong else 0.15
    gx, gy = rng.uniform(-1, 1, 2)
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    img = img * gain * (1.0 + grad_amp * (gx * xx + gy * yy))[..., None]
    if rng.random() < (1.0 if strong else 0.5):
        sig = 1.5 if strong else 0.8
        img = cv2.GaussianBlur(img, (0, 0), sig)
    sigma = 14.0 if strong else rng.uniform(0.0, 6.0)
    img = img + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def iou_dice(pred: np.ndarray | None, truth: np.ndarray) -> tuple[float, float]:
    if pred is None:
        return 0.0, 0.0
    inter = float((pred & truth).sum())
    a, b = float(pred.sum()), float(truth.sum())
    return inter / max(a + b - inter, 1.0), 2 * inter / max(a + b, 1.0)


def _record(rep, truth_obj, mask, truth_mask):
    iou, dice = iou_dice(mask, truth_mask)
    r = {'decision': rep.decision, 'reasons': rep.reasons if rep.decision != 'accept' else [],
         'mask_iou': iou, 'mask_dice': dice, 'pose': False}
    m = rep.method
    if m is not None and m.ok and m.position is not None:
        e = errors(m, truth_obj)
        r.update(pose=True, **e, sigma_xy_mm=None if m.sigma_xy is None else m.sigma_xy * 1000,
                 sigma_yaw_deg=None if m.sigma_yaw is None else float(np.degrees(m.sigma_yaw)))
    return r


def _missed(reason):
    return {'decision': 'reject', 'reasons': [reason], 'mask_iou': 0.0, 'mask_dice': 0.0, 'pose': False}


def evaluate_scene(frame: Frame, intr, T, rng: np.random.Generator, yolo: dict | None = None,
                   boundary_px: float = 1.0, box_jitter_px: float = 1.5, detector=None) -> dict:
    """One scene, target = objects[0]. Returns one record per mask source plus the box-based methods.

    Sources: 'gt' (ground-truth masks with a perturbed boundary), 'rule' (the pipeline's own depth/table rule on boxes
    from those masks), and each entry of `yolo` ({name: YoloSegMask}) which uses the model's own boxes and masks.
    Target association for the learned sources is by mask IoU with the true visible mask (an evaluation-side choice,
    identical for every source); a target with no overlapping prediction is a miss and counts as rejected.
    With a `detector` (detection.BoxDetector) the detector cascade is added (`_cascade`). It runs after everything else
    and draws nothing from `rng`, so the other sources are unchanged by it.
    """
    n = len(frame.objects)
    truth = frame.objects[0]
    tmask = frame.mask(0)
    vf = frame.visible_fraction(0)
    out = {'visible_fraction': vf, 'bucket': occlusion_bucket(vf), 'sources': {}, 'methods': {}}
    if not tmask.any():
        out['target_hidden'] = True
        return out
    depth, dstats = clean_depth(frame.depth)
    out['target_valid_depth_fraction'] = float(np.isfinite(frame.depth[tmask]).mean())
    pipe = PerceptionPipeline(intr, T, PipelineConfig())

    masks = [perturb_mask(frame.mask(j), rng, boundary_px=boundary_px) if frame.mask(j).any() else None for j in range(n)]
    dets = [mask_bbox(m, 'red_cube', 0.95, box_jitter_px, rng) if m is not None else None for m in masks]
    keep = [j for j in range(n) if dets[j] is not None]
    if 0 not in keep:
        out['target_hidden'] = True
        return out
    k0 = keep.index(0)
    gt_dets = [dets[j] for j in keep]
    gt_masks = [masks[j] for j in keep]

    res = pipe.process(frame.depth, gt_dets, provider=GroundTruthMask(gt_masks))
    out['sources']['gt'] = _record(res.objects[k0], truth, gt_masks[k0], tmask)
    # exact oracle: the true visible masks and boxes, no perturbation (the only true upper bound here)
    ex_masks = [frame.mask(j) if frame.mask(j).any() else None for j in keep]
    ex_dets = [mask_bbox(m, 'red_cube', 0.95) for m in ex_masks]
    res_ex = pipe.process(frame.depth, ex_dets, provider=GroundTruthMask(ex_masks))
    out['sources']['gt_exact'] = _record(res_ex.objects[k0], truth, ex_masks[k0], tmask)
    res = pipe.process(frame.depth, gt_dets)       # the pipeline's own DepthTableMask on the same boxes
    rule_mask = DepthTableMask(intr, T).masks(None, depth, [gt_dets[k0]])[0]
    out['sources']['rule'] = _record(res.objects[k0], truth, rule_mask, tmask)

    det0 = gt_dets[k0]
    out['methods']['A_gtbox'] = _method_record(box_centre_depth(det0, depth, intr, T), truth)
    out['methods']['D_existing'] = _method_record(
        box_points_existing(det0, depth, intr, T, LocalizerConfig(object_sizes_m={'red_cube': SIZE})), truth)

    yolo_preds = {}
    for name, model in (yolo or {}).items():
        preds = yolo_preds[name] = model.predict(frame.rgb, depth.shape)
        if not preds:
            out['sources'][name] = _missed('no instance predicted')
            out['methods'][f'A_{name}box'] = {'ok': False}
            continue
        ious = [iou_dice(m, tmask)[0] for _, m in preds]
        k = int(np.argmax(ious))
        if ious[k] < 0.1:
            out['sources'][name] = _missed('no prediction overlaps the target')
            out['methods'][f'A_{name}box'] = {'ok': False}
            continue
        res = pipe.process(frame.depth, [d for d, _ in preds], provider=GroundTruthMask([m for _, m in preds]))
        out['sources'][name] = _record(res.objects[k], truth, preds[k][1], tmask)
        out['sources'][name]['n_pred'] = len(preds)
        out['methods'][f'A_{name}box'] = _method_record(box_centre_depth(preds[k][0], depth, intr, T), truth)
        out['methods'][f'B_{name}'] = _method_record(mask_depth_centroid(preds[k][1], depth, intr, T, SIZE), truth)
    if detector is not None:
        _cascade(out, frame, depth, intr, T, pipe, detector, yolo_preds.get('yolo_ft'))
    return out


CASCADE_SOURCES = ('det+gt_exact', 'det+rule', 'det+yolo_ft')


def _cascade(out, frame, depth, intr, T, pipe, detector, ft_preds):
    """Detector boxes -> {exact true mask of the matched object, depth/table rule, synthetic-trained segmenter} -> pipeline.

    The detector alone decides which objects exist. 'det+gt_exact' gives each detected box the exact true mask of the
    object it matches (box IoU >= 0.5), so its errors are the detector's only. The target counts as found when a detected
    box matches it; otherwise every cascade source records a 'detector missed the target' rejection. Spurious boxes
    (matching no object) are passed to the pipeline like any other detection; `fp_accepted` counts the ones it accepted."""
    from .detection import match_boxes
    from .segmentation import assign_instances
    vis = [j for j in range(len(frame.objects)) if frame.mask(j).any()]
    true_boxes = [mask_bbox(frame.mask(j), 'red_cube', 1.0) for j in vis]
    dets = detector.detect(frame.rgb)
    pairs, fp, fn = match_boxes(dets, true_boxes)
    target = next(((p, bi) for p, t, bi in pairs if vis[t] == 0), None)
    out['detection'] = {'n_true': len(vis), 'n_pred': len(dets), 'tp': len(pairs), 'fp': len(fp), 'fn': len(fn),
                        'target_found': target is not None, 'target_box_iou': None if target is None else target[1]}
    if target is None:
        for s in CASCADE_SOURCES:
            out['sources'][s] = _missed('detector missed the target')
        return
    k = target[0]
    tmask = frame.mask(0)
    obj_of = {p: vis[t] for p, t, _ in pairs}
    oracle = [frame.mask(obj_of[i]) if i in obj_of else None for i in range(len(dets))]
    runs = {'det+gt_exact': (GroundTruthMask(oracle), oracle[k]),
            'det+rule': (None, DepthTableMask(intr, T).masks(None, depth, [dets[k]])[0])}
    if ft_preds is not None:
        learned = assign_instances(dets, ft_preds)
        runs['det+yolo_ft'] = (GroundTruthMask(learned), learned[k])
    for name, (provider, tm) in runs.items():
        res = pipe.process(frame.depth, dets, provider=provider)
        rec = _record(res.objects[k], frame.objects[0], tm, tmask)
        rec['fp_accepted'] = sum(res.objects[i].decision == 'accept' for i in fp)
        out['sources'][name] = rec


def _method_record(res, truth):
    if not res.ok or res.position is None:
        return {'ok': False}
    return {'ok': True, **errors(res, truth)}

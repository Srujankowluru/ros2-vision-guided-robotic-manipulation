#!/usr/bin/env python3
"""Benchmark v2 (SYNTHETIC): box / oracle mask / rule mask / learned mask, by scene kind, noise level and seed.

    python scripts/evaluate_perception_v2.py [--seeds 0 1 2 3 4] [--scenes 40] [--tag v2]

Mask sources, all fed to the same point-cloud geometry and the same accept/reobserve/reject decision stage:
  gt_exact   the true visible masks, unperturbed (the oracle upper bound)
  gt         ground-truth masks with a randomly perturbed (1 px std) boundary; a harsher-than-real stand-in, NOT an upper bound
  rule       the pipeline's depth/table foreground rule
  yolo_ft    YOLO11n-seg fine-tuned on synthetic renders (models/cube_seg_v1.pt; in-domain, disjoint seeds)
  yolo_coco  COCO-pretrained YOLO11n-seg used zero-shot (models/yolo11n-seg.pt; class-agnostic)
plus box-based A (box centre + depth) with oracle and YOLO boxes, B (mask + depth centroid) and the earlier estimator D.
With --detector, the detector cascade (models/cube_det_v1.pt boxes in front of the masks):
  det+gt_exact  detected boxes, each given the exact true mask of the object it matches: detector errors only
  det+rule      detected boxes -> depth/table rule
  det+yolo_ft   detected boxes -> yolo_ft instances assigned to them by box IoU
A target the detector misses is a rejection for all three. The cascade draws nothing from the scene RNG, so the other
sources are unchanged by adding it.

Conditions: depth noise ideal / moderate / heavy (assumed, see evaluation.NOISE_LEVELS) with standard photometric
variation, and 'moderate + shift' (stronger, unseen RGB variation) to probe the learned masks.
Writes outputs/metrics/perception_v2/results_<tag>.{json,md} and refuses to overwrite an existing tag.
NOT Gazebo, NOT a real sensor. Real images are handled separately by scripts/evaluate_real_ocid.py.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'robot_ws' / 'src' / 'vision_manipulation'))
sys.path.insert(0, str(REPO / 'tests'))

CONDITIONS = [('ideal', 'std'), ('moderate', 'std'), ('heavy', 'std'), ('moderate', 'shift')]
SOURCES = ('gt_exact', 'gt', 'rule', 'yolo_ft', 'yolo_coco', 'det+gt_exact', 'det+rule', 'det+yolo_ft')
WEIGHTS = {'yolo_ft': 'models/cube_seg_v1.pt', 'yolo_coco': 'models/yolo11n-seg.pt'}
DETECTOR = 'models/cube_det_v1.pt'   # class-agnostic box detector trained on the same synthetic renders as yolo_ft


def run_seed(job):
    seed, n_scenes, weights = job
    from synthetic import workcell_camera

    from vision_manipulation import evaluation_v2 as V
    from vision_manipulation.detection import BoxDetector
    from vision_manipulation.evaluation import NOISE_LEVELS
    from vision_manipulation.segmentation import YoloSegMask
    import cv2
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(2)
    except Exception:  # noqa: BLE001
        pass
    intr, T = workcell_camera()
    yolo = {name: YoloSegMask(str(REPO / w), conf=0.25 if name == 'yolo_ft' else 0.1)
            for name, w in weights.items() if name != 'detector' and (REPO / w).exists()}
    det = BoxDetector(REPO / weights['detector'], label='red_cube', confidence=0.25) if 'detector' in weights else None
    rows = []
    for ci, (noise_name, photo) in enumerate(CONDITIONS):
        for ki, kind in enumerate(V.KINDS):
            rng = np.random.default_rng([seed, ci, ki])
            for s in range(n_scenes):
                objs = V.sample_scene_v2(rng, kind)
                frame = V.render_scene(intr, T, objs, NOISE_LEVELS[noise_name], rng, photo)
                rec = V.evaluate_scene(frame, intr, T, rng, yolo, detector=det)
                rec.update(seed=seed, noise=noise_name, photometric=photo, kind=kind, scene=s)
                rows.append(rec)
            print(f'seed {seed} {noise_name}+{photo} {kind}: {n_scenes} scenes done', file=sys.stderr, flush=True)
    return rows


# ---------------------------------------------------------------- aggregation

def boot_ci(v, seed=0, n=1000):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float('nan'), float('nan')]
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    m = np.sort(v[idx].mean(axis=1))
    return [float(m[int(0.025 * n)]), float(m[int(0.975 * n) - 1])]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float('nan'), float('nan')]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def summarize_source(recs):
    """recs: list of per-scene source records (misses included)."""
    n = len(recs)
    out = {'n_scenes': n}
    if n == 0:
        return out
    out['mask_iou_mean'] = float(np.mean([r['mask_iou'] for r in recs]))
    out['mask_dice_mean'] = float(np.mean([r['mask_dice'] for r in recs]))
    out['mask_recall_iou50'] = float(np.mean([r['mask_iou'] >= 0.5 for r in recs]))
    posed = [r for r in recs if r['pose']]
    out['pose_rate'] = len(posed) / n
    if posed:
        pos = np.array([r['pos_mm'] for r in posed])
        xy = np.array([r['xy_mm'] for r in posed])
        yaw = np.array([r['yaw_deg'] for r in posed])
        out.update(pos_mm_mean=float(pos.mean()), pos_mm_ci95=boot_ci(pos), pos_mm_median=float(np.median(pos)),
                   pos_mm_p95=float(np.percentile(pos, 95)), xy_mm_median=float(np.median(xy)),
                   yaw_deg_median=float(np.median(yaw)), yaw_deg_p95=float(np.percentile(yaw, 95)),
                   xy_within_10mm_of_all_scenes=float((xy < 10).sum() / n))
    dec = {d: sum(r['decision'] == d for r in recs) for d in ('accept', 'reobserve', 'reject')}
    out['decisions'] = dec
    out['accept_rate'] = dec['accept'] / n
    acc = [r for r in recs if r['decision'] == 'accept' and r['pose']]
    out['accepted_n'] = len(acc)
    if acc:
        bad10 = sum(r['xy_mm'] > 10 for r in acc)
        out['accepted_xy_gt_10mm'] = bad10
        out['false_accept_rate_10mm'] = bad10 / len(acc)
        out['false_accept_ci95'] = wilson(bad10, len(acc))
        out['accepted_xy_le_5mm_frac'] = float(np.mean([r['xy_mm'] <= 5 for r in acc]))
        out['accepted_xy_mm_median'] = float(np.median([r['xy_mm'] for r in acc]))
    return out


def risk_coverage(recs, n_all, thresholds=(5.0, 10.0)):
    """Sort posed predictions by reported sigma_xy (low = trusted first). Coverage is over ALL scenes."""
    posed = [r for r in recs if r['pose'] and r.get('sigma_xy_mm') is not None]
    if len(posed) < 5:
        return None
    posed.sort(key=lambda r: r['sigma_xy_mm'])
    err = np.array([r['xy_mm'] for r in posed])
    sig = np.array([r['sigma_xy_mm'] for r in posed])
    pts = []
    for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(round(q * len(posed))))
        e = err[:k]
        pts.append({'kept_fraction_of_poses': q, 'coverage_of_all_scenes': k / n_all, 'sigma_max_mm': float(sig[k - 1]),
                    'mean_xy_mm': float(e.mean()), **{f'frac_le_{int(t)}mm': float((e <= t).mean()) for t in thresholds}})
    ranks = lambda a: np.argsort(np.argsort(a)).astype(float)  # noqa: E731
    rho = float(np.corrcoef(ranks(err), ranks(sig))[0, 1]) if sig.std() > 0 else None
    low, high = sig <= np.median(sig), sig > np.median(sig)
    return {'n_poses': len(posed), 'spearman_error_sigma': rho, 'frac_error_within_2sigma': float((err <= 2 * sig).mean()),
            'median_sigma_mm': float(np.median(sig)),
            'low_sigma_half': {'frac_le_5mm': float((err[low] <= 5).mean()), 'frac_le_10mm': float((err[low] <= 10).mean())},
            'high_sigma_half': {'frac_le_5mm': float((err[high] <= 5).mean()) if high.any() else None,
                                'frac_le_10mm': float((err[high] <= 10).mean()) if high.any() else None},
            'curve': pts}


def aggregate(rows):
    res = {}
    for noise, photo in CONDITIONS:
        key = f'{noise}+{photo}'
        sel = [r for r in rows if r['noise'] == noise and r['photometric'] == photo]
        cond = {'n_scenes': len(sel), 'n_target_hidden': sum(bool(r.get('target_hidden')) for r in sel), 'by_kind': {}}
        blocks = {}
        live = [r for r in sel if not r.get('target_hidden')]
        groups = {'all': live, **{k: [r for r in live if r['kind'] == k] for k in ('isolated', 'occluded', 'touching')},
                  **{f'occl_{b}': [r for r in live if r['bucket'] == b] for b in ('none', 'light', 'heavy')}}
        for gname, g in groups.items():
            block = {'n': len(g), 'sources': {}, 'methods': {}}
            for s in SOURCES:
                recs = [r['sources'][s] for r in g if s in r['sources']]
                if recs:
                    block['sources'][s] = summarize_source(recs)
            for m in ('A_gtbox', 'A_yolo_ftbox', 'B_yolo_ft', 'D_existing'):
                recs = [r['methods'][m] for r in g if m in r['methods']]
                ok = [r for r in recs if r.get('ok')]
                if recs:
                    pos = np.array([r['pos_mm'] for r in ok]) if ok else np.array([])
                    block['methods'][m] = {'n_scenes': len(recs), 'pose_rate': len(ok) / len(recs),
                                           'pos_mm_mean': float(pos.mean()) if len(pos) else None,
                                           'pos_mm_ci95': boot_ci(pos) if len(pos) else None,
                                           'pos_mm_median': float(np.median(pos)) if len(pos) else None,
                                           'yaw_deg_median': float(np.median([r['yaw_deg'] for r in ok])) if ok else None}
            blocks[gname] = block
        cond['overall'] = blocks.pop('all')
        cond['by_kind'] = blocks
        dr = [r['detection'] for r in live if 'detection' in r]
        if dr:
            tp, fp, fn = (sum(d[k] for d in dr) for k in ('tp', 'fp', 'fn'))
            found = sum(d['target_found'] for d in dr)
            cond['detection'] = {'scenes': len(dr), 'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
                                 'fp_per_scene': fp / len(dr), 'target_found': found, 'target_recall': found / len(dr),
                                 'target_recall_ci95': wilson(found, len(dr)),
                                 'target_box_iou_mean': float(np.mean([d['target_box_iou'] for d in dr if d['target_found']])) if found else None,
                                 'fp_boxes_accepted_by_pipeline': {s: sum(r['sources'][s].get('fp_accepted', 0) for r in live if s in r['sources'])
                                                                   for s in SOURCES if s.startswith('det+')},
                                 'by_kind': {}}
            for kind in ('isolated', 'occluded', 'touching'):
                dk = [r['detection'] for r in live if 'detection' in r and r['kind'] == kind]
                if dk:
                    tp, fp, fn = (sum(d[k] for d in dk) for k in ('tp', 'fp', 'fn'))
                    cond['detection']['by_kind'][kind] = {'scenes': len(dk), 'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
                                                          'target_recall': sum(d['target_found'] for d in dk) / len(dk)}
        cond['uncertainty'] = {}
        for s in SOURCES:
            recs = [r['sources'][s] for r in live if s in r['sources']]
            rc = risk_coverage(recs, len(live)) if recs else None
            if rc:
                cond['uncertainty'][s] = rc
        # per-seed spread of the headline numbers
        cond['per_seed'] = {}
        for s in SOURCES:
            vals = []
            for seed in sorted({r['seed'] for r in live}):
                recs = [r['sources'][s] for r in live if r['seed'] == seed and s in r['sources'] and r['sources'][s]['pose']]
                if recs:
                    vals.append(float(np.mean([x['pos_mm'] for x in recs])))
            if vals:
                cond['per_seed'][s] = {'pos_mm_mean_per_seed': vals, 'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
        res[key] = cond
    return res


def fmt(x, nd=1, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 'n/a'
    return f'{100 * x:.0f}%' if pct else f'{x:.{nd}f}'


def markdown(res, cfg):
    L = ['# Perception benchmark v2 (SYNTHETIC; NOT Gazebo, NOT a real sensor)', '',
         f"Seeds {cfg['seeds']}, {cfg['scenes_per_cell']} scenes per (seed, condition, scene kind). Mask sources: gt_exact = true mask (oracle upper bound); gt = true mask with perturbed boundary; "
         "rule = depth/table rule; yolo_ft = YOLO11n-seg fine-tuned on synthetic renders (in-domain); yolo_coco = COCO-pretrained, zero-shot. "
         "All feed the same point-cloud geometry and decision stage. Error = distance to the true box centre (mm), yaw error modulo 90 deg. "
         "CI = bootstrap over scenes (the five seeds are pooled; per-seed means are in the JSON).", '']
    for key, c in res.items():
        L += [f'## condition: depth noise + photometric = {key}', '', f"{c['n_scenes']} scenes ({c['n_target_hidden']} with the target fully hidden, excluded).", '']
        d = c.get('detection')
        if d:
            fa = ', '.join(f'{s}: {n}' for s, n in d['fp_boxes_accepted_by_pipeline'].items())
            L += ['### detector (class-agnostic boxes, IoU >= 0.5, confidence >= 0.25)', '',
                  f"All objects: precision {d['precision']:.3f}, recall {d['recall']:.3f}, {d['fp_per_scene']:.2f} false positives per scene. "
                  f"Target found in {d['target_found']} of {d['scenes']} scenes ({fmt(d['target_recall'], pct=True)}, CI {fmt(d['target_recall_ci95'][0], pct=True)}-{fmt(d['target_recall_ci95'][1], pct=True)}), "
                  f"mean target box IoU {fmt(d['target_box_iou_mean'], 3)}. Spurious boxes accepted by the pipeline: {fa}.", '',
                  '| scene kind | scenes | precision | recall | target recall |', '|---|---|---|---|---|']
            for kind, v in d['by_kind'].items():
                L.append(f"| {kind} | {v['scenes']} | {v['precision']:.3f} | {v['recall']:.3f} | {fmt(v['target_recall'], pct=True)} |")
            L.append('')
        for gname, block in [('all scenes', c['overall'])] + [(k, v) for k, v in c['by_kind'].items()]:
            L += [f"### {gname} (n={block['n']})", '',
                  '| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
            for s, v in block['sources'].items():
                if 'pos_mm_mean' not in v:
                    L.append(f"| {s} | {fmt(v['mask_iou_mean'], 2)} | {fmt(v['mask_dice_mean'], 2)} | {fmt(v['mask_recall_iou50'], pct=True)} | 0% | | | | | | | | | |")
                    continue
                ci = v['pos_mm_ci95']
                d = v['decisions']
                fa = f"{v.get('accepted_xy_gt_10mm', 0)} of {v['accepted_n']} ({fmt(v.get('false_accept_rate_10mm'), pct=True)}, CI {fmt(v['false_accept_ci95'][0], pct=True)}-{fmt(v['false_accept_ci95'][1], pct=True)})" if v['accepted_n'] else '0 accepted'
                L.append(f"| {s} | {fmt(v['mask_iou_mean'], 2)} | {fmt(v['mask_dice_mean'], 2)} | {fmt(v['mask_recall_iou50'], pct=True)} | {fmt(v['pose_rate'], pct=True)} | "
                         f"{fmt(v['pos_mm_mean'])} [{fmt(ci[0])}, {fmt(ci[1])}] | {fmt(v['pos_mm_median'])} | {fmt(v['pos_mm_p95'])} | {fmt(v['yaw_deg_median'])} / {fmt(v['yaw_deg_p95'])} | "
                         f"{d['accept']} | {d['reobserve']} | {d['reject']} | {fa} | {fmt(v.get('accepted_xy_le_5mm_frac'), pct=True)} |")
            L += ['', '| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |', '|---|---|---|---|---|']
            for m, v in block['methods'].items():
                ci = v['pos_mm_ci95'] or [None, None]
                L.append(f"| {m} | {fmt(v['pose_rate'], pct=True)} | {fmt(v['pos_mm_mean'])} [{fmt(ci[0])}, {fmt(ci[1])}] | {fmt(v['pos_mm_median'])} | {fmt(v['yaw_deg_median'])} |")
            L.append('')
        occ = c['by_kind']
        L += ['### by target occlusion (visible pixel fraction: none >= 95%, light >= 60%, heavy < 60%)', '',
              '| bucket | n | source | 3D err median mm | 3D err mean mm | accept | accepted with xy err > 10 mm |', '|---|---|---|---|---|---|---|']
        for b in ('occl_none', 'occl_light', 'occl_heavy'):
            blk = occ[b]
            for s, v in blk['sources'].items():
                if 'pos_mm_mean' in v:
                    L.append(f"| {b[5:]} | {blk['n']} | {s} | {fmt(v['pos_mm_median'])} | {fmt(v['pos_mm_mean'])} | {fmt(v['accept_rate'], pct=True)} | {v.get('accepted_xy_gt_10mm', 0)} of {v['accepted_n']} |")
        L.append('')
        if c['uncertainty']:
            L += ['### uncertainty vs actual error (method C, all scenes of this condition)', '',
                  '| source | poses with sigma | median sigma mm | Spearman(err, sigma) | err within 2 sigma | low-sigma half: <= 5 mm / <= 10 mm | high-sigma half: <= 5 mm / <= 10 mm |', '|---|---|---|---|---|---|---|']
            for s, u in c['uncertainty'].items():
                lo, hi = u['low_sigma_half'], u['high_sigma_half']
                L.append(f"| {s} | {u['n_poses']} | {fmt(u['median_sigma_mm'])} | {fmt(u['spearman_error_sigma'], 2)} | {fmt(u['frac_error_within_2sigma'], pct=True)} | "
                         f"{fmt(lo['frac_le_5mm'], pct=True)} / {fmt(lo['frac_le_10mm'], pct=True)} | {fmt(hi['frac_le_5mm'], pct=True)} / {fmt(hi['frac_le_10mm'], pct=True)} |")
            L.append('')
        if c['per_seed']:
            L += ['### per-seed mean 3D error (mm) of posed scenes', '', '| source | seeds | mean over seeds | std over seeds |', '|---|---|---|---|']
            for s, v in c['per_seed'].items():
                L.append(f"| {s} | {', '.join(f'{x:.1f}' for x in v['pos_mm_mean_per_seed'])} | {v['mean']:.1f} | {fmt(v['std'])} |")
            L.append('')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--scenes', type=int, default=40)
    ap.add_argument('--tag', default='v2')
    ap.add_argument('--procs', type=int, default=5)
    ap.add_argument('--no-yolo', action='store_true')
    ap.add_argument('--detector', action='store_true', help=f'add the detector cascade ({DETECTOR})')
    ap.add_argument('--worker', type=int, default=None)
    a = ap.parse_args()
    outdir = REPO / 'outputs' / 'metrics' / 'perception_v2'
    outdir.mkdir(parents=True, exist_ok=True)
    jp = outdir / f'results_{a.tag}.json'
    if jp.exists():
        sys.exit(f'{jp} exists; choose a new --tag (results are versioned, never overwritten)')
    weights = {} if a.no_yolo else {k: v for k, v in WEIGHTS.items() if (REPO / v).exists()}
    missing = [k for k in WEIGHTS if k not in weights]
    if a.detector:
        if not (REPO / DETECTOR).exists():
            sys.exit(f'{DETECTOR} missing; train it with scripts/train_object_detector.py')
        weights['detector'] = DETECTOR
    t0 = time.time()
    if a.worker is not None:      # one seed, written to a part file; the parent launches one process per seed
        part = outdir / f'.part_{a.tag}_seed{a.worker}.json'
        part.write_text(json.dumps(run_seed((a.worker, a.scenes, weights)), default=float))
        return
    pending, parts = list(a.seeds), []
    running = []
    while pending or running:
        while pending and len(running) < a.procs:
            sd = pending.pop(0)
            cmd = [sys.executable, __file__, '--worker', str(sd), '--scenes', str(a.scenes), '--tag', a.tag]
            cmd += ['--no-yolo'] if a.no_yolo else []
            cmd += ['--detector'] if a.detector else []
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            running.append((sd, subprocess.Popen(cmd, env=env)))
        for sd, pr in list(running):
            if pr.poll() is not None:
                if pr.returncode:
                    sys.exit(f'worker for seed {sd} failed')
                running.remove((sd, pr))
        time.sleep(1)
    for sd in a.seeds:
        part = outdir / f'.part_{a.tag}_seed{sd}.json'
        parts.append(json.loads(part.read_text()))
        part.unlink()
    rows = [r for p in parts for r in p]
    cfg = {'seeds': a.seeds, 'scenes_per_cell': a.scenes, 'conditions': CONDITIONS, 'weights': weights, 'missing_weights': missing,
           'runtime_s': round(time.time() - t0, 1),
           'data': 'synthetic ray-cast scenes; assumed depth noise; learned masks are in-domain; NOT Gazebo, NOT a real sensor'}
    res = aggregate(rows)
    jp.write_text(json.dumps({'config': cfg, 'summary': res}, indent=1, default=float))
    (outdir / f'raw_{a.tag}.json').write_text(json.dumps(rows, default=float))
    (outdir / f'results_{a.tag}.md').write_text(markdown(res, cfg))
    print('wrote', jp, f"{cfg['runtime_s']}s")


if __name__ == '__main__':
    main()

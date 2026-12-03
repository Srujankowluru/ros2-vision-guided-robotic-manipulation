#!/usr/bin/env python3
"""REAL RGB-D evaluation of the mask stage on OCID (separate from the synthetic benchmark; never averaged with it).

    python scripts/evaluate_real_ocid.py [--tag v1] [--stride 2]

Data: ~/datasets/ocid/OCID-dataset, table sequences of ARID10, ARID20 and YCB10 (Asus Xtion, 640x480, depth in mm,
instance labels: 0 background, 1 floor, 2 table, >= 3 objects). Intrinsics fx = fy = 570.34, cx = 319.5, cy = 239.5
(fitted from the organised .pcd files).

What OCID supports: per-pixel instance masks and real depth. What it does NOT have: object poses, so there is NO
real-data 3D position or yaw error here, and none is claimed. Instead:
  * mask IoU / Dice / recall at IoU 0.5 per ground-truth object, split by touching vs isolated and by how much of the
    object's depth is invalid (real depth holes);
  * merge rate: predicted masks that cover >= 50% of two different objects;
  * 'centroid shift': distance in mm between the 3D centroid of the valid depth points under the predicted mask and
    under the true mask. It shows how much a mask error moves the object's visible-surface centroid. It is NOT a pose error;
  * real depth statistics (hole fraction, flying pixels) that can be compared with the assumed synthetic noise.

Mask sources (every source sees the same frames):
  rule        DepthTableMask: depth-above-table rule, GIVEN the true box of each object (optimistic: no detector error)
  yolo_coco   COCO-pretrained YOLO11n-seg, zero-shot, class-agnostic (no OCID training)
  yolo_synth  YOLO11n-seg fine-tuned on the synthetic cube renders (a domain-gap check; expected to transfer poorly)
  yolo_ocid   YOLO11n-seg fine-tuned on OCID ARID20 only (models/ocid_seg_v1.pt); evaluated on ARID10 + YCB10 only
The table plane is fitted by RANSAC on the table-labelled depth pixels of each frame (a one-off table calibration;
the labels are used for that and for scoring only). Confidence intervals are cluster bootstraps over sequences.
Writes outputs/metrics/real_ocid/results_<tag>.{json,md}; refuses to overwrite.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'robot_ws' / 'src' / 'vision_manipulation'))
OCID = Path.home() / 'datasets' / 'ocid' / 'OCID-dataset'
SUBSETS = ('ARID10', 'ARID20', 'YCB10')
MIN_OBJ_PX = 150
WEIGHTS = {'yolo_coco': 'models/yolo11n-seg.pt', 'yolo_synth': 'models/cube_seg_v1.pt', 'yolo_ocid': 'models/ocid_seg_v1.pt'}
HELDOUT = ('ARID10', 'YCB10')   # subsets never seen by yolo_ocid


def table_transform(depth_m, table_mask, intr, rng):
    """T_robot_camera for a frame-fitted table plane: z up from the plane, origin on the plane below the camera."""
    from vision_manipulation.geometry import deproject
    vs, us = np.nonzero(table_mask & np.isfinite(depth_m))
    if len(us) < 500:
        return None
    sel = rng.choice(len(us), min(len(us), 4000), replace=False)
    P = deproject(us[sel], vs[sel], depth_m[vs[sel], us[sel]], intr)
    best, best_n = None, 0
    for _ in range(200):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < 0.006
        if inl.sum() > best_n:
            best, best_n = (a, n, inl), inl.sum()
    a, n, inl = best
    Q = P[inl]
    c0 = Q.mean(axis=0)
    n = np.linalg.svd(Q - c0)[2][-1]
    if n @ (-c0) < 0:      # normal toward the camera (camera origin is at the optical centre)
        n = -n
    x = np.cross([0, 1, 0], n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R = np.stack([x, y, n])           # rows: robot axes in camera coordinates
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ c0
    return T


def load_frames(stride):
    out = []
    for sub in SUBSETS:
        seqs = sorted(p.parent for p in (OCID / sub / 'table').rglob('rgb') if p.is_dir())
        for seq in seqs:
            files = sorted((seq / 'rgb').glob('*.png'))
            for f in files[::stride]:
                out.append((sub, '/'.join(seq.relative_to(OCID / sub / 'table').parts), f))
    return out


def iou(a, b):
    i = float((a & b).sum())
    return i / max(float(a.sum()) + float(b.sum()) - i, 1.0)


def dice(a, b):
    i = float((a & b).sum())
    return 2 * i / max(float(a.sum()) + float(b.sum()), 1.0)


def centroid3d(mask, depth, intr, T):
    from vision_manipulation.geometry import apply_transform, deproject
    vs, us = np.nonzero(mask & np.isfinite(depth))
    if len(us) < 20:
        return None
    return apply_transform(T, deproject(us, vs, depth[vs, us], intr)).mean(axis=0)


def run(args):
    from vision_manipulation.depth_filter import clean_depth
    from vision_manipulation.geometry import CameraIntrinsics
    from vision_manipulation.segmentation import DepthTableMask, YoloSegMask
    from vision_manipulation.synthetic_scene import mask_bbox
    intr = CameraIntrinsics(570.34, 570.34, 319.5, 239.5, 640, 480)
    rng = np.random.default_rng(0)
    models = {k: YoloSegMask(str(REPO / w), conf=0.25 if k != 'yolo_coco' else 0.15)
              for k, w in WEIGHTS.items() if (REPO / w).exists()}
    sources = ['rule'] + list(models)
    frames = load_frames(args.stride)
    recs, depth_stats, skipped = [], [], 0
    t0 = time.time()
    for fi, (sub, seq, f) in enumerate(frames):
        rgb = cv2.imread(str(f))[:, :, ::-1].copy()
        d_raw = cv2.imread(str(f).replace('/rgb/', '/depth/'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        lab = cv2.imread(str(f).replace('/rgb/', '/label/'), cv2.IMREAD_UNCHANGED)
        depth, dst = clean_depth(d_raw)
        tmask = lab == 2
        T = table_transform(depth, tmask, intr, rng)
        if T is None:
            skipped += 1
            continue
        gts = [(int(k), lab == k) for k in np.unique(lab) if k >= 3 and (lab == k).sum() >= MIN_OBJ_PX]
        if not gts:
            skipped += 1
            continue
        obj_px = lab >= 3
        depth_stats.append({'subset': sub, 'invalid_in_objects': float((d_raw[obj_px] <= 0).mean()),
                            'invalid_overall': dst.n_invalid_input / dst.n_pixels, 'flying_overall': dst.n_flying / dst.n_pixels,
                            'valid_after_filter_in_objects': float(np.isfinite(depth[obj_px]).mean())})
        # per-GT attributes
        attrs = []
        for k, m in gts:
            ring = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~m
            touching = bool(((lab >= 3) & (lab != k) & ring).any())
            vf = float(np.isfinite(depth[m]).mean())
            attrs.append({'touching': touching, 'valid_depth': 'ge95' if vf >= 0.95 else 'ge80' if vf >= 0.80 else 'lt80',
                          'area_px': int(m.sum())})
        for src in sources:
            if src == 'rule':
                dets = [mask_bbox(m, 'obj') for _, m in gts]
                pm = DepthTableMask(intr, T).masks(None, depth, dets)
                pms = [m if m is not None else np.zeros(lab.shape, bool) for m in pm]
            else:
                if src == 'yolo_ocid' and sub not in HELDOUT:
                    continue
                pms = [m for _, m in models[src].predict(rgb, lab.shape)]
            ious = np.array([[iou(g, p) for p in pms] for _, g in gts]) if pms else np.zeros((len(gts), 0))
            cover = np.array([[float((g & p).sum()) / max(float(g.sum()), 1) for _, g in gts] for p in pms]) if pms else np.zeros((0, len(gts)))
            merges = int(((cover >= 0.5).sum(axis=1) >= 2).sum()) if pms else 0
            for gi, (k, g) in enumerate(gts):
                j = int(np.argmax(ious[gi])) if pms else -1
                best = float(ious[gi, j]) if j >= 0 else 0.0
                shift = None
                if best > 0.1:
                    c1, c2 = centroid3d(g, depth, intr, T), centroid3d(pms[j], depth, intr, T)
                    if c1 is not None and c2 is not None:
                        shift = float(np.linalg.norm(c1 - c2) * 1000)
                recs.append({'src': src, 'subset': sub, 'seq': f'{sub}/{seq}', 'frame': f.stem, 'iou': best,
                             'dice': dice(g, pms[j]) if j >= 0 and best > 0 else 0.0, 'centroid_shift_mm': shift, **attrs[gi]})
            recs.append({'src': src, 'subset': sub, 'seq': f'{sub}/{seq}', 'frame': f.stem, 'frame_level': True,
                         'n_gt': len(gts), 'n_pred': len(pms), 'merged_preds': merges,
                         'false_pos': int(sum(1 for pi in range(len(pms)) if (ious[:, pi].max() if len(gts) else 0) < 0.1 and pms[pi].sum() > 200))})
        if fi % 100 == 0:
            print(f'{fi}/{len(frames)} frames, {time.time() - t0:.0f}s', flush=True)
    return recs, depth_stats, {'frames': len(frames), 'skipped': skipped, 'sources': sources, 'runtime_s': round(time.time() - t0)}


def cluster_boot(rows, key, n=1000, seed=0):
    """Mean of key with a bootstrap CI that resamples whole sequences."""
    by = {}
    for r in rows:
        if r.get(key) is not None:
            by.setdefault(r['seq'], []).append(r[key])
    if len(by) < 2:
        return None
    seqs = list(by)
    rng = np.random.default_rng(seed)
    allv = np.concatenate([by[s] for s in seqs])
    ms = []
    for _ in range(n):
        pick = rng.integers(0, len(seqs), len(seqs))
        ms.append(np.concatenate([by[seqs[i]] for i in pick]).mean())
    ms = np.sort(ms)
    return {'mean': float(allv.mean()), 'ci95': [float(ms[int(0.025 * n)]), float(ms[int(0.975 * n) - 1])], 'n': int(len(allv))}


def summarize(recs, depth_stats, meta):
    out = {'meta': meta, 'by_source': {}}
    objs = [r for r in recs if not r.get('frame_level')]
    fr = [r for r in recs if r.get('frame_level')]
    for src in meta['sources']:
        o = [r for r in objs if r['src'] == src]
        if not o:
            continue
        for r in o:
            r['hit50'] = float(r['iou'] >= 0.5)
        f = [r for r in fr if r['src'] == src]
        blk = {'all': {k: cluster_boot(o, k) for k in ('iou', 'dice', 'hit50', 'centroid_shift_mm')}}
        blk['all']['n_objects'] = len(o)
        for name, sel in {'touching': [r for r in o if r['touching']], 'isolated': [r for r in o if not r['touching']],
                          'valid_depth_ge95': [r for r in o if r['valid_depth'] == 'ge95'],
                          'valid_depth_ge80': [r for r in o if r['valid_depth'] == 'ge80'],
                          'valid_depth_lt80': [r for r in o if r['valid_depth'] == 'lt80'],
                          'small_lt1500px': [r for r in o if r['area_px'] < 1500], 'large_ge1500px': [r for r in o if r['area_px'] >= 1500]}.items():
            blk[name] = {'n_objects': len(sel), **{k: cluster_boot(sel, k) for k in ('iou', 'hit50')}} if sel else {'n_objects': 0}
        for sub in sorted({r['subset'] for r in o}):
            so = [r for r in o if r['subset'] == sub]
            blk[f'subset_{sub}'] = {'n_objects': len(so), **{k: cluster_boot(so, k) for k in ('iou', 'dice', 'hit50')}}
        blk['frames'] = {'n': len(f), 'mean_pred_per_frame': float(np.mean([r['n_pred'] for r in f])),
                         'mean_gt_per_frame': float(np.mean([r['n_gt'] for r in f])),
                         'merged_pred_rate_per_frame': float(np.mean([r['merged_preds'] for r in f])),
                         'false_pos_per_frame': float(np.mean([r['false_pos'] for r in f]))}
        out['by_source'][src] = blk
    ds = depth_stats
    out['real_depth'] = {'frames': len(ds), 'invalid_fraction_in_object_pixels_mean': float(np.mean([d['invalid_in_objects'] for d in ds])),
                         'invalid_fraction_overall_mean': float(np.mean([d['invalid_overall'] for d in ds])),
                         'flying_pixel_fraction_overall_mean': float(np.mean([d['flying_overall'] for d in ds])),
                         'valid_fraction_in_objects_after_filter_mean': float(np.mean([d['valid_after_filter_in_objects'] for d in ds]))}
    return out


def fmt(b, pct=False):
    if not b:
        return 'n/a'
    f = (lambda v: f'{100 * v:.0f}%') if pct else (lambda v: f'{v:.2f}')
    return f"{f(b['mean'])} [{f(b['ci95'][0])}, {f(b['ci95'][1])}]"


def markdown(s):
    m = s['meta']
    L = ['# Real RGB-D evaluation of the mask stage: OCID (NOT the synthetic benchmark)', '',
         f"{m['frames']} frames evaluated (stride-sampled table sequences of ARID10, ARID20, YCB10; {m['skipped']} skipped), "
         'objects = instance labels >= 3 with >= 150 px. CIs resample whole sequences (frames within a sequence are correlated). '
         'No object poses exist in OCID, so there is no real-data 3D position or yaw error in this file.', '',
         '| mask source | objects | mask IoU | Dice | recall IoU>=0.5 | centroid shift mm (not a pose error) | merged preds / frame | false positives / frame |', '|---|---|---|---|---|---|---|---|']
    for src, b in s['by_source'].items():
        a = b['all']
        cs = a['centroid_shift_mm']
        L.append(f"| {src} | {a['n_objects']} | {fmt(a['iou'])} | {fmt(a['dice'])} | {fmt(a['hit50'], True)} | "
                 f"{'n/a' if not cs else f'{cs['mean']:.1f} [{cs['ci95'][0]:.1f}, {cs['ci95'][1]:.1f}]'} | {b['frames']['merged_pred_rate_per_frame']:.2f} | {b['frames']['false_pos_per_frame']:.2f} |")
    L += ['', '### by object condition (IoU mean [CI] / recall IoU>=0.5)', '',
          '| mask source | ' + ' | '.join(['isolated', 'touching', 'valid depth >= 95%', 'valid depth 80-95%', 'valid depth < 80%', 'small < 1500 px', 'large >= 1500 px']) + ' |', '|---|' + '---|' * 7]
    for src, b in s['by_source'].items():
        cells = []
        for k in ('isolated', 'touching', 'valid_depth_ge95', 'valid_depth_ge80', 'valid_depth_lt80', 'small_lt1500px', 'large_ge1500px'):
            x = b[k]
            cells.append('n/a' if not x['n_objects'] or not x.get('iou') else f"{x['iou']['mean']:.2f} / {100 * x['hit50']['mean']:.0f}% (n={x['n_objects']})")
        L.append(f'| {src} | ' + ' | '.join(cells) + ' |')
    L += ['', '### by dataset subset (IoU / recall IoU>=0.5)', '', '| mask source | subset | objects | IoU | recall |', '|---|---|---|---|---|']
    for src, b in s['by_source'].items():
        for k, v in b.items():
            if k.startswith('subset_') and v.get('iou'):
                L.append(f"| {src} | {k[7:]} | {v['n_objects']} | {fmt(v['iou'])} | {fmt(v['hit50'], True)} |")
    d = s['real_depth']
    L += ['', '### real depth statistics (Asus Xtion, over evaluated frames)', '',
          f"* invalid (zero / out of range) depth inside object pixels: {100 * d['invalid_fraction_in_object_pixels_mean']:.1f}% (whole image: {100 * d['invalid_fraction_overall_mean']:.1f}%)",
          f"* flying pixels removed by `clean_depth` (whole image): {100 * d['flying_pixel_fraction_overall_mean']:.2f}%",
          f"* valid depth inside object pixels after filtering: {100 * d['valid_fraction_in_objects_after_filter_mean']:.1f}%",
          '* the synthetic benchmark assumed 2% holes (moderate) and 8% (heavy); compare with the first line.', '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--stride', type=int, default=2)
    a = ap.parse_args()
    outdir = REPO / 'outputs' / 'metrics' / 'real_ocid'
    outdir.mkdir(parents=True, exist_ok=True)
    jp = outdir / f'results_{a.tag}.json'
    if jp.exists():
        sys.exit(f'{jp} exists; choose a new --tag')
    recs, ds, meta = run(a)
    meta.update(stride=a.stride, weights={k: w for k, w in WEIGHTS.items() if (REPO / w).exists()})
    s = summarize(recs, ds, meta)
    jp.write_text(json.dumps(s, indent=1, default=float))
    (outdir / f'raw_{a.tag}.json').write_text(json.dumps(recs, default=float))
    (outdir / f'results_{a.tag}.md').write_text(markdown(s))
    print('wrote', jp)


if __name__ == '__main__':
    main()

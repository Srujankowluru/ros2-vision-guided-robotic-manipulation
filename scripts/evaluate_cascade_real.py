#!/usr/bin/env python3
"""REAL RGB-D evaluation of the detector -> mask cascade, with detector errors separated from segmentation errors.

    python scripts/evaluate_cascade_real.py --dataset ocid --tag v1 [--stride 2]
    python scripts/evaluate_cascade_real.py --dataset ycbv --tag v1

Datasets (each reported on its own, never pooled with each other or with the synthetic benchmark):
  ocid  OCID ARID10 + YCB10 table sequences only: the subsets the OCID-trained detector and segmenter never saw
        (both were trained on ARID20). Asus Xtion, instance labels, no object poses.
  ycbv  YCB-Video, BOP-19 test keyframes (12 scenes x 75 images): a second real sensor setup, different scenes and
        objects, never used for training. Visible-instance masks (mask_visib) are the ground truth here. Its 6D poses
        are NOT used: the pose estimator only models a 5 cm cube lying flat, which no YCB object is, so a YCB pose
        error would measure the wrong object model, not the perception system.

Factorial design, every cell on the same frames:
  box source   gtbox   true boxes of the visible masks (no detector error)
               det     class-agnostic YOLO11n detector fine-tuned on OCID ARID20 (models/ocid_det_v1.pt)
               det_coco COCO-pretrained YOLO11n, all classes merged, zero-shot (reference detector)
               segbox  the OCID segmenter's own instances (single-stage; the earlier "yolo_ocid" row)
  mask source  oracle  the true visible mask of the object the box was matched to (box IoU >= 0.5). With gtbox
                       this is perfect, so with a detector it isolates the DETECTOR's errors
               rule    DepthTableMask (depth above the fitted table plane, inside the box)
               learned OCID segmenter instances assigned to the boxes (segmentation.assign_instances)
Detection: greedy one-to-one matching at box IoU 0.5; AP50 from all boxes with confidence >= 0.05; precision and
recall at the cascade's operating point (confidence >= 0.25). Per object the cascade outcome is one of
  detector_miss  no box matched the object
  mask_fail      a box matched but the mask IoU is < 0.5 (or no mask was produced)
  ok             mask IoU >= 0.5
and mask IoU counts 0 for a missed object. Spurious boxes (false positives) are reported with how many of them still
received a mask, i.e. would reach the geometry stage. CIs resample whole sequences / scenes.
Writes outputs/metrics/cascade_real/<dataset>_<tag>.{json,md}; refuses to overwrite.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_real_ocid import OCID, centroid3d, cluster_boot, dice, iou, table_transform  # noqa: E402

YCBV = Path.home() / 'datasets' / 'ycbv' / 'ycbv'
MIN_OBJ_PX = 150
OCID_HELDOUT = ('ARID10', 'YCB10')
WEIGHTS = {'det': 'models/ocid_det_v1.pt', 'det_coco': 'models/yolo11n.pt', 'seg': 'models/ocid_seg_v1.pt'}
DET_CONF_RECORD, DET_CONF_OP, SEG_CONF = 0.05, 0.25, 0.25
BOX_SOURCES = ('gtbox', 'det', 'det_coco', 'segbox')
MASK_SOURCES = ('oracle', 'rule', 'learned')


# ------------------------------------------------------------------ datasets

def ocid_frames(stride):
    """(cluster id, rgb, depth_m, [gt masks], intrinsics, table pixel mask or None)."""
    from vision_manipulation.depth_filter import clean_depth
    from vision_manipulation.geometry import CameraIntrinsics
    intr = CameraIntrinsics(570.34, 570.34, 319.5, 239.5, 640, 480)
    for sub in OCID_HELDOUT:
        for seq in sorted(p.parent for p in (OCID / sub / 'table').rglob('rgb') if p.is_dir()):
            for f in sorted((seq / 'rgb').glob('*.png'))[::stride]:
                lab = cv2.imread(str(f).replace('/rgb/', '/label/'), cv2.IMREAD_UNCHANGED)
                gts = [lab == k for k in np.unique(lab) if k >= 3 and (lab == k).sum() >= MIN_OBJ_PX]
                d = cv2.imread(str(f).replace('/rgb/', '/depth/'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
                yield {'subset': sub, 'seq': f'{sub}/' + '/'.join(seq.relative_to(OCID / sub / 'table').parts), 'frame': f.stem,
                       'rgb': cv2.imread(str(f))[:, :, ::-1].copy(), 'depth': clean_depth(d)[0], 'gts': gts, 'intr': intr,
                       'table': lab == 2}


def ycbv_frames(stride):
    from vision_manipulation.depth_filter import clean_depth
    from vision_manipulation.geometry import CameraIntrinsics
    for scene in sorted((YCBV / 'test').iterdir()):
        cams = json.loads((scene / 'scene_camera.json').read_text())
        info = json.loads((scene / 'scene_gt_info.json').read_text())
        for im in sorted(cams, key=int)[::stride]:
            c = cams[im]
            K = c['cam_K']
            intr = CameraIntrinsics(K[0], K[4], K[2], K[5], 640, 480)
            stem = f'{int(im):06d}'
            gts, union = [], np.zeros((480, 640), bool)
            for k, inf in enumerate(info[im]):
                full = cv2.imread(str(scene / 'mask' / f'{stem}_{k:06d}.png'), cv2.IMREAD_GRAYSCALE) > 0
                union |= full
                if inf['px_count_visib'] >= MIN_OBJ_PX:
                    gts.append(cv2.imread(str(scene / 'mask_visib' / f'{stem}_{k:06d}.png'), cv2.IMREAD_GRAYSCALE) > 0)
            d = cv2.imread(str(scene / 'depth' / f'{stem}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) * c['depth_scale'] / 1000.0
            yield {'subset': 'YCBV', 'seq': f'ycbv/{scene.name}', 'frame': stem,
                   'rgb': cv2.imread(str(scene / 'rgb' / f'{stem}.png'))[:, :, ::-1].copy(), 'depth': clean_depth(d)[0],
                   'gts': gts, 'intr': intr, 'table': ~cv2.dilate(union.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)}


# ------------------------------------------------------------------ evaluation

def ap50(scored, n_gt):
    """VOC-style all-point AP from (confidence, is_tp) over the whole dataset."""
    if not scored or n_gt == 0:
        return None
    s = sorted(scored, key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in s])
    fp = np.cumsum([1 - t for _, t in s])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1)
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def run(args):
    from vision_manipulation.detection import BoxDetector, match_boxes
    from vision_manipulation.segmentation import DepthTableMask, YoloSegMask, assign_instances
    from vision_manipulation.synthetic_scene import mask_bbox
    det_models = {'det': BoxDetector(REPO / WEIGHTS['det'], confidence=DET_CONF_RECORD),
                  'det_coco': BoxDetector(REPO / WEIGHTS['det_coco'], confidence=DET_CONF_RECORD)}
    seg = YoloSegMask(str(REPO / WEIGHTS['seg']), conf=SEG_CONF)
    frames = ocid_frames(args.stride) if args.dataset == 'ocid' else ycbv_frames(args.stride)
    rng = np.random.default_rng(0)
    obj_rows, frame_rows, scored = [], [], {b: [] for b in BOX_SOURCES if b != 'gtbox'}
    n_frames = skipped = 0
    t0 = time.time()
    for fr in frames:
        n_frames += 1
        gts, depth, intr = fr['gts'], fr['depth'], fr['intr']
        T = table_transform(depth, fr['table'], intr, rng)
        if T is None or not gts:
            skipped += 1
            continue
        gt_boxes = [mask_bbox(m, 'object', 1.0) for m in gts]
        inst = seg.predict(fr['rgb'], depth.shape)
        boxes = {'gtbox': gt_boxes, 'segbox': [d for d, _ in inst]}
        for name, m in det_models.items():
            boxes[name] = m.detect(fr['rgb'])
        key = {'subset': fr['subset'], 'seq': fr['seq'], 'frame': fr['frame']}
        for bsrc in BOX_SOURCES:
            allb = boxes[bsrc]
            if bsrc != 'gtbox':
                pairs_all, _, _ = match_boxes(allb, gt_boxes)
                tp_idx = {p for p, _, _ in pairs_all}
                scored[bsrc] += [(b.confidence, int(i in tp_idx)) for i, b in enumerate(allb)]
            op = [b for b in allb if b.confidence >= DET_CONF_OP] if bsrc in det_models else allb
            pairs, fp_idx, fn_idx = match_boxes(op, gt_boxes)
            truth_of = {p: (t, bi) for p, t, bi in pairs}
            masks = {'oracle': [gts[truth_of[i][0]] if i in truth_of else None for i in range(len(op))],
                     'rule': DepthTableMask(intr, T).masks(None, depth, op) if op else [],
                     'learned': ([m for _, m in inst] if bsrc == 'segbox' else assign_instances(op, inst)) if op else []}
            frame_rows.append({**key, 'box': bsrc, 'n_gt': len(gts), 'n_pred': len(op), 'tp': len(pairs), 'fp': len(fp_idx),
                               'valid_depth_in_objects': float(np.mean([np.isfinite(depth[g]).mean() for g in gts])),
                               'fn': len(fn_idx), 'box_iou_tp': [bi for _, _, bi in pairs],
                               'fp_with_mask': {ms: int(sum(masks[ms][i] is not None and masks[ms][i].any() for i in fp_idx))
                                                for ms in MASK_SOURCES}})
            by_truth = {t: p for p, t, _ in pairs}
            for gi, g in enumerate(gts):
                ring = cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~g
                touching = bool(any((ring & o).any() for j, o in enumerate(gts) if j != gi))
                for msrc in MASK_SOURCES:
                    rec = {**key, 'box': bsrc, 'mask': msrc, 'touching': touching, 'area_px': int(g.sum())}
                    p = by_truth.get(gi)
                    if p is None:
                        rec.update(outcome='detector_miss', iou=0.0, dice=0.0, centroid_shift_mm=None)
                    else:
                        m = masks[msrc][p]
                        v = iou(g, m) if m is not None else 0.0
                        shift = None
                        if m is not None and v > 0.1:
                            c1, c2 = centroid3d(g, depth, intr, T), centroid3d(m, depth, intr, T)
                            shift = None if c1 is None or c2 is None else float(np.linalg.norm(c1 - c2) * 1000)
                        rec.update(outcome='ok' if v >= 0.5 else 'mask_fail', iou=v,
                                   dice=dice(g, m) if m is not None else 0.0, centroid_shift_mm=shift)
                    obj_rows.append(rec)
        if n_frames % 100 == 0:
            print(f'{n_frames} frames, {time.time() - t0:.0f}s', flush=True)
    meta = {'dataset': args.dataset, 'frames_seen': n_frames, 'skipped_no_table_or_objects': skipped,
            'runtime_s': round(time.time() - t0), 'weights': WEIGHTS, 'det_conf_operating': DET_CONF_OP,
            'det_conf_recorded': DET_CONF_RECORD, 'seg_conf': SEG_CONF, 'stride': args.stride}
    return obj_rows, frame_rows, scored, meta


def summarize(obj_rows, frame_rows, scored, meta):
    out = {'meta': meta, 'detection': {}, 'cells': {}, 'decomposition': {}}
    vd = [r['valid_depth_in_objects'] for r in frame_rows if r['box'] == 'gtbox']
    out['real_depth'] = {'frames': len(vd), 'valid_depth_fraction_in_objects_after_filter_mean': float(np.mean(vd)) if vd else None}
    for bsrc in BOX_SOURCES:
        fr = [r for r in frame_rows if r['box'] == bsrc]
        tp, fp, fn = (sum(r[k] for r in fr) for k in ('tp', 'fp', 'fn'))
        biou = [v for r in fr for v in r['box_iou_tp']]
        out['detection'][bsrc] = {'frames': len(fr), 'gt_objects': tp + fn, 'tp': tp, 'fp': fp, 'fn': fn,
                                  'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
                                  'fp_per_frame': fp / max(len(fr), 1), 'box_iou_tp_mean': float(np.mean(biou)) if biou else None,
                                  'ap50': ap50(scored.get(bsrc), tp + fn) if bsrc in scored else None,
                                  'fp_boxes_that_received_a_mask': {ms: sum(r['fp_with_mask'][ms] for r in fr) for ms in MASK_SOURCES}}
        for msrc in MASK_SOURCES:
            o = [r for r in obj_rows if r['box'] == bsrc and r['mask'] == msrc]
            if not o:
                continue
            for r in o:
                r['hit50'] = float(r['iou'] >= 0.5)
            cell = {'n_objects': len(o), **{k: cluster_boot(o, k) for k in ('iou', 'hit50', 'centroid_shift_mm')},
                    'outcomes': {k: sum(r['outcome'] == k for r in o) for k in ('ok', 'mask_fail', 'detector_miss')}}
            for name, sel in (('touching', [r for r in o if r['touching']]), ('isolated', [r for r in o if not r['touching']])):
                cell[name] = {'n_objects': len(sel), 'iou': cluster_boot(sel, 'iou'), 'hit50': cluster_boot(sel, 'hit50')} if sel else {'n_objects': 0}
            out['cells'][f'{bsrc}+{msrc}'] = cell
    # detector-induced vs segmentation-induced loss of mask IoU, per mask source
    for msrc in ('rule', 'learned'):
        g = out['cells'].get(f'gtbox+{msrc}')
        for bsrc in ('det', 'det_coco'):
            d, orc = out['cells'].get(f'{bsrc}+{msrc}'), out['cells'].get(f'{bsrc}+oracle')
            if not (g and d and orc):
                continue
            n = d['n_objects']
            out['decomposition'][f'{bsrc}+{msrc}'] = {
                'iou_end_to_end': d['iou']['mean'], 'iou_given_true_boxes': g['iou']['mean'],
                'iou_lost_to_segmentation (1 - IoU with true boxes)': 1 - g['iou']['mean'],
                'iou_lost_to_detector (IoU true boxes - IoU detected boxes)': g['iou']['mean'] - d['iou']['mean'],
                'objects_missed_by_detector': d['outcomes']['detector_miss'] / n,
                'objects_detected_but_mask_failed': d['outcomes']['mask_fail'] / n,
                'objects_ok': d['outcomes']['ok'] / n,
                'oracle_mask_with_these_boxes_iou': orc['iou']['mean']}
    by_sub = {}
    for r in obj_rows:
        if r['box'] in ('det', 'gtbox', 'segbox') and r['mask'] in ('learned', 'rule', 'oracle'):
            by_sub.setdefault((r['subset'], f"{r['box']}+{r['mask']}"), []).append(r)
    out['by_subset'] = {f'{s}|{c}': {'n_objects': len(v), 'iou': cluster_boot(v, 'iou'), 'hit50': cluster_boot(v, 'hit50')}
                        for (s, c), v in sorted(by_sub.items())}
    return out


def f2(b, pct=False):
    if not b:
        return 'n/a'
    fm = (lambda v: f'{100 * v:.0f}%') if pct else (lambda v: f'{v:.2f}')
    return f"{fm(b['mean'])} [{fm(b['ci95'][0])}, {fm(b['ci95'][1])}]"


def markdown(s):
    m = s['meta']
    name = {'ocid': 'OCID ARID10 + YCB10 (held out from all OCID training)', 'ycbv': 'YCB-Video BOP-19 test keyframes (never trained on)'}[m['dataset']]
    L = [f'# Detector -> mask cascade on REAL RGB-D: {name}', '',
         f"{m['frames_seen'] - m['skipped_no_table_or_objects']} frames evaluated ({m['skipped_no_table_or_objects']} skipped: no table plane or no object >= {MIN_OBJ_PX} px). "
         'Mask-level evaluation only: no object poses are used, so there is no 3D position or yaw error in this file. '
         'CIs resample whole sequences/scenes. Not pooled with any other dataset. '
         f"Valid depth inside object pixels after `clean_depth`: {100 * s['real_depth']['valid_depth_fraction_in_objects_after_filter_mean']:.1f}% (mean over frames).", '',
         '## Detection (class-agnostic, box IoU >= 0.5)', '',
         '| box source | GT objects | AP50 | precision | recall | false positives / frame | mean box IoU of TPs | FP boxes that got a learned mask | FP boxes that got a rule mask |',
         '|---|---|---|---|---|---|---|---|---|']
    for b, d in s['detection'].items():
        if b == 'gtbox':
            continue
        L.append(f"| {b} | {d['gt_objects']} | {'n/a' if d['ap50'] is None else f'{d['ap50']:.3f}'} | {d['precision']:.3f} | {d['recall']:.3f} | "
                 f"{d['fp_per_frame']:.2f} | {d['box_iou_tp_mean']:.3f} | {d['fp_boxes_that_received_a_mask']['learned']} | {d['fp_boxes_that_received_a_mask']['rule']} |")
    L += ['', f"Precision and recall at confidence >= {m['det_conf_operating']} (the cascade's operating point); AP50 over confidence >= {m['det_conf_recorded']}. "
          '`segbox` is the segmenter used as its own detector (single stage, confidence >= 0.25).', '',
          '## Mask quality per object (IoU = 0 when the detector missed the object)', '',
          '| box source + mask source | objects | mask IoU [95% CI] | recall at mask IoU >= 0.5 | ok / mask failed / detector missed | centroid shift mm (not a pose error) | touching: IoU | isolated: IoU |',
          '|---|---|---|---|---|---|---|---|']
    for c, v in s['cells'].items():
        o, cs = v['outcomes'], v['centroid_shift_mm']
        L.append(f"| {c} | {v['n_objects']} | {f2(v['iou'])} | {f2(v['hit50'], True)} | {o['ok']} / {o['mask_fail']} / {o['detector_miss']} | "
                 f"{'n/a' if not cs else f'{cs['mean']:.1f}'} | {f2(v['touching'].get('iou'))} | {f2(v['isolated'].get('iou'))} |")
    L += ['', '## Where the IoU is lost: detector vs segmentation', '',
          '| cascade | end-to-end IoU | IoU with true boxes | lost to segmentation | lost to the detector | objects missed by detector | detected but mask failed | ok | oracle mask behind these boxes |',
          '|---|---|---|---|---|---|---|---|---|']
    for c, d in s['decomposition'].items():
        L.append(f"| {c} | {d['iou_end_to_end']:.2f} | {d['iou_given_true_boxes']:.2f} | {d['iou_lost_to_segmentation (1 - IoU with true boxes)']:.2f} | "
                 f"{d['iou_lost_to_detector (IoU true boxes - IoU detected boxes)']:.2f} | {100 * d['objects_missed_by_detector']:.0f}% | "
                 f"{100 * d['objects_detected_but_mask_failed']:.0f}% | {100 * d['objects_ok']:.0f}% | {d['oracle_mask_with_these_boxes_iou']:.2f} |")
    L += ['', '"Lost to segmentation" is what the mask source loses even with perfect boxes; "lost to the detector" is the extra loss '
          'when the same mask source is put behind detected boxes. The oracle-mask column is the ceiling a perfect segmenter '
          'would reach behind these boxes (it equals the detector recall).', '', '## By subset', '',
          '| subset | cell | objects | IoU | recall IoU >= 0.5 |', '|---|---|---|---|---|']
    for k, v in s['by_subset'].items():
        sub, c = k.split('|')
        L.append(f"| {sub} | {c} | {v['n_objects']} | {f2(v['iou'])} | {f2(v['hit50'], True)} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=('ocid', 'ycbv'), required=True)
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--stride', type=int, default=None, help='frame stride (default: 2 for OCID, 1 for YCB-Video)')
    a = ap.parse_args()
    a.stride = a.stride or (2 if a.dataset == 'ocid' else 1)
    outdir = REPO / 'outputs' / 'metrics' / 'cascade_real'
    outdir.mkdir(parents=True, exist_ok=True)
    jp = outdir / f'{a.dataset}_{a.tag}.json'
    if jp.exists():
        sys.exit(f'{jp} exists; choose a new --tag')
    for w in WEIGHTS.values():
        if not (REPO / w).exists():
            sys.exit(f'missing weights {w}')
    obj_rows, frame_rows, scored, meta = run(a)
    s = summarize(obj_rows, frame_rows, scored, meta)
    jp.write_text(json.dumps(s, indent=1, default=float))
    (outdir / f'{a.dataset}_{a.tag}_raw.json').write_text(json.dumps({'objects': obj_rows, 'frames': frame_rows}, default=float))
    (outdir / f'{a.dataset}_{a.tag}.md').write_text(markdown(s))
    print('wrote', jp)


if __name__ == '__main__':
    main()

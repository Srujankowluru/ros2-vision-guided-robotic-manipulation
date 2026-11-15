#!/usr/bin/env python3
"""Aggregate evaluation of the pick-and-place system.

Sections (each one reports ``status: measured`` with its data source, or
``status: not_run`` with the reason - nothing is filled in by assumption):

  detection            Ultralytics val metrics + per-box confidence on held-out renders
  localization_offline detector + depth localizer on held-out renders vs Gazebo ground truth,
                       compared with the naive "deproject the 2D box centre" approach
  localization_live    localizer output in the running pipeline vs Gazebo ground truth
                       (from outputs/metrics/pick_place_trials.json)
  reachability         workspace pre-check on ground-truth positions + MoveIt IK in trials
  motion_planning      per-stage MoveIt planning success / time in trials
  pick_and_place       completion rate in trials (vision verifier and ground truth)

Outputs: outputs/metrics/evaluation_results.json,
         outputs/figures/localization_visualization.png,
         outputs/figures/trajectory_visualization.png (only if trials with trajectories exist)
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'robot_ws/src/vision_manipulation'))
import yaml  # noqa: E402

from vision_manipulation import localization as L  # noqa: E402
from vision_manipulation.detection import Detection  # noqa: E402
from vision_manipulation.geometry import (CameraIntrinsics, apply_transform, check_reachability,  # noqa: E402
                                          deproject, depth_to_metres, invert_transform, project)

DATA = REPO / 'data/pick_place_yolo'
TUNED = REPO / 'models/pick_place_yolo11n.pt'
TRIALS = REPO / 'outputs/metrics/pick_place_trials.json'
FIG = REPO / 'outputs/figures'
MET = REPO / 'outputs/metrics'
CLASSES = ['red_cube', 'green_cube', 'blue_cube']
COLORS = {'red_cube': 'tab:red', 'green_cube': 'tab:green', 'blue_cube': 'tab:blue'}


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None
    return {'n': int(v.size), 'mean': float(v.mean()), 'median': float(np.median(v)),
            'p95': float(np.percentile(v, 95)), 'max': float(v.max())}


def mm(s):
    return None if s is None else {k: (round(v * 1000, 2) if k != 'n' else v) for k, v in s.items()}


def load_cfg():
    cfg = yaml.safe_load((REPO / 'robot_ws/src/vision_manipulation/config/pick_place.yaml').read_text())
    shared = cfg['/**']['ros__parameters']
    loc = cfg['object_localizer']['ros__parameters']
    lc = L.LocalizerConfig(
        **{k: float(loc[k]) for k in ('min_depth_m', 'max_depth_m', 'bbox_shrink',
                                      'min_valid_depth_fraction', 'min_bbox_px', 'min_confidence',
                                      'support_plane_z', 'support_plane_margin_m',
                                      'min_reach_m', 'max_reach_m')},
        object_sizes_m=dict(zip(shared['object_classes'], shared['object_sizes_m'])),
        workspace_min=tuple(loc['workspace_min']), workspace_max=tuple(loc['workspace_max']))
    return lc, shared, cfg


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def val_samples():
    for img in sorted((DATA / 'images/val').glob('*.png')):
        meta = np.load(DATA / 'meta/val' / f'{img.stem}.npz')
        w, h = int(meta['width']), int(meta['height'])
        boxes = []
        for line in (DATA / 'labels/val' / f'{img.stem}.txt').read_text().splitlines():
            if line:
                c, cx, cy, bw, bh = map(float, line.split())
                boxes.append((CLASSES[int(c)], ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                                (cx + bw / 2) * w, (cy + bh / 2) * h)))
        yield img, meta, boxes


def eval_detection(device):
    if not (TUNED.exists() and (DATA / 'dataset.yaml').exists()):
        return {'status': 'not_run', 'reason': 'fine-tuned weights or simulated dataset missing'}, None
    from ultralytics import YOLO

    from vision_manipulation.detection import YoloDetector
    m = YOLO(str(TUNED)).val(data=str(DATA / 'dataset.yaml'), split='val', device=device, plots=False,
                             verbose=False, project=str(REPO / 'data/runs'), name='evaluate', exist_ok=True)
    det = YoloDetector(TUNED, confidence=0.25, device=device)
    tp_conf, fp, fn, per_image = [], 0, 0, {}
    for img_path, _, gts in val_samples():
        dets = det.detect(cv2.imread(str(img_path)))
        per_image[img_path.stem] = dets
        used = set()
        for label, box in gts:
            cands = [(iou(box, (d.x1, d.y1, d.x2, d.y2)), i) for i, d in enumerate(dets)
                     if d.label == label and i not in used]
            best = max(cands, default=(0, None))
            if best[0] >= 0.5 and dets[best[1]].confidence >= 0.5:
                used.add(best[1])
                tp_conf.append(dets[best[1]].confidence)
            else:
                fn += 1
        fp += sum(1 for i, d in enumerate(dets) if i not in used and d.confidence >= 0.5)
    n_gt = len(tp_conf) + fn
    res = {
        'status': 'measured', 'source': 'held-out Gazebo renders (data/pick_place_yolo/images/val)',
        'weights': TUNED.name, 'images': len(per_image), 'ground_truth_boxes': n_gt,
        'precision': float(m.box.mp), 'recall': float(m.box.mr),
        'mAP50': float(m.box.map50), 'mAP50_95': float(m.box.map),
        'at_conf_0.5_iou_0.5': {'true_positives': len(tp_conf), 'false_negatives': fn,
                                'false_positives': fp,
                                'recall': len(tp_conf) / n_gt if n_gt else None,
                                'precision': len(tp_conf) / (len(tp_conf) + fp) if tp_conf or fp else None},
        'true_positive_confidence': stats(tp_conf),
        'caveat': 'Same simulated scene/lighting as training; real-camera performance not measured.',
    }
    examples = MET / 'detection_examples.json'
    if examples.exists():
        bus = [r for r in json.loads(examples.read_text())['results'] if r['image'].endswith('bus.jpg')]
        if bus:
            res['coco_pretrained_on_bus_jpg'] = [(d['label'], d['confidence']) for d in bus[0]['detections']]
    return res, per_image


def eval_localization_offline(per_image, lcfg):
    if per_image is None:
        return {'status': 'not_run', 'reason': 'detection evaluation not available'}, None
    errs, errs_xy, errs_z, naive, oracle = [], [], [], [], []
    status = Counter()
    vis = []
    for img_path, meta, gts in val_samples():
        intr = CameraIntrinsics.from_k(meta['k'], int(meta['width']), int(meta['height']))
        T = meta['T_base_camera']
        depth = depth_to_metres(meta['depth'], str(meta['depth_encoding']))
        gt = json.loads(str(meta['ground_truth']))
        for label, box in gts:     # oracle boxes: isolates localization from detection errors
            r = L.localize_detection(Detection(label, 1.0, *box), depth, intr, T, lcfg)
            if r.position is not None:
                oracle.append(float(np.linalg.norm(r.position - gt[label]['position'])))
        for d in per_image[img_path.stem]:
            if d.confidence < lcfg.min_confidence or d.label not in gt:
                continue
            r = L.localize_detection(d, depth, intr, T, lcfg)
            status[r.status] += 1
            g = np.asarray(gt[d.label]['position'])
            u, v = d.center
            z = depth[int(v), int(u)]
            if np.isfinite(z):
                naive.append(float(np.linalg.norm(apply_transform(T, deproject(u, v, z, intr))[0] - g)))
            if r.position is None:
                continue
            e = r.position - g
            errs.append(float(np.linalg.norm(e)))
            errs_xy.append(float(np.hypot(e[0], e[1])))
            errs_z.append(float(abs(e[2])))
            vis.append((img_path, d.label, g, r.position, intr, T))
    res = {
        'status': 'measured',
        'source': 'fine-tuned YOLO boxes + simulated (ideal, noise-free) Gazebo depth on held-out renders',
        'method': 'back-project box depth pixels to the robot frame, drop table-plane points, '
                  'minimum-area rectangle of the object footprint gives x, y, yaw; '
                  'z = top surface (95th percentile) - known height / 2',
        'localization_status_counts': dict(status),
        'error_note': 'errors cover every detection with a position estimate, including those '
                      'later rejected as UNREACHABLE (reach is checked after estimation)',
        'error_3d_mm': mm(stats(errs)), 'error_xy_mm': mm(stats(errs_xy)), 'error_z_mm': mm(stats(errs_z)),
        'oracle_box_error_3d_mm': mm(stats(oracle)),
        'naive_bbox_centre_error_3d_mm': mm(stats(naive)),
        'caveat': 'Simulated depth has no noise, holes or multipath; real-sensor errors will be larger.',
    }
    return res, (vis, errs, naive)


def eval_reachability(lcfg, trials):
    pts = []
    for _, meta, _ in val_samples():
        pts += [v['position'] for v in json.loads(str(meta['ground_truth'])).values()]
    ok = [check_reachability(p, lcfg.workspace_min, lcfg.workspace_max, lcfg.min_reach_m,
                             lcfg.max_reach_m)[0] for p in pts]
    res = {'status': 'measured' if pts else 'not_run',
           'workspace_precheck': {'positions': len(pts), 'pass_rate': float(np.mean(ok)) if ok else None,
                                  'source': 'ground-truth positions of held-out renders'}}
    ik = defaultdict(list)
    for t in trials or []:
        for k, v in (t['report'].get('reachability') or {}).items():
            ik[k].append(bool(v))
    if ik:
        res['moveit_ik'] = {k: {'checks': len(v), 'reachable_rate': float(np.mean(v))} for k, v in ik.items()}
        res['moveit_ik']['source'] = 'MoveIt /compute_ik (collision-aware) during trials'
    else:
        res['moveit_ik'] = {'status': 'not_run', 'reason': 'no pick-and-place trials recorded'}
    return res


def eval_trials(trials):
    if not trials:
        nr = {'status': 'not_run', 'reason': f'{TRIALS.relative_to(REPO)} not found - run '
                                             'scripts/run_pick_place_trials.py with the full stack'}
        return nr, nr, nr
    stage = defaultdict(lambda: {'attempts': 0, 'planning_success': 0, 'execution_success': 0,
                                 'planning_time_s': []})
    for t in trials:
        for s in t['report'].get('stages', []):
            if s['type'] in ('ompl', 'cartesian'):
                st = stage[s['stage']]
                st['attempts'] += 1
                st['planning_success'] += bool(s.get('planning_success'))
                st['execution_success'] += bool(s.get('execution_success'))
                st['planning_time_s'].append(s.get('planning_time_s'))
    planning = {'status': 'measured',
                'source': 'MoveIt 2 move_group (OMPL RRTConnect + Cartesian paths) '
                          'executed on Gazebo ros2_control',
                'stages': {k: {**{kk: vv for kk, vv in v.items() if kk != 'planning_time_s'},
                               'planning_time_s': stats(v['planning_time_s'])} for k, v in stage.items()}}
    attempts = sum(v['attempts'] for v in stage.values())
    planning['overall_planning_success_rate'] = (sum(v['planning_success'] for v in stage.values())
                                                 / attempts if attempts else None)
    live = [v for t in trials for v in t.get('localization', {}).values()]
    loc_live = {'status': 'measured' if live else 'not_run',
                'source': 'running object_localizer vs Gazebo ground truth before each trial',
                'error_3d_mm': mm(stats([v['error_m'] for v in live])),
                'error_xy_mm': mm(stats([v['error_xy_m'] for v in live])),
                'error_z_mm': mm(stats([v['error_z_m'] for v in live]))}
    negative = [t for t in trials if t.get('negative_unreachable_test')]
    trials = [t for t in trials if not t.get('negative_unreachable_test')]
    n = len(trials)
    rate = lambda f: sum(bool(f(t)) for t in trials) / n  # noqa: E731
    failures = Counter(t['report'].get('failure', 'none').split(':')[0] for t in trials
                       if not t['report'].get('success'))
    pnp = {'status': 'measured', 'source': 'Gazebo simulation, outputs/metrics/pick_place_trials.json',
           'trials': n,
           'completion_rate_vision_verifier': rate(lambda t: t['report'].get('success')),
           'completion_rate_ground_truth': rate(lambda t: t.get('gt_success')),
           'motion_sequence_completed_rate': rate(lambda t: t['report'].get('motion_success')),
           'grasp_detected_rate': rate(lambda t: t['report'].get('grasp_detected')),
           'placement_error_xy_mm_ground_truth': mm(stats([t.get('gt_placement_error_xy_m')
                                                           for t in trials])),
           'mean_trial_time_s': float(np.mean([t['wall_time_s'] for t in trials])),
           'failure_reasons': dict(failures),
           'unreachable_target_tests': [
               {'target_world': t['layout_world'][t['target_class']],
                'arm_moved': any(s['type'] != 'gripper' for s in t['report'].get('stages', [])),
                'reported_failure': t['report'].get('failure')} for t in negative],
           'caveat': 'Simulation only. Grasp held by a Gazebo DetachableJoint once the fingers have closed '
                     'on the object; friction-based holding is not evaluated. No real robot was used.'}
    return planning, loc_live, pnp


def plot_localization(vis_data, lcfg, shared):
    vis, errs, naive = vis_data
    fig = plt.figure(figsize=(16, 5.2))
    # (a) image with projected ground-truth and estimated centres
    ax = fig.add_subplot(1, 3, 1)
    img_path = vis[0][0]
    ax.imshow(cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB))
    for p, label, g, est, intr, T in vis:
        if p != img_path:
            continue
        Tinv = invert_transform(T)
        (ug, vg), = project(apply_transform(Tinv, g), intr)[0]
        (ue, ve), = project(apply_transform(Tinv, est), intr)[0]
        ax.plot(ug, vg, 'o', mfc='none', mec='yellow', ms=12, mew=2)
        ax.plot(ue, ve, 'x', color='black', ms=9, mew=2)
        ax.annotate(f'{label}: {1000 * np.linalg.norm(est - g):.1f} mm', (ue, ve), xytext=(8, -10),
                    textcoords='offset points', fontsize=8, color='black',
                    bbox=dict(fc='white', alpha=0.7, lw=0))
    ax.set_title('Held-out render: ground-truth centre (o) vs estimate (x)', fontsize=9)
    ax.axis('off')
    # (b) top-down robot frame
    ax = fig.add_subplot(1, 3, 2)
    ax.add_patch(plt.Rectangle((0.15, -0.6), 0.9, 1.2, fc='wheat', ec='k', alpha=0.5, label='table'))
    px, py, _ = shared['place_position']
    ax.add_patch(plt.Rectangle((px - 0.06, py - 0.06), 0.12, 0.12, fc='white', ec='k', label='place zone'))
    th = np.linspace(-np.pi / 2, np.pi / 2, 100)
    ax.plot(lcfg.max_reach_m * np.cos(th), lcfg.max_reach_m * np.sin(th), 'k--', lw=1, label='reach limit')
    scale = 10.0
    for _, label, g, est, _, _ in vis:
        ax.plot(g[0], g[1], 'o', color=COLORS.get(label, 'k'), ms=4)
        ax.annotate('', xy=(g[0] + scale * (est[0] - g[0]), g[1] + scale * (est[1] - g[1])),
                    xytext=(g[0], g[1]), arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.plot(0, 0, 'ks', ms=8, label='robot base')
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.65, 0.65)
    ax.set_xlabel('x [m] (base_link)')
    ax.set_ylabel('y [m] (base_link)')
    ax.set_title(f'Ground-truth positions; arrows = xy error x{scale:.0f}', fontsize=9)
    ax.legend(fontsize=7, loc='lower left')
    # (c) error histogram vs naive baseline
    ax = fig.add_subplot(1, 3, 3)
    bins = np.linspace(0, max(np.percentile(naive, 98), max(errs)) * 1000, 30)
    ax.hist(np.asarray(naive) * 1000, bins=bins, alpha=0.6, label='naive: deproject 2D box centre')
    ax.hist(np.asarray(errs) * 1000, bins=bins, alpha=0.8,
            label='ours: depth points, footprint + top surface')
    ax.set_xlabel('3D position error [mm]')
    ax.set_ylabel('detections')
    ax.set_title(f'Localization error (median ours {1000 * np.median(errs):.1f} mm, '
                 f'naive {1000 * np.median(naive):.1f} mm)', fontsize=9)
    ax.legend(fontsize=8)
    fig.suptitle('Object localization in the robot frame (simulated depth, held-out renders)', fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / 'localization_visualization.png', dpi=110)
    plt.close(fig)


def plot_trajectory(trials, shared):
    trial = next((t for t in trials if t['report'].get('success')), None) or \
        next((t for t in trials if any('trajectory' in s for s in t['report'].get('stages', []))), None)
    if trial is None:
        return None
    stages = [s for s in trial['report']['stages'] if 'trajectory' in s]
    fig = plt.figure(figsize=(15, 5.5))
    ax = fig.add_subplot(1, 2, 1)
    t_off = 0.0
    names = stages[0]['trajectory']['joint_names']
    series = defaultdict(lambda: ([], []))
    for s in stages:
        tr = s['trajectory']
        for j, n in enumerate(tr['joint_names']):
            xs, ys = series[n]
            xs += [t_off + t for t in tr['time_from_start']]
            ys += [p[j] for p in tr['positions']]
        dur = tr['time_from_start'][-1] if tr['time_from_start'] else 0.0
        ax.axvspan(t_off, t_off + dur, alpha=0.06, color='k' if s['type'] == 'ompl' else 'tab:orange')
        ax.text(t_off + dur / 2, 3.3, s['stage'].replace('_', '\n'), ha='center', fontsize=6)
        t_off += dur
    for n in names:
        ax.plot(*series[n], label=n.replace('_joint', ''))
    ax.set_xlabel('planned time [s] (stages concatenated; gripper actions omitted)')
    ax.set_ylabel('joint position [rad]')
    ax.set_ylim(-3.6, 3.8)
    ax.legend(fontsize=7, ncol=3, loc='lower left')
    ax.set_title('Planned joint trajectories (grey = OMPL, orange = Cartesian)', fontsize=9)
    ax = fig.add_subplot(1, 2, 2, projection='3d')
    cmap = plt.get_cmap('tab10')
    for i, s in enumerate(stages):
        p = np.asarray(s.get('tcp_path') or [])
        if len(p):
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=cmap(i % 10), lw=2, label=s['stage'])
    tgt = trial['report'].get('target', {}).get('position')
    if tgt:
        ax.scatter(*tgt, color=COLORS.get(trial['target_class'], 'r'), s=60, marker='s',
                   label='target (est.)')
    px, py, pz = shared['place_position']
    ax.scatter(px, py, pz + 0.025, color='k', s=60, marker='^', label='place location')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.legend(fontsize=6, loc='upper left')
    ok = 'verified success' if trial['report'].get('success') else 'not verified'
    ax.set_title(f"TCP path, trial {trial['trial']} ({trial['target_class']}, {ok})", fontsize=9)
    fig.suptitle('MoveIt 2 pick-and-place trajectory (Gazebo simulation)', fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / 'trajectory_visualization.png', dpi=110)
    plt.close(fig)
    return trial['trial']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)
    lcfg, shared, _ = load_cfg()
    trials = json.loads(TRIALS.read_text())['trials'] if TRIALS.exists() else None

    detection, per_image = eval_detection(args.device)
    loc_off, vis_data = eval_localization_offline(per_image, lcfg)
    planning, loc_live, pnp = eval_trials(trials)
    results = {
        'detection': detection,
        'localization_offline': loc_off,
        'localization_live': loc_live,
        'reachability': eval_reachability(lcfg, trials),
        'motion_planning': planning,
        'pick_and_place': pnp,
        'figures': {},
    }
    if vis_data and vis_data[0]:
        plot_localization(vis_data, lcfg, shared)
        results['figures']['localization_visualization'] = 'outputs/figures/localization_visualization.png'
    if trials:
        k = plot_trajectory(trials, shared)
        if k is not None:
            results['figures']['trajectory_visualization'] = (
                f'outputs/figures/trajectory_visualization.png (trial {k})')
    if (FIG / 'detection_examples.png').exists():
        results['figures']['detection_examples'] = 'outputs/figures/detection_examples.png'
    (MET / 'evaluation_results.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

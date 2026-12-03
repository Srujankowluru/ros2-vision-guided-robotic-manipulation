#!/usr/bin/env python3
"""Compare four ways of localizing a cube on SYNTHETIC ray-cast RGB-D scenes with controlled noise and occlusion.

    python scripts/evaluate_perception.py [--scenes 150] [--stability-scenes 30] [--out outputs/metrics/perception_synthetic_eval.json]

NOT Gazebo and NOT a real sensor: the scenes are rendered by `vision_manipulation.synthetic_scene` and the noise
levels are assumptions (see `evaluation.NOISE_LEVELS`). The "gtmask" variants use ground-truth masks with a
randomly eroded or dilated boundary, standing in for a segmenter that does not exist in this repository; the
"heuristic" variants use `DepthTableMask`, a classical foreground rule. What the numbers support: how the
estimators rank under these conditions. What they do not support: any claim about real-camera accuracy or grasp
success.

Methods: A box centre + depth | B mask + depth centroid | C mask + point cloud + geometric fit (with uncertainty) |
D the estimator the repository already had (box + depth points + min-area rectangle).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'robot_ws' / 'src' / 'vision_manipulation'))
sys.path.insert(0, str(REPO / 'tests'))
from synthetic import workcell_camera  # noqa: E402

from vision_manipulation import evaluation as E  # noqa: E402
from vision_manipulation.synthetic_scene import render  # noqa: E402


def run(args):
    intr, T = workcell_camera()
    results = {'config': {'scenes_per_noise': args.scenes, 'stability_scenes': args.stability_scenes,
                          'stability_repeats': args.repeats, 'seed': args.seed,
                          'noise_levels': {k: v.__dict__ for k, v in E.NOISE_LEVELS.items()},
                          'data': 'synthetic ray-cast boxes on a table; assumed noise; NOT Gazebo, NOT a real sensor'},
               'by_noise': {}}
    t0 = time.time()
    for ni, (noise_name, noise) in enumerate(E.NOISE_LEVELS.items()):
        rng = np.random.default_rng(args.seed + 1000 * ni)
        rows = {m: [] for m in E.METHODS}
        buckets, vis, decisions, sigma_cov, stab = [], [], {'gt': [], 'heuristic': []}, [], {m: [] for m in E.METHODS}
        for s in range(args.scenes):
            scene = E.sample_scene(rng, s)
            frame = render(intr, T, scene.objects, noise=noise, rng=rng)
            vf = frame.visible_fraction(0)
            vis.append(vf)
            buckets.append(E.occlusion_bucket(vf))
            res = E.run_methods(frame, intr, T, rng)
            for m in E.METHODS:
                rows[m].append(E.errors(res[m], scene.objects[0]))
            c = res['C_mask_pointcloud_gtmask']
            if c.ok:
                e = E.errors(c, scene.objects[0])
                sigma_cov.append((e['xy_mm'] / 1000.0, c.sigma_xy))
            for src in ('gt', 'heuristic'):
                dec = E.pipeline_decision(frame, intr, T, np.random.default_rng(s), masks_from=src)
                e = E.errors(dec['result'], scene.objects[0]) if 'result' in dec else None
                decisions[src].append({'decision': dec['decision'], 'xy_mm': None if e is None else e['xy_mm'],
                                       'bucket': buckets[-1]})
            if s < args.stability_scenes:  # same geometry, fresh sensor noise
                per = {m: [] for m in E.METHODS}
                for k in range(args.repeats):
                    f2 = render(intr, T, scene.objects, noise=noise, rng=np.random.default_rng(args.seed + 7919 * (k + 1) + s))
                    r2 = E.run_methods(f2, intr, T, np.random.default_rng(s))
                    for m in E.METHODS:
                        if r2[m].ok:
                            per[m].append(np.asarray(r2[m].position))
                for m in E.METHODS:
                    if len(per[m]) >= 3:
                        stab[m].append(float(np.sqrt(np.mean(np.var(np.stack(per[m]), axis=0))) * 1000))
        out = {'occlusion_bucket_counts': {b: buckets.count(b) for b in E.OCCLUSION_BUCKETS},
               'target_visible_fraction_mean': float(np.mean(vis)), 'methods': {}}
        for m in E.METHODS:
            out['methods'][m] = {'all': E.summarize_errors(rows[m], len(rows[m])),
                                 'stability_rms_mm_mean': float(np.mean(stab[m])) if stab[m] else None,
                                 'stability_scenes': len(stab[m])}
            for b in E.OCCLUSION_BUCKETS:
                idx = [i for i, bb in enumerate(buckets) if bb == b]
                out['methods'][m][b] = E.summarize_errors([rows[m][i] for i in idx], len(idx)) if idx else None
        # uncertainty calibration of method C (gt masks): does error stay within 2 sigma?
        if sigma_cov:
            err, sig = np.array(sigma_cov).T
            out['uncertainty_C'] = {'n': len(err), 'frac_error_within_2sigma': float((err <= 2 * sig).mean()),
                                    'median_sigma_mm': float(np.median(sig) * 1000),
                                    'corr_error_sigma': float(np.corrcoef(err, sig)[0, 1]) if len(err) > 2 and sig.std() > 0 else None}
        # decision stage: the full pipeline, with perturbed ground-truth masks and with its own heuristic masks
        out['decision'] = {}
        for src, dl in decisions.items():
            dd = {d: sum(x['decision'] == d for x in dl) for d in ('accept', 'reobserve', 'reject')}
            acc = [x for x in dl if x['decision'] == 'accept' and x['xy_mm'] is not None]
            dd['accepted_n'] = len(acc)
            dd['accepted_xy_error_gt_10mm'] = sum(x['xy_mm'] > 10 for x in acc)
            dd['accepted_xy_error_gt_25mm_jaw_slack'] = sum(x['xy_mm'] > 25 for x in acc)
            dd['by_bucket'] = {b: {d: sum(1 for x in dl if x['bucket'] == b and x['decision'] == d)
                                   for d in ('accept', 'reobserve', 'reject')} for b in E.OCCLUSION_BUCKETS}
            out['decision'][src] = dd
        base = [r for r in rows['D_box_points_existing'] if r is not None]
        out['baseline_D_accept_everything'] = {'n': len(base), 'xy_error_gt_10mm': int(sum(r['xy_mm'] > 10 for r in base)),
                                               'xy_error_gt_25mm_jaw_slack': int(sum(r['xy_mm'] > 25 for r in base))}
        results['by_noise'][noise_name] = out
        print(f'[{noise_name}] done in {time.time() - t0:.0f}s', flush=True)
    results['runtime_s'] = round(time.time() - t0, 1)
    return results


def markdown(res: dict) -> str:
    L = ['# Localization comparison (synthetic, NOT Gazebo, NOT a real sensor)', '',
         f"Scenes per noise level: {res['config']['scenes_per_noise']}. Error = distance between the estimated and true box centre "
         f"(mm); yaw error is modulo 90 deg. 'gtmask' = ground-truth mask with a perturbed boundary; 'heuristic' = depth/table foreground rule.", '']
    for noise, o in res['by_noise'].items():
        L += [f'## noise: {noise}', '', f"occlusion buckets (target pixel visibility): {o['occlusion_bucket_counts']}", '',
              '| method | poses | 3D err mean [95% CI] | median | p95 | within 10 mm | yaw median / p95 (deg) | stability RMS (mm) | heavy-occlusion median 3D err |',
              '|---|---|---|---|---|---|---|---|---|']
        for m, v in o['methods'].items():
            a = v['all']
            if a.get('n_with_pose', 0) == 0:
                L.append(f'| {m} | 0 | | | | | | | |')
                continue
            ci = a['pos_mm_mean_ci95']
            h = v['heavy']
            hv = f"{h['pos_mm_median']:.1f} (n={h['n_with_pose']})" if h and h.get('n_with_pose') else 'n/a'
            st = f"{v['stability_rms_mm_mean']:.2f}" if v['stability_rms_mm_mean'] is not None else 'n/a'
            L.append(f"| {m} | {a['n_with_pose']}/{a['n_scenes']} | {a['pos_mm_mean']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | {a['pos_mm_median']:.1f} | "
                     f"{a['pos_mm_p95']:.1f} | {a['within_10mm_xy_of_all_scenes']:.0%} | {a['yaw_deg_median']:.1f} / {a['yaw_deg_p95']:.1f} | {st} | {hv} |")
        u = o.get('uncertainty_C')
        if u:
            L += ['', f"Method C uncertainty: median sigma {u['median_sigma_mm']:.1f} mm; error within 2 sigma in {u['frac_error_within_2sigma']:.0%} of {u['n']} cases; "
                      f"error/sigma correlation {u['corr_error_sigma'] if u['corr_error_sigma'] is None else round(u['corr_error_sigma'], 2)}."]
        b = o['baseline_D_accept_everything']
        L += ['', '| decision stage | accept | reobserve | reject | accepted with xy error > 10 mm | accepted with error > 25 mm (jaw slack) |', '|---|---|---|---|---|---|']
        for src, d in o['decision'].items():
            L.append(f"| pipeline, {src} masks | {d['accept']} | {d['reobserve']} | {d['reject']} | {d['accepted_xy_error_gt_10mm']} of {d['accepted_n']} | "
                     f"{d['accepted_xy_error_gt_25mm_jaw_slack']} of {d['accepted_n']} |")
        L += [f"| baseline D, act on every pose | {b['n']} | 0 | 0 | {b['xy_error_gt_10mm']} of {b['n']} | {b['xy_error_gt_25mm_jaw_slack']} of {b['n']} |", '']
    return '\n'.join(L)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenes', type=int, default=150)
    ap.add_argument('--stability-scenes', type=int, default=30)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(REPO / 'outputs' / 'metrics' / 'perception_synthetic_eval.json'))
    a = ap.parse_args()
    result = run(a)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    out.with_suffix('.md').write_text(markdown(result))
    print(markdown(result))

#!/usr/bin/env python3
"""Closed-loop Gazebo pick-and-place trials for comparing localization methods (SIMULATION ONLY).

The stack must already be running with the method under test:
    scripts/start_stack.sh all                                    # localization_method from pick_place.yaml (baseline)
    LOCALIZATION_METHOD=pointcloud scripts/start_stack.sh all     # the point-cloud estimator, gated (object_localizer.py)
    python scripts/run_closed_loop_trials.py --tag baseline_v1
    python scripts/run_closed_loop_trials.py --tag pointcloud_v1

The method is read from the running object_localizer, not from the command line. Layouts are generated from --seed
only, so every method sees the same scenes, in the same order. Scenarios:
  nominal      three cubes, randomly placed >= 12 cm apart (the original 18-trial protocol)
  touching     the target with another cube flush against one face (0-2 mm gap)
  stacked      the target resting on top of another cube (its centre 7.5 cm above the table)
  unreachable  the target in camera view but 0.91 m from the base axis (beyond max_reach_m)
Per trial: the published estimate and its error against Gazebo ground truth, the localizer's perception report
(pointcloud mode: decision, source, both estimates, which are also scored against ground truth), the controller
report (trajectories dropped), the final ground-truth pose, a failure category, and an MP4 of the scene camera.
Ground truth is used for scoring only; nothing here feeds back into the pipeline.
Output: outputs/metrics/closed_loop/trials_<tag>.json (refuses to overwrite); videos in data/runs/closed_loop/<tag>/.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pick_place_trials import CLASSES, PLACE_WORLD, SIZE, TrialRunner, random_layout  # noqa: E402
from sim_tools import TABLE_Z_WORLD, release_all_objects, set_model_pose  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PLAN = (('nominal', 18), ('touching', 6), ('stacked', 6), ('unreachable', 2))


class ClosedLoopRunner(TrialRunner):
    def __init__(self):
        super().__init__()
        self.report = None
        self.rejected = None
        self.frame = None
        self.create_subscription(String, '/vision/perception_report', lambda m: setattr(self, 'report', json.loads(m.data)), 5)
        self.create_subscription(String, '/vision/rejected_objects', lambda m: setattr(self, 'rejected', json.loads(m.data)), 5)
        self.create_subscription(Image, '/camera/image', self.on_image, 2)
        self.param_client = self.create_client(GetParameters, '/object_localizer/get_parameters')
        self.writer, self.caption = None, ''

    def localizer_params(self, names):
        if not self.param_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('object_localizer parameter service unavailable')
        res = self.spin_until(self.param_client.call_async(GetParameters.Request(names=names)), 5.0)
        out = {}
        for n, v in zip(names, res.values):
            out[n] = {1: v.bool_value, 2: v.integer_value, 3: v.double_value, 4: v.string_value}.get(v.type)
        return out

    def on_image(self, msg):
        if self.writer is None:
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else img.copy()
        for i, line in enumerate(self.caption.split('\n')):
            cv2.putText(img, line, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, line, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(img)

    def place_and_verify(self, lay, scen, target, tol=0.01, attempts=3):
        """Teleport the cubes and confirm from ground truth that every cube is where the layout says (scoring only).
        Under heavy CPU load a set_pose request can time out and leave a cube where the previous trial left it."""
        want = {}
        for name, (x, y, yaw) in lay.items():
            z = TABLE_Z_WORLD + SIZE / 2 + 0.001 + ((SIZE + 0.001) if scen == 'stacked' and name == target else 0.0)
            want[name] = (x, y, z, yaw)
        bad = list(want)
        for attempt in range(attempts):
            for name in bad:
                set_model_pose(name, *want[name][:3], want[name][3], timeout_ms=5000)
            self.spin_for(1.5)
            bad = []
            for name, (x, y, z, _) in want.items():
                msg = self.gt.get(name)
                p = None if msg is None else msg.pose.position
                if p is None or np.hypot(p.x - x, p.y - y) > tol or abs(p.z - z) > tol:
                    bad.append(name)
            if not bad:
                return True, attempt + 1, []
        return False, attempts, bad

    def wait_for_perception(self, after_ns, pointcloud, timeout=20.0):
        """Latest objects (and, in pointcloud mode, the perception report) computed from a frame stamped after `after_ns`."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            objs_ok = self.objects is not None and Time.from_msg(self.objects.header.stamp).nanoseconds > after_ns
            rep_ok = not pointcloud or (self.report is not None and self.report.get('stamp_ns', 0) > after_ns)
            if objs_ok and rep_ok:
                return True
        return False

    def start_video(self, path):
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 8.0, (640, 480))

    def stop_video(self):
        if self.writer is not None:
            self.writer.release()
        self.writer = None


def scenario_layout(rng, scenario, target):
    others = [c for c in CLASSES if c != target]
    if scenario == 'nominal':
        return random_layout(rng, target), {}
    if scenario == 'unreachable':
        lay = random_layout(rng, target)
        lay[target] = (0.82, 0.40, 0.0)
        return lay, {}
    for _ in range(500):
        x, y, yaw = rng.uniform(0.40, 0.62), rng.uniform(-0.30, 0.10), rng.uniform(-np.pi / 4, np.pi / 4)
        if np.hypot(x - PLACE_WORLD[0], y - PLACE_WORLD[1]) > 0.22:
            break
    lay = {target: (x, y, yaw)}
    extra = {}
    if scenario == 'touching':
        side, gap = rng.randrange(4), rng.uniform(0.0, 0.002)
        ang = yaw + side * np.pi / 2
        lay[others[0]] = (x + (SIZE + gap) * np.cos(ang), y + (SIZE + gap) * np.sin(ang), yaw)
        extra = {'neighbour': others[0], 'gap_m': gap, 'side': side}
    elif scenario == 'stacked':
        lay[others[0]] = (x, y, yaw + rng.uniform(-0.3, 0.3))
        extra = {'below': others[0], 'target_z_above_table': 1.5 * SIZE}
    for _ in range(200):     # the third cube away from both
        x3, y3 = rng.uniform(0.35, 0.68), rng.uniform(-0.38, 0.15)
        if np.hypot(x3 - x, y3 - y) > 0.15 and np.hypot(x3 - PLACE_WORLD[0], y3 - PLACE_WORLD[1]) > 0.18:
            lay[others[1]] = (x3, y3, rng.uniform(-np.pi, np.pi))
            break
    return lay, extra


def category(trial):
    rep = trial['report']
    f = rep.get('failure', '') or ''
    if trial.get('gt_success'):
        return 'success'
    if 'rejected by localizer' in f or 'not localized' in f:
        return 'refused_by_perception'
    if 'latest localization is' in f and 's old' in f:
        return 'refused_stale_localization'
    if 'unreachable (no collision-free IK)' in f:
        return 'refused_by_planner_ik'
    if 'no object between the fingers' in f:
        return 'grasp_failed'
    if 'planning failed' in f or 'Cartesian path' in f:
        return 'planning_failed'
    if 'execution failed' in f:
        return 'execution_failed'
    if rep.get('motion_success'):
        return 'placed_off_target'
    return 'other_failure'


def score_report(report, node):
    """Errors of every estimate in the localizer's perception report against Gazebo ground truth."""
    if not report:
        return None
    out = []
    for o in report.get('objects', []):
        gt = node.gt_in_base(o['label'])
        e = {k: o.get(k) for k in ('label', 'source', 'refused', 'disagreement_xy_m', 'fallback_because')}
        pc = (o.get('pointcloud') or {})
        e['pointcloud_decision'] = pc.get('decision')
        e['pointcloud_reasons'] = pc.get('reasons')
        pose = pc.get('pose')
        for name, pos in (('pointcloud', pose['position'] if pose else None), ('baseline', (o.get('baseline') or {}).get('position'))):
            if pos is not None and gt is not None:
                d = np.asarray(pos) - gt
                e[f'{name}_error_xy_mm'] = float(np.hypot(*d[:2]) * 1000)
                e[f'{name}_error_mm'] = float(np.linalg.norm(d) * 1000)
        if pose:
            e['pointcloud_sigma_xy_mm'] = pose['sigma_xy'] * 1000
            e['pointcloud_flags'] = pose['flags']
        out.append(e)
    return out


def slim(report):
    r = dict(report)
    r['stages'] = [{k: v for k, v in s.items() if k not in ('trajectory', 'tcp_path', 'start_joints', 'goal_joints')}
                   for s in report.get('stages', [])]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--plan', default=','.join(f'{s}:{n}' for s, n in PLAN), help='scenario:count,...')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--expect-method', default=None, help='abort unless the running localizer uses this method')
    args = ap.parse_args()
    out = REPO / 'outputs' / 'metrics' / 'closed_loop' / f'trials_{args.tag}.json'
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new --tag')
    vdir = REPO / 'data' / 'runs' / 'closed_loop' / args.tag
    vdir.mkdir(parents=True, exist_ok=True)
    plan = [(s, int(n)) for s, n in (p.split(':') for p in args.plan.split(','))]
    rng = random.Random(args.seed)
    jobs = []
    for scen, n in plan:
        for i in range(n):
            target = CLASSES[i % len(CLASSES)]
            lay, extra = scenario_layout(rng, scen, target)
            jobs.append((scen, target, lay, extra))

    rclpy.init()
    node = ClosedLoopRunner()
    if not node.pick_client.wait_for_service(timeout_sec=30.0):
        raise SystemExit('pick_and_place service not available - is the full stack running?')
    lp = node.localizer_params(['localization_method', 'verify_with_baseline', 'max_estimator_disagreement_m',
                                'fallback_to_baseline'])
    method = lp['localization_method']
    print(f'localizer: {lp}', flush=True)
    if args.expect_method and method != args.expect_method:
        raise SystemExit(f'object_localizer runs {method!r}, expected {args.expect_method!r}; not running trials')
    trials = []
    for k, (scen, target, lay, extra) in enumerate(jobs):
        release_all_objects(CLASSES)
        node.set_target(target)
        video = None if args.no_video else vdir / f'trial{k:02d}_{scen}_{target}.mp4'
        if video:
            node.start_video(video)
        node.caption = f'{method} | trial {k} {scen} | target {target}\nperceiving...'
        trial = {'trial': k, 'scenario': scen, 'target_class': target, 'method': method, 'scenario_detail': extra,
                 'layout_world': {n: list(v) for n, v in lay.items()}}
        placed, tries, misplaced = node.place_and_verify(lay, scen, target)
        trial['layout_verified'], trial['layout_attempts'], trial['misplaced'] = placed, tries, misplaced
        if not placed:
            node.stop_video()
            trial.update(category='invalid_setup', report={'failure': f'cubes not at the commanded layout: {misplaced}'})
            trials.append(trial)
            print(f'trial {k:2d} {scen:11s} {target:10s} INVALID SETUP (misplaced {misplaced}); not attempted', flush=True)
            continue
        t_settled = node.get_clock().now().nanoseconds
        node.report = node.rejected = node.objects = None
        trial['perception_fresh'] = node.wait_for_perception(t_settled + int(0.5e9), method == 'pointcloud')
        obs = node.objects
        loc = {}
        for d in (obs.detections if obs is not None else []):
            gt = node.gt_in_base(d.id)
            est = np.array([d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z])
            if gt is not None:
                loc[d.id] = {'estimate': est.tolist(), 'ground_truth': gt.tolist(), 'error_m': float(np.linalg.norm(est - gt)),
                             'error_xy_m': float(np.hypot(*(est - gt)[:2]))}
        trial['published'] = loc
        trial['target_published'] = target in loc
        trial['rejected_objects'] = node.rejected
        trial['perception'] = score_report(node.report, node)
        trial['initial_ground_truth'] = {c: (g.tolist() if (g := node.gt_in_base(c)) is not None else None) for c in CLASSES}
        tgt = next((o for o in (trial['perception'] or []) if o['label'] == target), None)
        why = (node.rejected or {}).get(target)
        node.caption = (f'{method} | trial {k} {scen} | target {target}\n'
                        + (f"published ({tgt['source'] if tgt else method})" if target in loc else f'refused: {(why or "not localized")[:70]}'))
        t0 = time.monotonic()
        res = node.spin_until(node.pick_client.call_async(Trigger.Request()), 300.0)
        trial['wall_time_s'] = time.monotonic() - t0
        if res is None:
            trial['report'] = {'success': False, 'failure': 'service call timed out'}
        else:
            try:
                trial['report'] = slim(json.loads(res.message))
            except json.JSONDecodeError:
                trial['report'] = {'success': res.success, 'failure': res.message}
        node.spin_for(1.5)
        final = node.gt_in_base(target)
        trial['final_ground_truth'] = None if final is None else final.tolist()
        if final is not None:
            expected = np.array([0.45, 0.30, SIZE / 2])
            trial['gt_placement_error_xy_m'] = float(np.hypot(*(final - expected)[:2]))
            trial['gt_success'] = bool(trial['gt_placement_error_xy_m'] <= 0.04 and abs(final[2] - expected[2]) <= 0.03)
        trial['category'] = category(trial)
        node.caption = node.caption.split('\n')[0] + f"\nRESULT: {trial['category']}"
        node.spin_for(1.0)
        node.stop_video()
        trial['video'] = None if video is None else str(video.relative_to(REPO))
        trials.append(trial)
        print(f"trial {k:2d} {scen:11s} {target:10s} published={trial['target_published']!s:5s} "
              f"src={(tgt or {}).get('source')} -> {trial['category']} {trial['report'].get('failure', '')[:90]} "
              f"({trial['wall_time_s']:.0f} s)", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix('.partial.json').write_text(json.dumps({'trials': trials}, indent=1, default=float))

    summary = {'method': method, 'localizer_params': lp, 'seed': args.seed, 'plan': plan, 'by_scenario': {},
               'grasp_assist': 'Gazebo DetachableJoint attaches the object after the fingers close on it (simulation shortcut)',
               'depth': 'ideal Gazebo depth (no noise model)'}
    for scen, _ in plan:
        ts = [t for t in trials if t['scenario'] == scen]
        cats = {}
        for t in ts:
            cats[t['category']] = cats.get(t['category'], 0) + 1
        errs = [t['published'][t['target_class']]['error_xy_m'] * 1000 for t in ts if t['target_class'] in t.get('published', {})]
        summary['by_scenario'][scen] = {'trials': len(ts), 'categories': cats,
                                        'valid_trials': sum(bool(t['layout_verified']) for t in ts),
                                        'target_published': sum(bool(t.get('target_published')) for t in ts),
                                        'published_target_error_xy_mm_mean': float(np.mean(errs)) if errs else None,
                                        'published_target_error_xy_mm_max': float(np.max(errs)) if errs else None}
    out.write_text(json.dumps({'summary': summary, 'trials': trials}, indent=1, default=float))
    out.with_suffix('.partial.json').unlink(missing_ok=True)
    print(json.dumps(summary, indent=1, default=float))
    release_all_objects(CLASSES)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Run repeated pick-and-place trials in Gazebo and record everything for evaluation.

Per trial:
  1. teleport the cubes to a (random or default) layout and release grasp-assist joints,
  2. wait for fresh localizations and record their error against Gazebo ground truth,
  3. set target_class on the controller and verifier, call
     /manipulation_controller/pick_and_place, and store its JSON report,
  4. read the target's final ground-truth pose (independent of the vision-based verifier).

Requires the full stack:  scripts/start_stack.sh all
    python scripts/run_pick_place_trials.py --trials 9 --random
Output: outputs/metrics/pick_place_trials.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import Parameter as ParameterMsg
from rcl_interfaces.msg import ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_tools import TABLE_Z_WORLD, release_all_objects, set_model_pose  # noqa: E402

from vision_manipulation.geometry import apply_transform  # noqa: E402
from vision_manipulation.ros_utils import transform_to_matrix  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CLASSES = ['red_cube', 'green_cube', 'blue_cube']
SIZE = 0.05
DEFAULT_LAYOUT = {'red_cube': (0.50, -0.15, 0.0), 'green_cube': (0.62, 0.02, 0.3),
                  'blue_cube': (0.40, -0.32, -0.2)}
PLACE_WORLD = (0.45, 0.30)


class TrialRunner(Node):
    def __init__(self):
        super().__init__('pick_place_trials', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.objects = None
        self.gt = {}
        self.create_subscription(Detection3DArray, '/vision/objects_3d', self.on_objects, 5)
        for c in CLASSES:
            self.create_subscription(PoseStamped, f'/sim/ground_truth/{c}',
                                     lambda m, n=c: self.gt.__setitem__(n, m), 5)
        self.pick_client = self.create_client(Trigger, '/manipulation_controller/pick_and_place')
        self.param_clients = {n: self.create_client(SetParameters, f'/{n}/set_parameters')
                              for n in ('manipulation_controller', 'task_verifier')}

    def on_objects(self, msg):
        self.objects = msg

    def spin_until(self, future, timeout):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.result() if future.done() else None

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def set_target(self, name):
        p = ParameterMsg(name='target_class',
                         value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=name))
        for node, client in self.param_clients.items():
            if not client.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f'{node} parameter service unavailable')
            self.spin_until(client.call_async(SetParameters.Request(parameters=[p])), 5.0)

    def gt_in_base(self, name):
        msg = self.gt.get(name)
        if msg is None:
            return None
        tf = self.tf_buffer.lookup_transform('base_link', 'world', Time())
        p = msg.pose.position
        return apply_transform(transform_to_matrix(tf), [p.x, p.y, p.z])[0]

    def fresh_objects(self, after_ns, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.objects is not None and Time.from_msg(self.objects.header.stamp).nanoseconds > after_ns:
                return self.objects
        return None


def random_layout(rng, target):
    layout = {}
    for name in [target] + [c for c in CLASSES if c != target]:
        for _ in range(200):
            x, y = rng.uniform(0.35, 0.68), rng.uniform(-0.38, 0.15)
            far_from_place = np.hypot(x - PLACE_WORLD[0], y - PLACE_WORLD[1]) > 0.18
            separated = all(np.hypot(x - a, y - b) > 0.12 for a, b, _ in layout.values())
            if far_from_place and separated:
                layout[name] = (x, y, rng.uniform(-np.pi, np.pi))
                break
    return layout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=6, help='total trials (targets cycle through classes)')
    ap.add_argument('--random', action='store_true', help='randomise object layout per trial')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--negative', action='store_true',
                    help='append one trial with the target beyond reach (expected refusal)')
    ap.add_argument('--out', default=str(REPO / 'outputs/metrics/pick_place_trials.json'))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rclpy.init()
    node = TrialRunner()
    if not node.pick_client.wait_for_service(timeout_sec=30.0):
        raise SystemExit('pick_and_place service not available - is the full stack running?')

    trials = []
    n_total = args.trials + (1 if args.negative else 0)
    for k in range(n_total):
        negative = k >= args.trials
        target = CLASSES[k % len(CLASSES)]
        layout = random_layout(rng, target) if args.random else dict(DEFAULT_LAYOUT)
        if negative:
            layout[target] = (0.82, 0.40, 0.0)    # in camera view, 0.91 m from the base axis
        release_all_objects(CLASSES)
        for name, (x, y, yaw) in layout.items():
            set_model_pose(name, x, y, TABLE_Z_WORLD + SIZE / 2 + 0.001, yaw)
        node.set_target(target)
        t_reset = node.get_clock().now().nanoseconds
        node.spin_for(2.5)

        trial = {'trial': k, 'target_class': target, 'negative_unreachable_test': negative,
                 'layout_world': {n: list(v) for n, v in layout.items()}}
        obs = node.fresh_objects(t_reset + int(1.5e9))
        loc = {}
        if obs is not None:
            for d in obs.detections:
                gt = node.gt_in_base(d.id)
                est = np.array([d.bbox.center.position.x, d.bbox.center.position.y,
                                d.bbox.center.position.z])
                if gt is not None:
                    loc[d.id] = {'estimate': est.tolist(), 'ground_truth': gt.tolist(),
                                 'error_m': float(np.linalg.norm(est - gt)),
                                 'error_xy_m': float(np.hypot(*(est - gt)[:2])),
                                 'error_z_m': float(abs((est - gt)[2])),
                                 'confidence': d.results[0].hypothesis.score if d.results else None}
        trial['localization'] = loc
        trial['initial_ground_truth'] = {c: (g.tolist() if (g := node.gt_in_base(c)) is not None else None)
                                         for c in CLASSES}

        t0 = time.monotonic()
        res = node.spin_until(node.pick_client.call_async(Trigger.Request()), 300.0)
        trial['wall_time_s'] = time.monotonic() - t0
        if res is None:
            trial['report'] = {'success': False, 'failure': 'service call timed out'}
        else:
            try:
                trial['report'] = json.loads(res.message)
            except json.JSONDecodeError:
                trial['report'] = {'success': res.success, 'failure': res.message}
        node.spin_for(1.0)
        final = node.gt_in_base(target)
        trial['final_ground_truth'] = None if final is None else final.tolist()
        if final is not None:
            expected = np.array([0.45, 0.30, SIZE / 2])
            trial['gt_placement_error_xy_m'] = float(np.hypot(*(final - expected)[:2]))
            trial['gt_success'] = bool(trial['gt_placement_error_xy_m'] <= 0.04
                                       and abs(final[2] - expected[2]) <= 0.03)
        trials.append(trial)
        rep = trial['report']
        print(f"trial {k} {target}: verifier={'PASS' if rep.get('success') else 'FAIL'} "
              f"gt={'PASS' if trial.get('gt_success') else 'FAIL'} "
              f"{rep.get('failure', '')} ({trial['wall_time_s']:.0f} s)", flush=True)

    normal = [t for t in trials if not t['negative_unreachable_test']]
    neg = [t for t in trials if t['negative_unreachable_test']]
    n = len(normal)
    summary = {
        'trials': n,
        'verifier_success_rate': sum(bool(t['report'].get('success')) for t in normal) / n,
        'ground_truth_success_rate': sum(bool(t.get('gt_success')) for t in normal) / n,
        'motion_success_rate': sum(bool(t['report'].get('motion_success')) for t in normal) / n,
        'randomized_layout': args.random,
        'grasp_assist': 'Gazebo DetachableJoint attaches the object after the fingers close on it',
    }
    if neg:
        summary['unreachable_target_refused'] = [
            {'refused': not any(s['type'] != 'gripper' for s in t['report'].get('stages', [])),
             'reason': t['report'].get('failure')} for t in neg]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'trials': trials}, indent=2))
    print(json.dumps(summary, indent=2))

    release_all_objects(CLASSES)
    for name, (x, y, yaw) in DEFAULT_LAYOUT.items():
        set_model_pose(name, x, y, TABLE_Z_WORLD + SIZE / 2 + 0.001, yaw)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

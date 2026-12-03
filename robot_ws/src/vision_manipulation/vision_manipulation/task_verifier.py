"""Task verification node.

Service  ~/verify  std_srvs/Trigger  (also exposed as /task_verifier/verify)

The task counts as complete only if, from a camera observation taken AFTER the
request (robot back at home, view unobstructed):
  1. the target class is detected and localized,
  2. its estimated centre lies within ``tolerance_xy_m`` / ``tolerance_z_m`` of
     the place position, and
  3. the gripper is open (the object is not still being held).

If a ground-truth topic is available (Gazebo only), the true object position is
reported as well under ``ground_truth`` together with the vision estimate error.
The ground truth never influences the pass/fail decision. The JSON report is
returned in Trigger.message and published on /task_verifier/result.
"""
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray

from .geometry import apply_transform
from .ros_utils import transform_to_matrix


class TaskVerifier(Node):
    def __init__(self):
        super().__init__('task_verifier')
        P = self.declare_parameter
        P('robot_frame', 'base_link')
        P('target_class', 'red_cube')
        P('place_position', [0.45, 0.30, 0.0])
        P('object_classes', ['red_cube', 'green_cube', 'blue_cube'])
        P('object_sizes_m', [0.05, 0.05, 0.05])
        P('tolerance_xy_m', 0.04)
        P('tolerance_z_m', 0.03)
        P('observation_timeout_s', 6.0)
        P('gripper_joints', ['finger_left_joint', 'finger_right_joint'])
        P('gripper_open_threshold', 0.01)
        P('ground_truth_prefix', '/sim/ground_truth/')
        P('ground_truth_frame', 'world')

        cb = ReentrantCallbackGroup()
        self.latest_objects = None
        self.joint_state = {}
        self.ground_truth = {}
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(Detection3DArray, '/vision/objects_3d', self.on_objects, 5,
                                 callback_group=cb)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10, callback_group=cb)
        for name in self.p('object_classes'):
            self.create_subscription(
                PoseStamped, self.p('ground_truth_prefix') + name,
                lambda m, n=name: self.on_ground_truth(n, m), 5, callback_group=cb)
        self.result_pub = self.create_publisher(String, '/task_verifier/result', 5)
        self.create_service(Trigger, '/task_verifier/verify', self.on_verify, callback_group=cb)
        self.get_logger().info('task verifier ready')

    def p(self, name):
        return self.get_parameter(name).value

    def on_objects(self, msg):
        self.latest_objects = msg

    def on_joints(self, msg):
        self.joint_state.update(zip(msg.name, msg.position))

    def on_ground_truth(self, name, msg):
        p = msg.pose.position
        self.ground_truth[name] = np.array([p.x, p.y, p.z])

    def ground_truth_in_robot_frame(self, name):
        """Gazebo pose (world frame) -> robot frame, or None if unavailable."""
        if name not in self.ground_truth:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.p('robot_frame'), self.p('ground_truth_frame'),
                                                 Time())
        except TransformException:
            return None
        return apply_transform(transform_to_matrix(tf), self.ground_truth[name])[0]

    def wait_for_fresh_observation(self, after_ns, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            msg = self.latest_objects
            if msg is not None and Time.from_msg(msg.header.stamp).nanoseconds > after_ns:
                return msg
            time.sleep(0.05)
        return None

    def verify(self):
        target = self.p('target_class')
        place = np.asarray(self.p('place_position'), dtype=float)
        sizes = dict(zip(self.p('object_classes'), self.p('object_sizes_m')))
        expected = place + np.array([0.0, 0.0, float(sizes.get(target, 0.0)) / 2.0])
        tol_xy, tol_z = float(self.p('tolerance_xy_m')), float(self.p('tolerance_z_m'))
        report = {'target_class': target, 'expected_position': expected.tolist(),
                  'tolerance_xy_m': tol_xy, 'tolerance_z_m': tol_z, 'checks': {}}

        fingers = [self.joint_state.get(j) for j in self.p('gripper_joints')]
        gripper_open = all(f is not None and f < float(self.p('gripper_open_threshold'))
                           for f in fingers)
        report['checks']['gripper_open'] = gripper_open
        report['finger_positions'] = fingers

        request_ns = self.get_clock().now().nanoseconds
        obs = self.wait_for_fresh_observation(request_ns, float(self.p('observation_timeout_s')))
        if obs is None:
            report['checks']['target_observed'] = False
            report['reason'] = 'no fresh localization received'
        else:
            cands = [d for d in obs.detections if d.id == target]
            report['checks']['target_observed'] = bool(cands)
            if cands:
                pos = min((np.array([d.bbox.center.position.x, d.bbox.center.position.y,
                                     d.bbox.center.position.z]) for d in cands),
                          key=lambda v: np.linalg.norm(v - expected))
                err = pos - expected
                report['observed_position'] = pos.tolist()
                report['placement_error_xy_m'] = float(np.hypot(err[0], err[1]))
                report['placement_error_z_m'] = float(abs(err[2]))
                report['checks']['within_tolerance'] = bool(
                    report['placement_error_xy_m'] <= tol_xy and report['placement_error_z_m'] <= tol_z)
            else:
                report['reason'] = f'{target} not visible after placing'

        gt = self.ground_truth_in_robot_frame(target)
        if gt is not None:
            g = {'position': gt.tolist(),
                 'placement_error_xy_m': float(np.hypot(*(gt - expected)[:2])),
                 'placement_error_z_m': float(abs((gt - expected)[2]))}
            g['within_tolerance'] = bool(g['placement_error_xy_m'] <= tol_xy
                                         and g['placement_error_z_m'] <= tol_z)
            if 'observed_position' in report:
                g['localization_error_m'] = float(np.linalg.norm(
                    np.asarray(report['observed_position']) - gt))
            report['ground_truth'] = g

        checks = report['checks']
        report['success'] = bool(checks.get('gripper_open') and checks.get('target_observed')
                                 and checks.get('within_tolerance'))
        return report

    def on_verify(self, request, response):
        report = self.verify()
        text = json.dumps(report)
        self.result_pub.publish(String(data=text))
        # rclpy fixes the severity per call site, so PASSED and FAILED need separate calls.
        if report['success']:
            self.get_logger().info(f"verification PASSED: {report['checks']}")
        else:
            self.get_logger().warning(f"verification FAILED: {report['checks']}")
        response.success = report['success']
        response.message = text
        return response


def main(args=None):
    rclpy.init(args=args)
    node = TaskVerifier()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

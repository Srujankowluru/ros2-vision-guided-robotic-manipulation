"""Pick-and-place controller using MoveIt 2 (move_group) over its ROS interfaces.

Services
    ~/pick_and_place  std_srvs/Trigger  run one pick-and-place of parameter ``target_class``
    ~/go_home         std_srvs/Trigger  open gripper and move to the home configuration

Uses
    /vision/objects_3d                          vision_msgs/Detection3DArray (target poses, robot frame)
    /joint_states                               sensor_msgs/JointState
    /compute_ik, /compute_fk                    reachability check, TCP path for visualisation
    /move_action (MoveGroup, plan_only)         collision-aware free-space planning (OMPL)
    /compute_cartesian_path                     straight-line approach / retreat (collision-checked)
    /execute_trajectory (ExecuteTrajectory)     execution on scaled_joint_trajectory_controller
    /apply_planning_scene                       table and pedestal collision objects
    /gripper_controller/follow_joint_trajectory finger open / close
    /task_verifier/verify                       completion check after the task

Each run returns (Trigger.message) and publishes on /pick_place/result a JSON report
with the outcome of every stage, planning times and the planned trajectories.

Simulation grasp assist: when ``use_sim_grasp_assist`` is true and the fingers have
stopped on an object, /gripper/attach/<class> is published so Gazebo's DetachableJoint
holds the object (friction-only grasps are unreliable in simulation). The attach
is only issued if the finger positions show that an object is between the fingers.
"""
import json
import math
import time

import rclpy
import rclpy.duration
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (CollisionObject, Constraints, JointConstraint, MoveItErrorCodes,
                             PlanningScene, RobotState)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionFK, GetPositionIK
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from vision_msgs.msg import Detection3DArray

from .geometry import top_down_quaternion
from .ros_utils import wait_for_future

SUCCESS = MoveItErrorCodes.SUCCESS


class StageFailed(Exception):
    pass


class ManipulationController(Node):
    def __init__(self):
        super().__init__('manipulation_controller')
        P = self.declare_parameter
        P('robot_frame', 'base_link')
        P('target_class', 'red_cube')
        P('place_position', [0.45, 0.30, 0.0])
        P('object_classes', ['red_cube', 'green_cube', 'blue_cube'])
        P('object_sizes_m', [0.05, 0.05, 0.05])
        P('arm_group', 'ur_manipulator')
        P('ee_link', 'tool0')
        P('tcp_link', 'gripper_tcp')
        P('tcp_offset_m', 0.08)
        P('grasp_height_offset_m', 0.005)
        P('approach_distance_m', 0.12)
        P('place_release_clearance_m', 0.005)
        P('joint_names', ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'])
        P('home_joints', [0.0, -1.9, 1.9, -1.5708, -1.5708, 0.0])
        P('velocity_scaling', 0.3)
        P('acceleration_scaling', 0.3)
        P('planning_time_s', 5.0)
        P('planning_attempts', 5)
        P('planner_id', 'RRTConnectkConfigDefault')
        P('cartesian_step_m', 0.005)
        P('min_cartesian_fraction', 0.95)
        P('gripper_joints', ['finger_left_joint', 'finger_right_joint'])
        P('gripper_open_position', 0.0)
        P('gripper_closed_position', 0.045)
        P('gripper_motion_time_s', 1.5)
        P('grasp_detect_margin_m', 0.004)
        P('max_target_age_s', 3.0)
        P('use_sim_grasp_assist', True)
        P('verify_after_place', True)
        P('collision_object_names', ['work_table', 'robot_pedestal'])
        P('collision_object_centers', [0.60, 0.0, -0.375, 0.0, 0.0, -0.38])
        P('collision_object_sizes', [0.90, 1.20, 0.75, 0.25, 0.25, 0.74])

        self.cb = ReentrantCallbackGroup()
        self.move_client = ActionClient(self, MoveGroup, '/move_action', callback_group=self.cb)
        self.exec_client = ActionClient(self, ExecuteTrajectory, '/execute_trajectory',
                                        callback_group=self.cb)
        self.gripper_client = ActionClient(self, FollowJointTrajectory,
                                           '/gripper_controller/follow_joint_trajectory',
                                           callback_group=self.cb)
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik', callback_group=self.cb)
        self.fk_client = self.create_client(GetPositionFK, '/compute_fk', callback_group=self.cb)
        self.cart_client = self.create_client(GetCartesianPath, '/compute_cartesian_path',
                                              callback_group=self.cb)
        self.scene_client = self.create_client(ApplyPlanningScene, '/apply_planning_scene',
                                               callback_group=self.cb)
        self.verify_client = self.create_client(Trigger, '/task_verifier/verify',
                                                callback_group=self.cb)

        self.latest_objects = None
        self.latest_rejections = {}
        self.joint_state = {}
        self.create_subscription(Detection3DArray, '/vision/objects_3d', self.on_objects, 5,
                                 callback_group=self.cb)
        self.create_subscription(String, '/vision/rejected_objects', self.on_rejections, 5,
                                 callback_group=self.cb)
        self.create_subscription(JointState, '/joint_states', self.on_joint_state, 10,
                                 callback_group=self.cb)
        self.result_pub = self.create_publisher(String, '/pick_place/result', 5)
        self.attach_pubs, self.detach_pubs = {}, {}
        for c in self.p('object_classes'):
            self.attach_pubs[c] = self.create_publisher(Empty, f'/gripper/attach/{c}', 1)
            self.detach_pubs[c] = self.create_publisher(Empty, f'/gripper/detach/{c}', 1)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.busy = False
        self.scene_ready = False
        self.create_service(Trigger, '~/pick_and_place', self.on_pick_and_place,
                            callback_group=self.cb)
        self.create_service(Trigger, '~/go_home', self.on_go_home, callback_group=self.cb)
        self.setup_timer = self.create_timer(2.0, self.try_setup, callback_group=self.cb)
        self.get_logger().info('manipulation controller ready; waiting for move_group')

    # ------------------------------------------------------------------ helpers
    def p(self, name):
        return self.get_parameter(name).value

    def on_objects(self, msg):
        self.latest_objects = msg

    def on_rejections(self, msg):
        try:
            self.latest_rejections = json.loads(msg.data)
        except json.JSONDecodeError:
            self.latest_rejections = {}

    def on_joint_state(self, msg):
        for n, q in zip(msg.name, msg.position):
            self.joint_state[n] = q

    def current_robot_state(self):
        rs = RobotState()
        rs.joint_state.name = list(self.joint_state.keys())
        rs.joint_state.position = list(self.joint_state.values())
        return rs

    def try_setup(self):
        """One-off: add collision objects and sanity-check the TCP offset once MoveIt is up."""
        if self.scene_ready or not self.scene_client.service_is_ready():
            return
        names = self.p('collision_object_names')
        centers, sizes = self.p('collision_object_centers'), self.p('collision_object_sizes')
        scene = PlanningScene(is_diff=True)
        for i, name in enumerate(names):
            co = CollisionObject(id=name, operation=CollisionObject.ADD)
            co.header.frame_id = self.p('robot_frame')
            co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX,
                                                dimensions=list(sizes[3 * i:3 * i + 3])))
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = centers[3 * i:3 * i + 3]
            pose.orientation.w = 1.0
            co.primitive_poses.append(pose)
            scene.world.collision_objects.append(co)
        res = wait_for_future(self.scene_client.call_async(ApplyPlanningScene.Request(scene=scene)), 5.0)
        if res is None or not res.success:
            self.get_logger().warn('could not apply planning scene yet; will retry')
            return
        self.scene_ready = True
        self.setup_timer.cancel()
        self.get_logger().info(f'planning scene: added collision objects {names}')

    def check_tcp_offset(self):
        """Raise if the configured TCP offset disagrees with the URDF (via TF)."""
        try:
            tf = self.tf_buffer.lookup_transform(self.p('ee_link'), self.p('tcp_link'), Time(),
                                                 timeout=rclpy.duration.Duration(seconds=2.0))
        except TransformException as exc:
            raise StageFailed(f'cannot look up {self.p("ee_link")}->{self.p("tcp_link")}: {exc}')
        measured = tf.transform.translation.z
        if abs(measured - self.p('tcp_offset_m')) > 1e-3:
            raise StageFailed(f'tcp_offset_m={self.p("tcp_offset_m")} but TF says {measured:.4f}')

    def tool_pose(self, tcp_xyz, yaw):
        """Pose of ee_link (tool0) that puts the TCP at tcp_xyz with the gripper pointing down."""
        pose = Pose()
        pose.position.x = float(tcp_xyz[0])
        pose.position.y = float(tcp_xyz[1])
        pose.position.z = float(tcp_xyz[2]) + self.p('tcp_offset_m')
        q = top_down_quaternion(yaw)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
        return pose

    def stamped(self, pose):
        ps = PoseStamped(pose=pose)
        ps.header.frame_id = self.p('robot_frame')
        return ps

    # --------------------------------------------------------- MoveIt wrappers
    def solve_ik(self, pose, seed=None):
        """Collision-free IK for ee_link, seeded near `seed` (default: current state).

        Returns the arm joint values in `joint_names` order, or None.
        """
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name = self.p('arm_group')
        ik.robot_state = self.current_robot_state()
        if seed is not None:
            names = list(ik.robot_state.joint_state.name)
            pos = list(ik.robot_state.joint_state.position)
            for n, q in zip(self.p('joint_names'), seed):
                if n in names:
                    pos[names.index(n)] = float(q)
            ik.robot_state.joint_state.position = pos
        ik.avoid_collisions = True
        ik.ik_link_name = self.p('ee_link')
        ik.pose_stamped = self.stamped(pose)
        ik.timeout = DurationMsg(sec=0, nanosec=200_000_000)
        res = wait_for_future(self.ik_client.call_async(req), 5.0)
        if res is None or res.error_code.val != SUCCESS:
            return None
        sol = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        return [sol[n] for n in self.p('joint_names')]

    def plan(self, joints):
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = self.p('arm_group')
        r.num_planning_attempts = int(self.p('planning_attempts'))
        r.allowed_planning_time = float(self.p('planning_time_s'))
        r.max_velocity_scaling_factor = float(self.p('velocity_scaling'))
        r.max_acceleration_scaling_factor = float(self.p('acceleration_scaling'))
        r.pipeline_id = 'ompl'
        r.planner_id = self.p('planner_id')
        r.start_state.is_diff = True
        c = Constraints()
        for n, q in zip(self.p('joint_names'), joints):
            c.joint_constraints.append(JointConstraint(joint_name=n, position=float(q),
                                                       tolerance_above=0.005,
                                                       tolerance_below=0.005, weight=1.0))
        r.goal_constraints.append(c)
        goal.planning_options.plan_only = True

        if not self.move_client.wait_for_server(timeout_sec=5.0):
            raise StageFailed('move_group action server /move_action not available')
        handle = wait_for_future(self.move_client.send_goal_async(goal), 10.0)
        if handle is None or not handle.accepted:
            raise StageFailed('MoveGroup goal rejected')
        res = wait_for_future(handle.get_result_async(), float(self.p('planning_time_s')) + 15.0)
        if res is None:
            raise StageFailed('MoveGroup planning timed out')
        result = res.result
        return result.error_code.val == SUCCESS, result.planned_trajectory, result.planning_time, \
            result.error_code.val

    def cartesian(self, waypoints):
        req = GetCartesianPath.Request()
        req.header.frame_id = self.p('robot_frame')
        req.start_state = self.current_robot_state()
        req.group_name = self.p('arm_group')
        req.link_name = self.p('ee_link')
        req.waypoints = waypoints
        req.max_step = float(self.p('cartesian_step_m'))
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = float(self.p('velocity_scaling')) * 0.5
        req.max_acceleration_scaling_factor = float(self.p('acceleration_scaling')) * 0.5
        t0 = time.monotonic()
        res = wait_for_future(self.cart_client.call_async(req), 10.0)
        if res is None:
            raise StageFailed('compute_cartesian_path timed out')
        return res.fraction, res.solution, time.monotonic() - t0, res.error_code.val

    def execute(self, trajectory):
        if not self.exec_client.wait_for_server(timeout_sec=5.0):
            raise StageFailed('/execute_trajectory not available')
        handle = wait_for_future(self.exec_client.send_goal_async(
            ExecuteTrajectory.Goal(trajectory=trajectory)), 10.0)
        if handle is None or not handle.accepted:
            raise StageFailed('trajectory execution goal rejected')
        duration = trajectory.joint_trajectory.points[-1].time_from_start
        res = wait_for_future(handle.get_result_async(),
                              duration.sec + duration.nanosec * 1e-9 + 30.0)
        return res is not None and res.result.error_code.val == SUCCESS

    def set_gripper(self, position):
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            raise StageFailed('gripper controller action server not available')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.p('gripper_joints'))
        t = float(self.p('gripper_motion_time_s'))
        pt = JointTrajectoryPoint(positions=[float(position)] * len(goal.trajectory.joint_names))
        pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
        goal.trajectory.points.append(pt)
        handle = wait_for_future(self.gripper_client.send_goal_async(goal), 5.0)
        if handle is None or not handle.accepted:
            raise StageFailed('gripper goal rejected')
        wait_for_future(handle.get_result_async(), t + 5.0)
        time.sleep(0.3)
        return [self.joint_state.get(j, float('nan')) for j in self.p('gripper_joints')]

    def tcp_path(self, trajectory, max_points=20):
        """Forward kinematics of the TCP along a planned trajectory (for plots)."""
        jt = trajectory.joint_trajectory
        if not jt.points or not self.fk_client.service_is_ready():
            return []
        step = max(1, len(jt.points) // max_points)
        idx = list(range(0, len(jt.points), step))
        if idx[-1] != len(jt.points) - 1:
            idx.append(len(jt.points) - 1)
        path = []
        for i in idx:
            req = GetPositionFK.Request(fk_link_names=[self.p('tcp_link')])
            req.header.frame_id = self.p('robot_frame')
            req.robot_state = self.current_robot_state()
            names = list(req.robot_state.joint_state.name)
            pos = list(req.robot_state.joint_state.position)
            for n, q in zip(jt.joint_names, jt.points[i].positions):
                if n in names:
                    pos[names.index(n)] = q
            req.robot_state.joint_state.position = pos
            res = wait_for_future(self.fk_client.call_async(req), 2.0)
            if res is not None and res.error_code.val == SUCCESS and res.pose_stamped:
                pp = res.pose_stamped[0].pose.position
                path.append([pp.x, pp.y, pp.z])
        return path

    @staticmethod
    def trajectory_record(trajectory):
        jt = trajectory.joint_trajectory
        return {
            'joint_names': list(jt.joint_names),
            'time_from_start': [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                                for p in jt.points],
            'positions': [list(p.positions) for p in jt.points],
        }

    # -------------------------------------------------------------- task logic
    def select_target(self, target_class):
        msg = self.latest_objects
        if msg is None:
            raise StageFailed('no localized objects received on /vision/objects_3d')
        age = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
        if age > float(self.p('max_target_age_s')):
            raise StageFailed(f'latest localization is {age:.1f} s old')
        cands = [d for d in msg.detections if d.id == target_class]
        if not cands:
            seen = sorted({d.id for d in msg.detections})
            why = self.latest_rejections.get(target_class)
            if why:
                raise StageFailed(f'target {target_class!r} rejected by localizer: {why}')
            raise StageFailed(f'target {target_class!r} not localized (seen: {seen})')
        best = max(cands, key=lambda d: d.results[0].hypothesis.score if d.results else 0.0)
        c = best.bbox.center
        yaw = 2.0 * math.atan2(c.orientation.z, c.orientation.w)
        return [c.position.x, c.position.y, c.position.z], yaw, \
            (best.results[0].hypothesis.score if best.results else 0.0)

    def move_to_joints(self, report, stage, joints):
        start = [self.joint_state.get(n, float('nan')) for n in self.p('joint_names')]
        ok, traj, ptime, code = self.plan(joints)
        rec = {'stage': stage, 'type': 'ompl', 'planning_success': ok,
               'planning_time_s': ptime, 'error_code': code,
               'start_joints': start, 'goal_joints': [float(q) for q in joints]}
        report['stages'].append(rec)
        if not ok:
            raise StageFailed(f'{stage}: planning failed (MoveIt error code {code})')
        rec['trajectory'] = self.trajectory_record(traj)
        rec['tcp_path'] = self.tcp_path(traj)
        rec['execution_success'] = self.execute(traj)
        if not rec['execution_success']:
            raise StageFailed(f'{stage}: execution failed')

    def move_linear(self, report, stage, pose):
        fraction, traj, ptime, code = self.cartesian([pose])
        ok = fraction >= float(self.p('min_cartesian_fraction'))
        rec = {'stage': stage, 'type': 'cartesian', 'planning_success': ok,
               'planning_time_s': ptime, 'fraction': fraction, 'error_code': code}
        report['stages'].append(rec)
        if not ok:
            raise StageFailed(f'{stage}: Cartesian path only {fraction:.0%} feasible')
        rec['trajectory'] = self.trajectory_record(traj)
        rec['tcp_path'] = self.tcp_path(traj)
        rec['execution_success'] = self.execute(traj)
        if not rec['execution_success']:
            raise StageFailed(f'{stage}: execution failed')

    def gripper_stage(self, report, stage, position):
        fingers = self.set_gripper(position)
        report['stages'].append({'stage': stage, 'type': 'gripper', 'command': position,
                                 'finger_positions': fingers})
        return fingers

    def run_pick_and_place(self, target_class):
        report = {'target_class': target_class, 'stages': [], 'success': False,
                  'grasp_assist': bool(self.p('use_sim_grasp_assist')),
                  'start_time': self.get_clock().now().nanoseconds * 1e-9}
        attached = False
        sizes = dict(zip(self.p('object_classes'), self.p('object_sizes_m')))
        size = float(sizes.get(target_class, 0.05))
        approach = float(self.p('approach_distance_m'))
        try:
            if not self.scene_ready:
                raise StageFailed('planning scene not initialised (is move_group running?)')
            self.check_tcp_offset()
            obj, yaw, score = self.select_target(target_class)
            report['target'] = {'position': obj, 'yaw': yaw, 'confidence': score,
                                'frame': self.p('robot_frame')}
            self.get_logger().info(f'target {target_class} at {[round(v, 3) for v in obj]} '
                                   f'yaw {math.degrees(yaw):.1f} deg (conf {score:.2f})')

            grasp_tcp = [obj[0], obj[1], obj[2] + float(self.p('grasp_height_offset_m'))]
            grasp = self.tool_pose(grasp_tcp, yaw)
            pre_grasp = self.tool_pose([grasp_tcp[0], grasp_tcp[1], grasp_tcp[2] + approach], yaw)
            place = self.p('place_position')
            place_tcp = [place[0], place[1], place[2] + size / 2.0
                         + float(self.p('place_release_clearance_m'))
                         + float(self.p('grasp_height_offset_m'))]
            place_pose = self.tool_pose(place_tcp, 0.0)
            pre_place = self.tool_pose([place_tcp[0], place_tcp[1], place_tcp[2] + approach], 0.0)

            # Free-space goals are seeded from home (elbow-up, wrist down) so OMPL connects
            # configurations of the same IK branch; linear moves are seeded from their start.
            home = self.p('home_joints')
            ik = {'pre_grasp': self.solve_ik(pre_grasp, home),
                  'pre_place': self.solve_ik(pre_place, home)}
            ik['grasp'] = self.solve_ik(grasp, ik['pre_grasp']) if ik['pre_grasp'] else None
            ik['place'] = self.solve_ik(place_pose, ik['pre_place']) if ik['pre_place'] else None
            reach = {name: q is not None for name, q in ik.items()}
            report['reachability'] = reach
            if not all(reach.values()):
                bad = [k for k, v in reach.items() if not v]
                raise StageFailed(f'unreachable (no collision-free IK) for: {bad}')

            self.gripper_stage(report, 'open_gripper', self.p('gripper_open_position'))
            self.move_to_joints(report, 'move_pre_grasp', ik['pre_grasp'])
            self.move_linear(report, 'approach_grasp', grasp)

            closed = float(self.p('gripper_closed_position'))
            fingers = self.gripper_stage(report, 'close_gripper', closed)
            limit = closed - float(self.p('grasp_detect_margin_m'))
            held = all(0.005 < f < limit for f in fingers)
            report['grasp_detected'] = held
            if not held:
                raise StageFailed(f'no object between the fingers (finger positions {fingers})')
            if self.p('use_sim_grasp_assist'):
                self.attach_pubs[target_class].publish(Empty())
                attached = True
                time.sleep(0.2)

            self.move_linear(report, 'retreat_grasp', pre_grasp)
            self.move_to_joints(report, 'move_pre_place', ik['pre_place'])
            self.move_linear(report, 'approach_place', place_pose)
            if attached:
                self.detach_pubs[target_class].publish(Empty())
                attached = False
                time.sleep(0.2)
            self.gripper_stage(report, 'open_gripper_release', self.p('gripper_open_position'))
            self.move_linear(report, 'retreat_place', pre_place)
            self.move_to_joints(report, 'return_home', self.p('home_joints'))
            report['motion_success'] = True
        except StageFailed as exc:
            report['motion_success'] = False
            report['failure'] = str(exc)
            self.get_logger().error(f'pick-and-place failed: {exc}')
            self.recover(report, target_class, attached)

        if report.get('motion_success') and self.p('verify_after_place'):
            report['verification'] = self.verify()
            report['success'] = bool(report['verification'].get('success'))
        report['end_time'] = self.get_clock().now().nanoseconds * 1e-9
        return report

    def recover(self, report, target_class, attached):
        """Best effort: release anything held and go home so the next trial can start."""
        try:
            if attached:
                self.detach_pubs[target_class].publish(Empty())
            if report['stages']:
                self.set_gripper(self.p('gripper_open_position'))
                ok, traj, _, _ = self.plan(self.p('home_joints'))
                if ok:
                    self.execute(traj)
                report['recovered_home'] = ok
        except StageFailed as exc:
            report['recovered_home'] = False
            self.get_logger().error(f'recovery failed: {exc}')

    def verify(self):
        if not self.verify_client.wait_for_service(timeout_sec=3.0):
            return {'success': False, 'reason': 'task_verifier service not available'}
        res = wait_for_future(self.verify_client.call_async(Trigger.Request()), 30.0)
        if res is None:
            return {'success': False, 'reason': 'task_verifier timed out'}
        try:
            return json.loads(res.message)
        except json.JSONDecodeError:
            return {'success': res.success, 'reason': res.message}

    # ----------------------------------------------------------- service hooks
    def on_pick_and_place(self, request, response):
        if self.busy:
            response.success, response.message = False, json.dumps({'failure': 'busy'})
            return response
        self.busy = True
        try:
            report = self.run_pick_and_place(self.p('target_class'))
        finally:
            self.busy = False
        text = json.dumps(report)
        self.result_pub.publish(String(data=text))
        response.success = bool(report['success'])
        response.message = text
        return response

    def on_go_home(self, request, response):
        report = {'stages': []}
        try:
            self.gripper_stage(report, 'open_gripper', self.p('gripper_open_position'))
            self.move_to_joints(report, 'return_home', self.p('home_joints'))
            response.success, response.message = True, 'at home'
        except StageFailed as exc:
            response.success, response.message = False, str(exc)
        return response


def main(args=None):
    rclpy.init(args=args)
    node = ManipulationController()
    executor = MultiThreadedExecutor(num_threads=4)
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

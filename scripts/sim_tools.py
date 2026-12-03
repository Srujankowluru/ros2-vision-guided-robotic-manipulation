"""Gazebo helpers used by the data-collection and trial scripts (simulation only)."""
import subprocess

WORLD = 'pick_place'
TABLE_Z_WORLD = 0.75
HIDDEN_POSE = (3.0, 3.0, 0.03)  # off the table and outside the camera view


def release_all_objects(objects=('red_cube', 'green_cube', 'blue_cube')):
    """Release every DetachableJoint grasp-assist joint (harmless if already released)."""
    for name in objects:
        subprocess.run(['gz', 'topic', '-t', f'/gripper/detach/{name}', '-m', 'gz.msgs.Empty',
                        '-p', ' '], capture_output=True, timeout=10)


def set_model_pose(name, x, y, z, yaw=0.0, world=WORLD, timeout_ms=2000):
    """Teleport a model via the UserCommands set_pose service. Returns True on success."""
    import math
    qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
    try:
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_pb2 import Pose
        from gz.transport13 import Node

        req = Pose()
        req.name = name
        req.position.x, req.position.y, req.position.z = x, y, z
        req.orientation.z, req.orientation.w = qz, qw
        ok, rep = Node().request(f'/world/{world}/set_pose', req, Pose, Boolean, timeout_ms)
        return bool(ok and rep.data)
    except ImportError:
        req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{z: {qz}, w: {qw}}}')
        out = subprocess.run(['gz', 'service', '-s', f'/world/{world}/set_pose',
                              '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                              '--timeout', str(timeout_ms), '--req', req],
                             capture_output=True, text=True)
        return 'data: true' in out.stdout

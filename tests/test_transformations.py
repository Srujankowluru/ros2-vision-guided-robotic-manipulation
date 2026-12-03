"""Rigid transforms, projection, grasp orientation and URDF/TF consistency."""
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from conftest import REPO
from synthetic import rpy_matrix, workcell_camera

from vision_manipulation.geometry import (CameraIntrinsics, apply_transform, check_reachability,
                                          deproject, invert_transform, project, quaternion_to_matrix,
                                          top_down_quaternion, transform_matrix,
                                          wrap_yaw_quarter_turn, yaw_to_quaternion)


def test_identity_quaternion():
    assert np.allclose(quaternion_to_matrix((0, 0, 0, 1)), np.eye(3))


def test_quaternion_rotation_about_z():
    R = quaternion_to_matrix(yaw_to_quaternion(np.pi / 2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_quaternion_is_normalised():
    assert np.allclose(quaternion_to_matrix((0, 0, 2, 2)), quaternion_to_matrix(yaw_to_quaternion(np.pi / 2)))
    with pytest.raises(ValueError):
        quaternion_to_matrix((0, 0, 0, 0))


def test_inverse_round_trip():
    T = transform_matrix((0.3, -0.2, 1.1), (0.1, 0.7, -0.2, 0.68))
    pts = np.random.default_rng(0).normal(size=(20, 3))
    assert np.allclose(apply_transform(invert_transform(T), apply_transform(T, pts)), pts)
    assert np.allclose(T @ invert_transform(T), np.eye(4))


def test_deproject_project_round_trip():
    intr = CameraIntrinsics.from_fov(640, 480, 1.047)
    rng = np.random.default_rng(1)
    u, v, z = rng.uniform(0, 640, 50), rng.uniform(0, 480, 50), rng.uniform(0.3, 3.0, 50)
    uv, front = project(deproject(u, v, z, intr), intr)
    assert front.all()
    assert np.allclose(uv, np.stack([u, v], 1))


def test_gazebo_intrinsics_match_fov():
    # Gazebo published fx = 554.3827 for 640 px and hfov 1.047 rad
    intr = CameraIntrinsics.from_fov(640, 480, 1.047)
    assert intr.fx == pytest.approx(554.3827, abs=1e-3)
    assert (intr.cx, intr.cy) == (320.0, 240.0)


def test_points_behind_camera_are_flagged():
    intr = CameraIntrinsics.from_fov(640, 480, 1.0)
    _, front = project([[0, 0, -1.0], [0, 0, 1.0]], intr)
    assert front.tolist() == [False, True]


@pytest.mark.parametrize('yaw', [0.0, 0.4, -1.2, 2.5])
def test_top_down_quaternion_points_down(yaw):
    R = quaternion_to_matrix(top_down_quaternion(yaw))
    assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-12)           # tool Z points down
    assert np.isclose(np.arctan2(R[1, 0], R[0, 0]), np.arctan2(np.sin(yaw), np.cos(yaw)))


def test_wrap_yaw_quarter_turn():
    for yaw in np.linspace(-6, 6, 97):
        w = wrap_yaw_quarter_turn(yaw)
        assert -np.pi / 4 - 1e-9 <= w < np.pi / 4 + 1e-9
        k = (yaw - w) / (np.pi / 2)
        assert np.isclose(k, round(k))


def test_reachability_check():
    lo, hi = (0.2, -0.55, -0.02), (0.85, 0.55, 0.3)
    assert check_reachability([0.5, -0.15, 0.025], lo, hi, 0.2, 0.8)[0]
    assert not check_reachability([1.2, 0.0, 0.025], lo, hi, 0.2, 0.8)[0]       # outside box
    assert not check_reachability([0.8, 0.5, 0.025], lo, hi, 0.2, 0.8)[0]       # beyond radius
    assert not check_reachability([np.nan, 0, 0], lo, hi, 0.2, 0.8)[0]


def test_camera_optical_frame_convention():
    """The optical frame must look down at the table (+Z_opt has negative x and z in base)."""
    _, T = workcell_camera()
    z_axis = T[:3, 2]
    assert z_axis[0] < 0 and z_axis[2] < 0
    # optical +X (image right) points to robot +Y when looking back at the robot
    assert np.allclose(T[:3, 0], [0, 1, 0], atol=1e-9)
    # principal ray hits the table inside the workspace
    t = -T[2, 3] / z_axis[2]
    hit = T[:3, 3] + t * z_axis
    assert 0.3 < hit[0] < 0.9 and abs(hit[1]) < 1e-9


def _fk(urdf_xml, link):
    root = ET.fromstring(urdf_xml)
    joints = {j.find('child').get('link'): j for j in root.findall('joint')}
    T = np.eye(4)
    while link in joints:
        j = joints[link]
        o = j.find('origin')
        xyz = [float(v) for v in o.get('xyz', '0 0 0').split()]
        rpy = [float(v) for v in o.get('rpy', '0 0 0').split()]
        Tj = np.eye(4)
        Tj[:3, :3] = rpy_matrix(*rpy)
        Tj[:3, 3] = xyz
        T = Tj @ T
        link = j.find('parent').get('link')
    return T


@pytest.mark.skipif(shutil.which('xacro') is None, reason='xacro not installed')
def test_urdf_camera_matches_synthetic_model():
    """URDF camera chain (world -> camera_optical_frame) equals the test-scene camera."""
    urdf = subprocess.run(['xacro', str(REPO / 'robot_description/urdf/ur5e_pick_place.urdf.xacro')],
                          capture_output=True, text=True, check=True).stdout
    T_world_opt = _fk(urdf, 'camera_optical_frame')
    T_world_base = _fk(urdf, 'base_link')
    _, T_expected = workcell_camera()
    assert np.allclose(invert_transform(T_world_base) @ T_world_opt, T_expected, atol=1e-6)
    assert np.allclose(T_world_base[:3, 3], [0, 0, 0.75])


@pytest.mark.skipif(shutil.which('xacro') is None, reason='xacro not installed')
def test_urdf_tcp_offset_matches_config():
    import yaml
    urdf = subprocess.run(['xacro', str(REPO / 'robot_description/urdf/ur5e_pick_place.urdf.xacro')],
                          capture_output=True, text=True, check=True).stdout
    T = invert_transform(_fk(urdf, 'tool0')) @ _fk(urdf, 'gripper_tcp')
    cfg = yaml.safe_load((REPO / 'robot_ws/src/vision_manipulation/config/pick_place.yaml').read_text())
    offset = cfg['manipulation_controller']['ros__parameters']['tcp_offset_m']
    assert np.allclose(T[:3, 3], [0, 0, offset])
    assert np.allclose(T[:3, :3], np.eye(3))


def test_tf2_buffer_agrees_with_matrix_math():
    """Compose transforms with a real tf2 buffer and compare with our matrix helpers."""
    tf2_ros = pytest.importorskip('tf2_ros')
    tf2_geometry_msgs = pytest.importorskip('tf2_geometry_msgs')
    from geometry_msgs.msg import PointStamped, TransformStamped
    from rclpy.time import Time

    from vision_manipulation.ros_utils import transform_to_matrix

    _, T_base_cam = workcell_camera()
    T_world_base = transform_matrix((0, 0, 0.75), (0, 0, 0, 1))

    def msg(parent, child, T):
        from scipy.spatial.transform import Rotation
        m = TransformStamped()
        m.header.frame_id, m.child_frame_id = parent, child
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = T[:3, 3]
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        (m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z,
         m.transform.rotation.w) = q
        return m

    buf = tf2_ros.Buffer()
    buf.set_transform_static(msg('world', 'base_link', T_world_base), 'test')
    buf.set_transform_static(msg('base_link', 'camera_optical_frame', T_base_cam), 'test')
    tf = buf.lookup_transform('base_link', 'camera_optical_frame', Time())
    assert np.allclose(transform_to_matrix(tf), T_base_cam, atol=1e-9)

    p = PointStamped()
    p.header.frame_id = 'camera_optical_frame'
    p.point.x, p.point.y, p.point.z = 0.05, -0.02, 1.0
    tf_world = buf.lookup_transform('world', 'camera_optical_frame', Time())
    out = tf2_geometry_msgs.do_transform_point(p, tf_world)
    expected = apply_transform(T_world_base @ T_base_cam, [0.05, -0.02, 1.0])[0]
    assert np.allclose([out.point.x, out.point.y, out.point.z], expected, atol=1e-9)

"""Display the work-cell URDF (UR5e + gripper + camera) in RViz without simulation.

Usage (from the repository root):
    ros2 launch robot_description/launch/view_robot.launch.py
"""
import os

from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, '..', 'urdf', 'ur5e_pick_place.urdf.xacro')


def generate_launch_description():
    robot_description = ParameterValue(Command(['xacro ', URDF]), value_type=str)
    rviz_config = os.path.join(
        '/opt/ros', os.environ.get('ROS_DISTRO', 'jazzy'),
        'share', 'ur_description', 'rviz', 'view_robot.rviz')
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config]),
    ])

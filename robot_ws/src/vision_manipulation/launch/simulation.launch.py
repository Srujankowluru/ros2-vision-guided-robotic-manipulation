"""Gazebo Harmonic work cell: UR5e + gripper + RGB-D camera + table + cubes.

Starts gz-sim, robot_state_publisher, the robot spawner, ros2_control controllers
(joint_state_broadcaster, scaled_joint_trajectory_controller, gripper_controller)
and the ros_gz bridge. After spawning, all DetachableJoint grasp-assist joints are
released so the cubes rest freely on the table.

    ros2 launch vision_manipulation simulation.launch.py gui:=false
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, RegisterEventHandler, TimerAction)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

OBJECTS = ['red_cube', 'green_cube', 'blue_cube']


def generate_launch_description():
    share = get_package_share_directory('vision_manipulation')
    urdf = os.path.join(share, 'robot_description', 'urdf', 'ur5e_pick_place.urdf.xacro')
    world = os.path.join(share, 'simulation', 'worlds', 'pick_place.sdf')
    controllers = os.path.join(share, 'config', 'gz_controllers.yaml')
    bridge_cfg = os.path.join(share, 'config', 'ros_gz_bridge.yaml')
    gui = LaunchConfiguration('gui')

    robot_description = ParameterValue(
        Command(['xacro ', urdf, ' simulation_controllers:=', controllers]), value_type=str)

    def gz(args, condition):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': args, 'on_exit_shutdown': 'true'}.items(),
            condition=condition)

    gz_gui = gz(f'-r -v 2 {world}', IfCondition(gui))
    gz_headless = gz(f'-s -r -v 2 --headless-rendering {world}', UnlessCondition(gui))

    spawn = Node(package='ros_gz_sim', executable='create', output='screen',
                 arguments=['-topic', 'robot_description', '-name', 'ur', '-allow_renaming', 'false'])

    def spawner(name):
        return Node(package='controller_manager', executable='spawner', output='screen',
                    arguments=[name, '--controller-manager', '/controller_manager',
                               '--controller-manager-timeout', '120'])

    release_objects = [
        ExecuteProcess(cmd=['gz', 'topic', '-t', f'/gripper/detach/{o}', '-m', 'gz.msgs.Empty',
                            '-p', ' '], output='log') for o in OBJECTS]

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Start the Gazebo GUI'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(share, 'simulation', 'models')),
        gz_gui,
        gz_headless,
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description, 'use_sim_time': True}]),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[
            TimerAction(period=4.0, actions=release_objects),
            spawner('joint_state_broadcaster'),
            spawner('scaled_joint_trajectory_controller'),
            spawner('gripper_controller'),
        ])),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': bridge_cfg, 'use_sim_time': True}]),
    ])

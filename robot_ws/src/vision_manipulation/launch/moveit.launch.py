"""MoveIt 2 move_group for the UR5e + gripper work cell (OMPL, KDL IK).

Reuses kinematics / joint limits / planner configs from ur_moveit_config and
replaces the URDF, SRDF and controller mapping with this project's versions.

    ros2 launch vision_manipulation moveit.launch.py rviz:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    share = get_package_share_directory('vision_manipulation')
    desc = os.path.join(share, 'robot_description')
    use_sim_time = LaunchConfiguration('use_sim_time')

    moveit_config = (
        MoveItConfigsBuilder('ur', package_name='ur_moveit_config')
        .robot_description(file_path=os.path.join(desc, 'urdf', 'ur5e_pick_place.urdf.xacro'))
        .robot_description_semantic(file_path=os.path.join(desc, 'config',
                                                           'ur5e_pick_place.srdf.xacro'))
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/joint_limits.yaml')
        .trajectory_execution(file_path=os.path.join(share, 'config', 'moveit_controllers.yaml'))
        .planning_scene_monitor(publish_robot_description=True,
                                publish_robot_description_semantic=True)
        .planning_pipelines(pipelines=['ompl'], default_planning_pipeline='ompl')
        .to_moveit_configs()
    )

    move_group = Node(
        package='moveit_ros_move_group', executable='move_group', output='screen',
        parameters=[moveit_config.to_dict(), {'use_sim_time': use_sim_time}])

    rviz = Node(
        package='rviz2', executable='rviz2', output='log', condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d', os.path.join(share, 'config', 'pick_place.rviz')],
        parameters=[moveit_config.robot_description, moveit_config.robot_description_semantic,
                    moveit_config.robot_description_kinematics, moveit_config.planning_pipelines,
                    moveit_config.joint_limits, {'use_sim_time': use_sim_time}])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        move_group,
        rviz,
    ])

"""Full demo: Gazebo simulation + MoveIt move_group + perception/manipulation pipeline.

    ros2 launch vision_manipulation bringup.launch.py gui:=true rviz:=true
    ros2 service call /manipulation_controller/pick_and_place std_srvs/srv/Trigger
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    launch_dir = os.path.join(get_package_share_directory('vision_manipulation'), 'launch')

    def include(name, args):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, name)),
            launch_arguments=args.items())

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('target_class', default_value='red_cube'),
        DeclareLaunchArgument('device', default_value='cpu'),
        include('simulation.launch.py', {'gui': LaunchConfiguration('gui')}),
        TimerAction(period=5.0, actions=[
            include('moveit.launch.py', {'rviz': LaunchConfiguration('rviz')}),
            include('pipeline.launch.py', {'target_class': LaunchConfiguration('target_class'),
                                           'device': LaunchConfiguration('device')}),
        ]),
    ])

"""The five pipeline nodes (camera interface, detector, localizer, controller, verifier).

    ros2 launch vision_manipulation pipeline.launch.py target_class:=green_cube
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('vision_manipulation'), 'config',
                          'pick_place.yaml')
    root = os.environ.get('VISION_MANIPULATION_ROOT', '')
    default_model = os.path.join(root, 'models', 'pick_place_yolo11n.pt') if root else ''
    common = {'use_sim_time': LaunchConfiguration('use_sim_time'),
              'target_class': LaunchConfiguration('target_class')}

    def node(name, extra=None):
        return Node(package='vision_manipulation', executable=name, name=name, output='screen',
                    parameters=[params, common, extra or {}])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('target_class', default_value='red_cube'),
        DeclareLaunchArgument('model_path', default_value=default_model,
                              description='YOLO weights (.pt); "" = detector default'),
        DeclareLaunchArgument('device', default_value='cpu'),
        node('image_subscriber'),
        node('object_detector', {'model_path': LaunchConfiguration('model_path'),
                                 'device': LaunchConfiguration('device')}),
        node('object_localizer'),
        node('manipulation_controller'),
        node('task_verifier'),
    ])

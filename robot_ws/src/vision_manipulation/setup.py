import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'vision_manipulation'
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..', '..'))


def tree(src_root, dst_root):
    """data_files entries that mirror a repository directory into share/<pkg>/<dst_root>."""
    entries = []
    for dirpath, _, files in os.walk(os.path.join(REPO, src_root)):
        if files:
            rel = os.path.relpath(dirpath, REPO)
            dst = os.path.join('share', package_name, dst_root, os.path.relpath(rel, src_root))
            # colcon requires source paths relative to this setup.py
            entries.append((os.path.normpath(dst),
                            [os.path.relpath(os.path.join(dirpath, f), HERE) for f in files]))
    return entries


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
    ] + tree('robot_description', 'robot_description') + tree('simulation', 'simulation'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Ram Kowluru',
    maintainer_email='ram.kowluru@example.com',
    description='Vision-guided pick-and-place with YOLO, TF2, MoveIt 2 and Gazebo',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'image_subscriber = vision_manipulation.image_subscriber:main',
            'object_detector = vision_manipulation.object_detector:main',
            'object_localizer = vision_manipulation.object_localizer:main',
            'manipulation_controller = vision_manipulation.manipulation_controller:main',
            'task_verifier = vision_manipulation.task_verifier:main',
        ],
    },
)

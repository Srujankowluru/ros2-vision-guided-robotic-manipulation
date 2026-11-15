#!/usr/bin/env python3
"""Render a labelled detection/localization dataset from the Gazebo camera.

For every sample the cubes are teleported to random, non-overlapping poses on the
table (sometimes a cube is hidden to create negatives), the simulation settles,
and one synchronised RGB + depth + CameraInfo frame is captured.

Labels are NOT hand-drawn and NOT colour thresholds: each cube's 8 ground-truth
corners (from its commanded pose and known size) are transformed with TF into
the camera optical frame and projected with the camera intrinsics; the YOLO box
is the tight bounding rectangle of the projected corners.

Output (data/ is git-ignored):
    data/pick_place_yolo/images/{train,val}/NNNN.png
    data/pick_place_yolo/labels/{train,val}/NNNN.txt   (YOLO: class cx cy w h, normalised)
    data/pick_place_yolo/meta/{train,val}/NNNN.npz     (depth [m], K, T_base_camera, GT poses)
    data/pick_place_yolo/dataset.yaml

Requires the simulation to be running:  scripts/start_stack.sh sim
    python scripts/collect_sim_dataset.py --train 240 --val 60
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_tools import HIDDEN_POSE, TABLE_Z_WORLD, release_all_objects, set_model_pose  # noqa: E402

from vision_manipulation.geometry import (CameraIntrinsics, apply_transform, box_corners,  # noqa: E402
                                          invert_transform, project)
from vision_manipulation.ros_utils import transform_to_matrix  # noqa: E402

CLASSES = ['red_cube', 'green_cube', 'blue_cube']
SIZE = 0.05
X_RANGE, Y_RANGE = (0.30, 0.78), (-0.42, 0.42)   # world frame, on the table and in view
MIN_SEPARATION = 0.10


class Collector(Node):
    def __init__(self):
        super().__init__('dataset_collector',
                         parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.rgb = self.depth = self.info = None
        self.create_subscription(Image, '/camera/image', self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/depth_image', self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)

    def on_rgb(self, m):
        self.rgb = m

    def on_depth(self, m):
        self.depth = m

    def on_info(self, m):
        self.info = m

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def fresh_frame(self, after_ns, timeout=10.0):
        """Wait for an RGB and depth frame both stamped after ``after_ns`` (sim time)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.rgb is None or self.depth is None or self.info is None:
                continue
            t_rgb = Time.from_msg(self.rgb.header.stamp).nanoseconds
            t_d = Time.from_msg(self.depth.header.stamp).nanoseconds
            if t_rgb > after_ns and t_d > after_ns and abs(t_rgb - t_d) < 5e7:
                return self.rgb, self.depth, self.info
        raise TimeoutError('no fresh camera frame')


def random_layout(rng):
    placed = {}
    for name in CLASSES:
        if rng.random() < 0.12:     # occasionally absent
            continue
        for _ in range(100):
            x, y = rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)
            if all(np.hypot(x - px, y - py) > MIN_SEPARATION for px, py, _ in placed.values()):
                placed[name] = (x, y, rng.uniform(-np.pi, np.pi))
                break
    return placed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', type=int, default=240)
    ap.add_argument('--val', type=int, default=60)
    ap.add_argument('--out', default='data/pick_place_yolo')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--settle', type=float, default=0.6, help='seconds to let physics settle')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    release_all_objects(CLASSES)
    rclpy.init()
    node = Collector()
    node.spin_for(2.0)
    T_world_base = transform_to_matrix(node.tf_buffer.lookup_transform('world', 'base_link', Time()))
    T_base_world = invert_transform(T_world_base)

    stats = {'images': 0, 'boxes': 0, 'per_class': {c: 0 for c in CLASSES}}
    for split, count in (('train', args.train), ('val', args.val)):
        for sub in ('images', 'labels', 'meta'):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            layout = random_layout(rng)
            for name in CLASSES:
                if name in layout:
                    x, y, yaw = layout[name]
                    set_model_pose(name, x, y, TABLE_Z_WORLD + SIZE / 2 + 0.001, yaw)
                else:
                    set_model_pose(name, *HIDDEN_POSE)
            request_ns = node.get_clock().now().nanoseconds
            node.spin_for(args.settle)
            rgb, depth, info = node.fresh_frame(request_ns + int(args.settle * 0.5e9))

            tf = node.tf_buffer.lookup_transform('base_link', rgb.header.frame_id, Time())
            T_base_cam = transform_to_matrix(tf)
            T_cam_base = invert_transform(T_base_cam)
            intr = CameraIntrinsics.from_k(info.k, info.width, info.height)

            lines, gt = [], {}
            for name, (x, y, yaw) in layout.items():
                center_base = apply_transform(T_base_world, [x, y, TABLE_Z_WORLD + SIZE / 2])[0]
                gt[name] = {'position': center_base.tolist(), 'yaw': yaw}
                uv, front = project(apply_transform(T_cam_base, box_corners(center_base, [SIZE] * 3, yaw)),
                                    intr)
                if not front.all():
                    continue
                x1, y1 = np.clip(uv.min(0), 0, [intr.width - 1, intr.height - 1])
                x2, y2 = np.clip(uv.max(0), 0, [intr.width - 1, intr.height - 1])
                if x2 - x1 < 3 or y2 - y1 < 3:
                    continue
                cls = CLASSES.index(name)
                lines.append(f'{cls} {(x1 + x2) / 2 / intr.width:.6f} {(y1 + y2) / 2 / intr.height:.6f} '
                             f'{(x2 - x1) / intr.width:.6f} {(y2 - y1) / intr.height:.6f}')
                stats['per_class'][name] += 1

            stem = f'{i:04d}'
            cv2.imwrite(str(out / 'images' / split / f'{stem}.png'),
                        node.bridge.imgmsg_to_cv2(rgb, 'bgr8'))
            (out / 'labels' / split / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
            np.savez_compressed(out / 'meta' / split / f'{stem}.npz',
                                depth=node.bridge.imgmsg_to_cv2(depth, 'passthrough').astype(np.float32),
                                depth_encoding=depth.encoding, k=np.asarray(info.k),
                                width=info.width, height=info.height, T_base_camera=T_base_cam,
                                ground_truth=json.dumps(gt))
            stats['images'] += 1
            stats['boxes'] += len(lines)
            if (i + 1) % 20 == 0:
                print(f'{split}: {i + 1}/{count}', flush=True)

    (out / 'dataset.yaml').write_text(
        f'path: {out.resolve()}\ntrain: images/train\nval: images/val\n'
        f'names:\n' + ''.join(f'  {i}: {c}\n' for i, c in enumerate(CLASSES)))
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # restore the default scene
    for name, (x, y, yaw) in {'red_cube': (0.50, -0.15, 0.0), 'green_cube': (0.62, 0.02, 0.3),
                              'blue_cube': (0.40, -0.32, -0.2)}.items():
        set_model_pose(name, x, y, TABLE_Z_WORLD + SIZE / 2, yaw)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

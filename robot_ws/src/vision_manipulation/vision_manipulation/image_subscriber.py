"""Camera interface node.

Subscribes to the raw RGB, depth and CameraInfo topics of the (simulated or real)
RGB-D camera, time-synchronises them, validates them and republishes a throttled,
consistent triplet for the perception pipeline:

    /vision/rgb          sensor_msgs/Image       (bgr8 / rgb8, unchanged)
    /vision/depth        sensor_msgs/Image       (32FC1 metres or 16UC1 millimetres, unchanged)
    /vision/camera_info  sensor_msgs/CameraInfo

All three share the same header stamp, so downstream nodes can match them exactly.
Remap the input topics to use a real camera driver instead of Gazebo.
"""
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

SUPPORTED_RGB = ('rgb8', 'bgr8')
SUPPORTED_DEPTH = ('32FC1', '16UC1', 'mono16')


class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('image_subscriber')
        self.declare_parameter('rgb_topic', '/camera/image')
        self.declare_parameter('depth_topic', '/camera/depth_image')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('output_rate_hz', 2.0)
        self.declare_parameter('sync_slop_s', 0.05)
        self.declare_parameter('min_valid_depth_fraction', 0.5)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        rate = float(gp('output_rate_hz'))
        self.min_period_ns = int(1e9 / rate) if rate > 0 else 0
        self.min_valid_depth_fraction = float(gp('min_valid_depth_fraction'))
        self.last_output_ns = 0
        self.stats = {'received': 0, 'published': 0, 'rejected': 0}

        subs = [
            message_filters.Subscriber(self, Image, gp('rgb_topic'), qos_profile=qos_profile_sensor_data),
            message_filters.Subscriber(self, Image, gp('depth_topic'), qos_profile=qos_profile_sensor_data),
            message_filters.Subscriber(self, CameraInfo, gp('camera_info_topic'),
                                       qos_profile=qos_profile_sensor_data),
        ]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=10,
                                                                slop=float(gp('sync_slop_s')))
        self.sync.registerCallback(self.on_frames)

        self.rgb_pub = self.create_publisher(Image, '/vision/rgb', 5)
        self.depth_pub = self.create_publisher(Image, '/vision/depth', 5)
        self.info_pub = self.create_publisher(CameraInfo, '/vision/camera_info', 5)
        self.create_timer(10.0, self.report)
        self.get_logger().info(
            f"waiting for {gp('rgb_topic')}, {gp('depth_topic')}, {gp('camera_info_topic')}")

    def validate(self, rgb: Image, depth: Image, info: CameraInfo):
        if rgb.encoding not in SUPPORTED_RGB:
            return f'unsupported RGB encoding {rgb.encoding}'
        if depth.encoding not in SUPPORTED_DEPTH:
            return f'unsupported depth encoding {depth.encoding}'
        if (rgb.width, rgb.height) != (depth.width, depth.height):
            return (f'RGB {rgb.width}x{rgb.height} and depth {depth.width}x{depth.height} '
                    'are not registered (different sizes)')
        if (info.width, info.height) != (rgb.width, rgb.height):
            return 'camera_info size does not match the image'
        if info.k[0] <= 0 or info.k[4] <= 0:
            return 'camera_info has no valid intrinsics'
        if not rgb.header.frame_id:
            return 'image has an empty frame_id (TF lookup impossible)'
        dtype = np.float32 if depth.encoding == '32FC1' else np.uint16
        d = np.frombuffer(depth.data, dtype=dtype)
        valid = np.isfinite(d) & (d > 0) if dtype == np.float32 else d > 0
        frac = float(valid.mean()) if d.size else 0.0
        if frac < self.min_valid_depth_fraction:
            return f'only {frac:.0%} valid depth pixels'
        return None

    def on_frames(self, rgb: Image, depth: Image, info: CameraInfo):
        self.stats['received'] += 1
        now_ns = self.get_clock().now().nanoseconds
        if self.min_period_ns and now_ns - self.last_output_ns < self.min_period_ns:
            return
        problem = self.validate(rgb, depth, info)
        if problem:
            self.stats['rejected'] += 1
            self.get_logger().warn(f'frame rejected: {problem}', throttle_duration_sec=5.0)
            return
        self.last_output_ns = now_ns
        depth.header = rgb.header
        info.header = rgb.header
        self.rgb_pub.publish(rgb)
        self.depth_pub.publish(depth)
        self.info_pub.publish(info)
        self.stats['published'] += 1

    def report(self):
        s = self.stats
        if s['received'] == 0:
            self.get_logger().warn('no synchronised RGB-D frames received yet')
        else:
            self.get_logger().info(
                f"frames received={s['received']} published={s['published']} rejected={s['rejected']}")


def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

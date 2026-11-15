"""YOLO detection node.

    in : /vision/rgb                  sensor_msgs/Image
    out: /vision/detections           vision_msgs/Detection2DArray (header copied from the image)
         /vision/detections_image     sensor_msgs/Image (annotated, optional)
"""
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .detection import YoloDetector, default_model_path, draw_detections


class ObjectDetector(Node):
    def __init__(self):
        super().__init__('object_detector')
        self.declare_parameter('model_path', '')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('image_size', 640)
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('publish_annotated', True)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        weights = gp('model_path') or str(default_model_path())
        try:
            self.detector = YoloDetector(weights, confidence=float(gp('confidence_threshold')),
                                         iou=float(gp('iou_threshold')),
                                         image_size=int(gp('image_size')), device=str(gp('device')))
        except Exception as exc:  # missing weights / ultralytics not installed
            self.get_logger().fatal(f'could not load YOLO model {weights!r}: {exc}')
            raise
        self.get_logger().info(
            f'loaded {self.detector.weights} on {gp("device")}; classes: '
            f'{list(self.detector.class_names.values())[:10]}')

        self.publish_annotated = bool(gp('publish_annotated'))
        self.bridge = CvBridge()
        self.det_pub = self.create_publisher(Detection2DArray, '/vision/detections', 5)
        self.vis_pub = self.create_publisher(Image, '/vision/detections_image', 2)
        self.create_subscription(Image, '/vision/rgb', self.on_image, 2)
        self.latency_ms = []

    def on_image(self, msg: Image):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'cv_bridge conversion failed: {exc}')
            return
        t0 = time.perf_counter()
        try:
            detections = self.detector.detect(image)
        except Exception as exc:
            self.get_logger().error(f'inference failed: {exc}', throttle_duration_sec=5.0)
            return
        self.latency_ms.append(1000.0 * (time.perf_counter() - t0))

        out = Detection2DArray()
        out.header = msg.header
        for d in detections:
            det = Detection2D()
            det.header = msg.header
            det.id = d.label
            cx, cy = d.center
            det.bbox.center.position.x = cx
            det.bbox.center.position.y = cy
            det.bbox.size_x = d.width
            det.bbox.size_y = d.height
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = d.label
            hyp.hypothesis.score = d.confidence
            det.results.append(hyp)
            out.detections.append(det)
        self.det_pub.publish(out)

        if self.publish_annotated and self.vis_pub.get_subscription_count() > 0:
            vis = self.bridge.cv2_to_imgmsg(draw_detections(image, detections), encoding='bgr8')
            vis.header = msg.header
            self.vis_pub.publish(vis)

        if len(self.latency_ms) % 20 == 0:
            recent = self.latency_ms[-20:]
            self.get_logger().info(
                f'{len(detections)} detections '
                f'({", ".join(f"{d.label}:{d.confidence:.2f}" for d in detections)}); '
                f'mean inference {sum(recent) / len(recent):.1f} ms')


def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

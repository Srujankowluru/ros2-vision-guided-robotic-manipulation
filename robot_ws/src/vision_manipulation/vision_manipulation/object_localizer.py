"""3D object localization node.

    in : /vision/detections   vision_msgs/Detection2DArray
         /vision/depth        sensor_msgs/Image (same stamp as the detections)
         /vision/camera_info  sensor_msgs/CameraInfo
         TF                   <camera optical frame> -> <robot_frame>
    out: /vision/objects_3d   vision_msgs/Detection3DArray in robot_frame
                              (bbox.center = estimated object centre, orientation = yaw)
         /vision/object_markers visualization_msgs/MarkerArray (RViz)
         /vision/rejected_objects std_msgs/String, JSON {label: "STATUS: reason"} per frame
         /vision/perception_report std_msgs/String, JSON per frame (pointcloud mode): decision, source and
                                   both estimates for every detection

Detections that fail validation (bad box, missing/out-of-range depth, no object
points above the table, unreachable) are dropped from /vision/objects_3d; the
reason is logged and published on /vision/rejected_objects.

localization_method 'baseline' (default) is the original estimator. 'pointcloud' runs
perception_pipeline.py and gates its output (process_pointcloud): an accepted pose must agree
with the baseline estimate, and the baseline only takes over when the new estimator gives no pose.
"""
import json
from collections import Counter, deque

import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from .detection import Detection
from .geometry import CameraIntrinsics, depth_to_metres, yaw_to_quaternion
from .localization import LocalizationResult, LocalizerConfig, localize_detection
from .perception_pipeline import PerceptionPipeline, PipelineConfig, gate
from .ros_utils import transform_to_matrix


class ObjectLocalizer(Node):
    def __init__(self):
        super().__init__('object_localizer')
        defaults = LocalizerConfig()
        self.declare_parameter('robot_frame', 'base_link')
        self.declare_parameter('object_classes', ['red_cube', 'green_cube', 'blue_cube'])
        self.declare_parameter('object_sizes_m', [0.05, 0.05, 0.05])
        self.declare_parameter('tf_timeout_s', 0.3)
        for name in ('min_depth_m', 'max_depth_m', 'bbox_shrink', 'min_valid_depth_fraction',
                     'min_bbox_px', 'min_confidence', 'support_plane_z', 'support_plane_margin_m',
                     'min_reach_m', 'max_reach_m'):
            self.declare_parameter(name, float(getattr(defaults, name)))
        # 'baseline': the original box + depth-points estimator (default, behaviour unchanged).
        # 'pointcloud': mask + point-cloud geometry with uncertainty, grasp candidates and an accept/reobserve/reject
        # decision (perception_pipeline.py). Evaluated on synthetic scenes only; see docs/perception_upgrade.md.
        self.declare_parameter('localization_method', 'baseline')
        self.declare_parameter('instruction', '')
        # pointcloud mode only: see process_pointcloud
        self.declare_parameter('verify_with_baseline', True)
        self.declare_parameter('max_estimator_disagreement_m', 0.015)
        self.declare_parameter('fallback_to_baseline', True)
        self.declare_parameter('workspace_min', list(defaults.workspace_min))
        self.declare_parameter('workspace_max', list(defaults.workspace_max))

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        classes, sizes = list(gp('object_classes')), list(gp('object_sizes_m'))
        if len(classes) != len(sizes):
            raise ValueError('object_classes and object_sizes_m must have the same length')
        self.cfg = LocalizerConfig(
            **{n: float(gp(n)) for n in ('min_depth_m', 'max_depth_m', 'bbox_shrink',
                                         'min_valid_depth_fraction', 'min_bbox_px',
                                         'min_confidence', 'support_plane_z',
                                         'support_plane_margin_m',
                                         'min_reach_m', 'max_reach_m')},
            object_sizes_m=dict(zip(classes, map(float, sizes))),
            workspace_min=tuple(gp('workspace_min')), workspace_max=tuple(gp('workspace_max')))
        self.robot_frame = gp('robot_frame')
        self.method = str(gp('localization_method'))
        if self.method not in ('baseline', 'pointcloud'):
            raise ValueError(f"localization_method must be 'baseline' or 'pointcloud', got {self.method!r}")
        self.pipeline_cfg = PipelineConfig(object_sizes_m=dict(self.cfg.object_sizes_m),
                                           workspace_min=self.cfg.workspace_min, workspace_max=self.cfg.workspace_max)
        self.tf_timeout = Duration(seconds=float(gp('tf_timeout_s')))

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.depth_cache = deque(maxlen=10)
        self.intrinsics = None
        self.rejections = Counter()

        self.create_subscription(CameraInfo, '/vision/camera_info', self.on_info, 5)
        self.create_subscription(Image, '/vision/depth', lambda m: self.depth_cache.append(m), 5)
        self.create_subscription(Detection2DArray, '/vision/detections', self.on_detections, 5)
        self.obj_pub = self.create_publisher(Detection3DArray, '/vision/objects_3d', 5)
        self.marker_pub = self.create_publisher(MarkerArray, '/vision/object_markers', 5)
        self.rejected_pub = self.create_publisher(String, '/vision/rejected_objects', 5)
        self.report_pub = self.create_publisher(String, '/vision/perception_report', 5)
        self.get_logger().info(f'localizing into frame {self.robot_frame!r}')

    def on_info(self, msg: CameraInfo):
        self.intrinsics = CameraIntrinsics.from_k(msg.k, msg.width, msg.height)

    def find_depth(self, stamp):
        for m in reversed(self.depth_cache):
            if m.header.stamp == stamp:
                return m
        return None

    def on_detections(self, msg: Detection2DArray):
        if self.intrinsics is None:
            self.get_logger().warn('no camera_info yet', throttle_duration_sec=5.0)
            return
        depth_msg = self.find_depth(msg.header.stamp)
        if depth_msg is None:
            self.get_logger().warn('no depth image with the detection timestamp',
                                   throttle_duration_sec=5.0)
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.robot_frame, msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp), self.tf_timeout)
        except TransformException as exc:
            self.get_logger().warn(f'TF {msg.header.frame_id}->{self.robot_frame} unavailable: {exc}',
                                   throttle_duration_sec=5.0)
            return
        T = transform_to_matrix(tf)
        depth = depth_to_metres(self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough'),
                                depth_msg.encoding)

        out = Detection3DArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.robot_frame
        markers = MarkerArray()
        markers.markers.append(Marker(action=Marker.DELETEALL))
        rejected = {}
        dets = []
        for d2 in msg.detections:
            if not d2.results:
                continue
            hyp = max(d2.results, key=lambda r: r.hypothesis.score)
            cx, cy = d2.bbox.center.position.x, d2.bbox.center.position.y
            dets.append(Detection(label=hyp.hypothesis.class_id, confidence=hyp.hypothesis.score,
                                  x1=cx - d2.bbox.size_x / 2, y1=cy - d2.bbox.size_y / 2,
                                  x2=cx + d2.bbox.size_x / 2, y2=cy + d2.bbox.size_y / 2))
        if self.method == 'pointcloud':
            self.process_pointcloud(dets, depth, T, out, markers, rejected)
            dets = []
        for det in dets:
            res = localize_detection(det, depth, self.intrinsics, T, self.cfg)
            if not res.ok:
                self.rejections[res.status] += 1
                rejected[det.label] = f'{res.status}: {res.reason}'
                self.get_logger().warn(f'{det.label}: {res.status} ({res.reason})',
                                       throttle_duration_sec=5.0)
                continue
            out.detections.append(self.make_detection3d(out.header, res))
            markers.markers.append(self.make_marker(out.header, res, len(markers.markers)))
        self.obj_pub.publish(out)
        self.marker_pub.publish(markers)
        self.rejected_pub.publish(String(data=json.dumps(rejected)))
        if out.detections:
            self.get_logger().info(
                ', '.join(f'{d.id}@({d.bbox.center.position.x:.3f}, {d.bbox.center.position.y:.3f}, '
                          f'{d.bbox.center.position.z:.3f})' for d in out.detections),
                throttle_duration_sec=5.0)

    def process_pointcloud(self, dets, depth, T, out, markers, rejected):
        """Mask + point-cloud pipeline, gated by perception_pipeline.gate before anything reaches the controller:
        an accepted pose must agree with the baseline estimate on the same detection, and the baseline pose is used
        only when the pipeline produced no pose. Every decision, with both estimates, goes to /vision/perception_report."""
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        try:
            pipe = PerceptionPipeline(self.intrinsics, T, self.pipeline_cfg)
            result = pipe.process(depth, dets, instruction=str(gp('instruction')) or None)
            reports, selection = result.objects, {'action': result.selection.action, 'reason': result.selection.reason}
            depth_stats = result.depth_stats
        except Exception as exc:  # noqa: BLE001 - the baseline must still be able to take over
            self.get_logger().error(f'point-cloud pipeline failed: {exc!r}', throttle_duration_sec=5.0)
            reports, selection, depth_stats = [None] * len(dets), {'action': 'error', 'reason': repr(exc)}, None
        entries = []
        for det, rep in zip(dets, reports):
            base = localize_detection(det, depth, self.intrinsics, T, self.cfg)
            g = gate(rep, base, bool(gp('verify_with_baseline')), float(gp('max_estimator_disagreement_m')),
                     bool(gp('fallback_to_baseline')))
            entry = {'label': det.label, 'confidence': det.confidence, 'source': g.source,
                     'disagreement_xy_m': g.disagreement_xy_m,
                     'pointcloud': rep.to_dict() if rep is not None else None,
                     'baseline': {'status': base.status, 'reason': base.reason,
                                  'position': None if base.position is None else [float(v) for v in base.position]}}
            if g.source is not None:
                # for 'pointcloud' the yaw is the grasp candidate's tool yaw, which is what the planner expects
                res = LocalizationResult(det.label, det.confidence, 'OK', 'ok', position=g.position, yaw=g.yaw)
                out.detections.append(self.make_detection3d(out.header, res))
                markers.markers.append(self.make_marker(out.header, res, len(markers.markers)))
                entry['published'] = [float(v) for v in g.position]
                if g.source == 'baseline_fallback':
                    entry['fallback_because'] = g.status
            else:
                entry['refused'] = g.status
                self.rejections[g.status.split(':')[0]] += 1
                rejected[det.label] = g.status
                self.get_logger().warn(f'{det.label}: {g.status}', throttle_duration_sec=5.0)
            entries.append(entry)
        self.report_pub.publish(String(data=json.dumps({'stamp_ns': Time.from_msg(out.header.stamp).nanoseconds,
                                                        'selection': selection, 'depth': depth_stats,
                                                        'objects': entries}, default=float)))

    def make_detection3d(self, header, res):
        d = Detection3D()
        d.header = header
        d.id = res.label
        p = d.bbox.center.position
        p.x, p.y, p.z = (float(v) for v in res.position)
        q = d.bbox.center.orientation
        q.x, q.y, q.z, q.w = yaw_to_quaternion(res.yaw)
        s = self.cfg.object_sizes_m.get(res.label, 0.0)
        d.bbox.size.x = d.bbox.size.y = d.bbox.size.z = s
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = res.label
        hyp.hypothesis.score = float(res.confidence)
        hyp.pose.pose = d.bbox.center
        d.results.append(hyp)
        return d

    def make_marker(self, header, res, idx):
        m = Marker()
        m.header = header
        m.ns, m.id, m.type, m.action = 'objects', idx, Marker.CUBE, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in res.position)
        q = yaw_to_quaternion(res.yaw)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
        s = self.cfg.object_sizes_m.get(res.label, 0.03)
        m.scale.x = m.scale.y = m.scale.z = s
        rgb = {'red_cube': (1.0, 0.1, 0.1), 'green_cube': (0.1, 0.8, 0.1),
               'blue_cube': (0.1, 0.3, 1.0)}.get(res.label, (1.0, 1.0, 0.0))
        m.color.r, m.color.g, m.color.b = rgb
        m.color.a = 0.6
        m.lifetime = Duration(seconds=2.0).to_msg()
        return m


def main(args=None):
    rclpy.init(args=args)
    node = ObjectLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

"""Small helpers shared by the ROS nodes."""
import time

from .geometry import transform_matrix


def transform_to_matrix(tf_stamped):
    """geometry_msgs/TransformStamped -> 4x4 matrix mapping child-frame points into the parent frame."""
    t = tf_stamped.transform.translation
    q = tf_stamped.transform.rotation
    return transform_matrix((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))


def wait_for_future(future, timeout_s: float):
    """Block (polling) until an rclpy future completes. Requires a multi-threaded executor
    so the future can be completed by another thread. Returns the result or None on timeout."""
    deadline = time.monotonic() + timeout_s
    while not future.done():
        if time.monotonic() > deadline:
            return None
        time.sleep(0.01)
    return future.result()

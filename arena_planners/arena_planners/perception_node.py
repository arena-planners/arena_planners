"""Perception node: person detections (lidar frame) -> arena_people_msgs/Pedestrians on perceived_peds (map frame)."""

from __future__ import annotations

import rclpy
import rclpy.duration
import rclpy.time
import tf2_ros
from arena_people_msgs.msg import Pedestrian, Pedestrians
from arena_rclpy_mixins.params import Param, ParamGroup
from arena_rclpy_mixins.spin import spin_node
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.node import Node
from tf2_geometry_msgs import do_transform_point
from vision_msgs.msg import Detection3DArray


class PerceptionParams(ParamGroup):
    DETECTIONS_TOPIC = Param[str](
        "detections_topic", "dr_spaam/detections", "Person detections to read (vision_msgs/Detection3DArray)."
    )
    OUTPUT_TOPIC = Param[str]("output_topic", "perceived_peds", "Where the perceived pedestrians are published.")
    TARGET_FRAME = Param[str]("target_frame", "map", "Frame the pedestrians are published in.")
    RADIUS = Param[float]("radius", 0.25, "Radius (m) given to every perceived pedestrian.")


def detections_to_pedestrians(
    detections: Detection3DArray, transform: TransformStamped, first_id: int, radius: float
) -> Pedestrians:
    """One Pedestrian per detection in the transform's frame, with ids first_id, first_id + 1, ... and no velocity."""
    out = Pedestrians()
    out.header.stamp = detections.header.stamp  # the sensor's time, so latency can be measured
    out.header.frame_id = transform.header.frame_id
    pedestrians: list[Pedestrian] = []
    for i, detection in enumerate(detections.detections):
        point = PointStamped()
        point.header = detections.header
        point.point = detection.results[0].pose.pose.position
        moved = do_transform_point(point, transform)

        pedestrian = Pedestrian()
        pedestrian.id = first_id + i
        pedestrian.name = f"detection_{pedestrian.id}"
        pedestrian.pose.position.x = moved.point.x
        pedestrian.pose.position.y = moved.point.y
        pedestrian.pose.orientation.w = 1.0
        pedestrian.radius = radius
        pedestrians.append(pedestrian)
    out.pedestrians = pedestrians
    return out


class PerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("perception")
        params = PerceptionParams(self)
        self.target_frame = params.TARGET_FRAME.value
        self.radius = params.RADIUS.value
        # No tracker yet: every detection gets a new id, never reused, so no planner mistakes two people for one.
        self.next_id = 1
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(Pedestrians, params.OUTPUT_TOPIC.value, 10)
        self.create_subscription(Detection3DArray, params.DETECTIONS_TOPIC.value, self.on_detections, 10)

    def on_detections(self, detections: Detection3DArray) -> None:
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                detections.header.frame_id,
                rclpy.time.Time.from_msg(detections.header.stamp),  # where the lidar was when it scanned
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
        except tf2_ros.TransformException as exc:
            self.get_logger().warn(f"perception: no transform for this scan: {exc}", throttle_duration_sec=5.0)
            return
        pedestrians = detections_to_pedestrians(detections, transform, self.next_id, self.radius)
        self.next_id += len(pedestrians.pedestrians)
        self.publisher.publish(pedestrians)


def main() -> None:
    rclpy.init()
    node = PerceptionNode()
    try:
        spin_node(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

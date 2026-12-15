"""Perception node: person detections (lidar frame) -> tracked arena_people_msgs/Pedestrians on perceived_peds (map)."""

from __future__ import annotations

import numpy as np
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

from arena_planners.people_tracker import PeopleTracker, TrackedPerson


class PerceptionParams(ParamGroup):
    DETECTIONS_TOPIC = Param[str](
        "detections_topic", "people_detections", "Person detections to read (vision_msgs/Detection3DArray)."
    )
    OUTPUT_TOPIC = Param[str]("output_topic", "perceived_peds", "Where the perceived pedestrians are published.")
    TARGET_FRAME = Param[str]("target_frame", "map", "Frame the pedestrians are published in.")
    RADIUS = Param[float]("radius", 0.25, "Radius (m) given to every perceived pedestrian.")


def detections_to_map_points(
    detections: Detection3DArray, transform: TransformStamped
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) x, y of every detection in the transform's frame, and their (N,) scores."""
    points = []
    scores = []
    for detection in detections.detections:
        point = PointStamped()
        point.header = detections.header
        point.point = detection.results[0].pose.pose.position
        moved = do_transform_point(point, transform)
        points.append((moved.point.x, moved.point.y))
        scores.append(detection.results[0].hypothesis.score)
    return np.array(points, dtype=float).reshape(-1, 2), np.array(scores, dtype=float)


def people_to_pedestrians(
    people: list[TrackedPerson], detections: Detection3DArray, frame_id: str, radius: float
) -> Pedestrians:
    out = Pedestrians()
    out.header.stamp = detections.header.stamp  # the sensor's time, so latency can be measured
    out.header.frame_id = frame_id
    pedestrians: list[Pedestrian] = []
    for person in people:
        pedestrian = Pedestrian()
        pedestrian.id = person.id
        pedestrian.name = f"track_{person.id}"
        pedestrian.pose.position.x = person.x
        pedestrian.pose.position.y = person.y
        pedestrian.pose.orientation.w = 1.0
        pedestrian.twist.linear.x = person.vx
        pedestrian.twist.linear.y = person.vy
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
        self.tracker = PeopleTracker()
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
        points, scores = detections_to_map_points(detections, transform)
        people = self.tracker.update(points, scores)
        self.publisher.publish(people_to_pedestrians(people, detections, transform.header.frame_id, self.radius))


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

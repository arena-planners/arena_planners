"""Perception node: person detections (sensor frame) -> tracked PedestrianFrame on perceived_peds (map frame)."""

from __future__ import annotations

import functools
from collections import deque

import numpy as np
import rclpy
import rclpy.time
import tf2_ros
from arena_people_msgs.msg import PedestrianFrame
from arena_rclpy_mixins.params import Param, ParamGroup, Range
from arena_rclpy_mixins.spin import spin_node
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.node import Node
from rclpy.task import Future
from std_msgs.msg import ColorRGBA
from tf2_geometry_msgs import do_transform_point
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from arena_planners.people_tracker import PeopleTracker, TrackedPerson

PERSON_HEIGHT = 1.8  # m, height of the rviz cylinder drawn for each perceived person
MAX_WAITING = 10  # scans waiting for their transform


class PerceptionParams(ParamGroup):
    DETECTIONS_TOPIC = Param[str](
        "detections_topic", "people_detections", "Person detections to read (vision_msgs/Detection3DArray)."
    )
    OUTPUT_TOPIC = Param[str]("output_topic", "perceived_peds", "Where the perceived pedestrians are published.")
    TARGET_FRAME = Param[str]("target_frame", "map", "Frame the pedestrians are published in.")
    RADIUS = Param[float]("radius", 0.25, "Radius (m) given to every perceived pedestrian.")
    PREDICT_FOR = Param[float](
        "predict_for",
        0.1,
        "Seconds a tracked person the detector misses is still published, at the predicted position.",
        constraint=Range(0.0, 1.0),
    )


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


def people_to_frame(
    people: list[TrackedPerson], detections: Detection3DArray, frame_id: str, radius: float
) -> PedestrianFrame:
    """The tracked people as one PedestrianFrame, with neutral values in the fields a detector cannot know."""
    n = len(people)
    out = PedestrianFrame()
    out.header.stamp = detections.header.stamp  # the sensor's time, so latency can be measured
    out.header.frame_id = frame_id
    position = []
    linear = []
    for person in people:
        position.extend([person.x, person.y, 0.0])
        linear.extend([person.vx, person.vy, 0.0])
    out.id = [person.id for person in people]
    out.name = [f"track_{person.id}" for person in people]
    out.agent_type = [""] * n
    out.model_uri = [""] * n
    out.position = position
    out.orientation = [0.0, 0.0, 0.0, 1.0] * n
    out.linear = linear
    out.angular = [0.0] * (3 * n)
    out.animation_state = [0] * n
    out.gait_phase = [0.0] * n
    out.gait_cadence = [0.0] * n
    out.radius = [radius] * n
    out.interaction_id = [-1] * n  # -1 = none
    out.interaction_type = [0] * n
    out.body_root_offset = [0.0] * (3 * n)
    out.driven_offset = [0] * (n + 1)
    out.device_kind = [""] * n
    out.device_offset = [0] * (n + 1)
    return out


def frame_to_markers(frame: PedestrianFrame) -> MarkerArray:
    """rviz markers of the perceived pedestrians: an orange see-through cylinder and the track id per person."""
    clear = Marker()
    clear.action = Marker.DELETEALL  # removes the people of the previous message
    markers = [clear]
    for i in range(len(frame.id)):
        x = frame.position[3 * i]
        y = frame.position[3 * i + 1]
        body = Marker()
        body.header = frame.header
        body.ns = "perceived"
        body.id = int(frame.id[i])
        body.type = Marker.CYLINDER
        body.pose.position.x = x
        body.pose.position.y = y
        body.pose.position.z = PERSON_HEIGHT / 2
        body.pose.orientation.w = 1.0
        body.scale.x = 2 * frame.radius[i]
        body.scale.y = 2 * frame.radius[i]
        body.scale.z = PERSON_HEIGHT
        body.color = ColorRGBA(r=1.0, g=0.45, b=0.1, a=0.5)  # see-through, so the simulated person shows inside
        markers.append(body)

        label = Marker()
        label.header = frame.header
        label.ns = "perceived_id"
        label.id = int(frame.id[i])
        label.type = Marker.TEXT_VIEW_FACING
        label.text = str(frame.id[i])
        label.pose.position.x = x
        label.pose.position.y = y
        label.pose.position.z = PERSON_HEIGHT + 0.3
        label.pose.orientation.w = 1.0
        label.scale.z = 0.4  # text height in m
        label.color = ColorRGBA(r=1.0, g=0.45, b=0.1, a=1.0)
        markers.append(label)
    out = MarkerArray()
    out.markers = markers
    return out


class PerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("perception")
        params = PerceptionParams(self)
        self.target_frame = params.TARGET_FRAME.value
        self.radius = params.RADIUS.value
        self.tracker = PeopleTracker(params.PREDICT_FOR.value)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(PedestrianFrame, params.OUTPUT_TOPIC.value, 10)
        self.marker_publisher = self.create_publisher(MarkerArray, params.OUTPUT_TOPIC.value + "/markers", 10)
        self.waiting: deque[Future] = deque()
        self.create_subscription(Detection3DArray, params.DETECTIONS_TOPIC.value, self.on_detections, 10)

    def on_detections(self, detections: Detection3DArray) -> None:
        """Publish the scan's people once the transform at its stamp is there."""
        ready = self.tf_buffer.wait_for_transform_async(
            self.target_frame, detections.header.frame_id, rclpy.time.Time.from_msg(detections.header.stamp)
        )
        self.waiting.append(ready)
        if len(self.waiting) > MAX_WAITING:
            self.waiting.popleft().cancel()
            self.get_logger().warning(
                f"perception: no transform from {detections.header.frame_id} to {self.target_frame} for a scan",
                throttle_duration_sec=5.0,
            )
        ready.add_done_callback(functools.partial(self.on_transform, detections))

    def on_transform(self, detections: Detection3DArray, ready: Future) -> None:
        if ready.cancelled():
            return
        self.waiting.remove(ready)
        stamp = rclpy.time.Time.from_msg(detections.header.stamp)
        transform = self.tf_buffer.lookup_transform(self.target_frame, detections.header.frame_id, stamp)
        points, scores = detections_to_map_points(detections, transform)
        people = self.tracker.update(points, scores, stamp.nanoseconds * 1e-9)
        frame = people_to_frame(people, detections, transform.header.frame_id, self.radius)
        self.publisher.publish(frame)
        self.marker_publisher.publish(frame_to_markers(frame))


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

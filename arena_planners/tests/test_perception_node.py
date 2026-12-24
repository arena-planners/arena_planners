"""perception_node moves person detections from the sensor frame into the map and publishes a PedestrianFrame."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("vision_msgs")
pytest.importorskip("trackers")

from geometry_msgs.msg import TransformStamped
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker

from arena_planners.people_tracker import TrackedPerson
from arena_planners.perception_node import (
    detections_to_map_points,
    frame_to_markers,
    people_to_frame,
)


def _detections(points: list[tuple[float, float]], score: float = 0.8) -> Detection3DArray:
    msg = Detection3DArray()
    msg.header.frame_id = "env_0/jackal/lidar_link"
    msg.header.stamp.sec = 12
    msg.header.stamp.nanosec = 300_000_000
    for x, y in points:
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.score = score
        hypothesis.pose.pose.position.x = x
        hypothesis.pose.pose.position.y = y
        detection = Detection3D()
        detection.results.append(hypothesis)
        msg.detections.append(detection)
    return msg


def _lidar_in_map(x: float, y: float, yaw: float) -> TransformStamped:
    transform = TransformStamped()
    transform.header.frame_id = "map"
    transform.child_frame_id = "env_0/jackal/lidar_link"
    transform.transform.translation.x = x
    transform.transform.translation.y = y
    transform.transform.rotation.z = math.sin(yaw / 2)
    transform.transform.rotation.w = math.cos(yaw / 2)
    return transform


def test_detections_are_moved_into_the_map_frame_with_their_scores():
    detections = _detections([(2.1, 0.4), (4.0, -1.2)], score=0.7)

    points, scores = detections_to_map_points(detections, _lidar_in_map(10.0, 5.0, math.pi / 2))

    assert points.tolist() == [pytest.approx([9.6, 7.1]), pytest.approx([11.2, 9.0])]
    assert scores.tolist() == pytest.approx([0.7, 0.7])


def test_no_detections_gives_no_points():
    points, scores = detections_to_map_points(_detections([]), _lidar_in_map(0.0, 0.0, 0.0))

    assert points.shape == (0, 2)
    assert scores.shape == (0,)


def test_tracked_people_become_a_frame_with_id_velocity_and_radius():
    people = [TrackedPerson(3, 1.0, 2.0, 0.5, -0.2), TrackedPerson(8, 4.0, 4.0, 0.0, 0.0)]

    out = people_to_frame(people, _detections([]), "map", 0.3)

    assert list(out.id) == [3, 8]
    assert list(out.position) == pytest.approx([1.0, 2.0, 0.0, 4.0, 4.0, 0.0])
    assert list(out.linear) == pytest.approx([0.5, -0.2, 0.0, 0.0, 0.0, 0.0])
    assert list(out.radius) == pytest.approx([0.3, 0.3])
    assert len(out.orientation) == 8
    assert list(out.driven_offset) == [0, 0, 0]
    assert out.header.frame_id == "map"


def test_header_keeps_the_scan_stamp_for_latency():
    out = people_to_frame([], _detections([]), "map", 0.25)

    assert (out.header.stamp.sec, out.header.stamp.nanosec) == (12, 300_000_000)


def test_perceived_people_become_a_cylinder_and_an_id_label_each():
    frame = people_to_frame([TrackedPerson(3, 1.0, 2.0, 0.5, -0.2)], _detections([]), "map", 0.3)

    markers = frame_to_markers(frame).markers

    assert markers[0].action == Marker.DELETEALL
    assert [m.type for m in markers[1:]] == [Marker.CYLINDER, Marker.TEXT_VIEW_FACING]
    assert (markers[1].pose.position.x, markers[1].pose.position.y) == pytest.approx((1.0, 2.0))
    assert markers[1].scale.x == pytest.approx(0.6)
    assert markers[2].text == "3"
    assert markers[1].header.frame_id == "map"

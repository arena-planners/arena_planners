"""perception_node turns person detections in the lidar frame into map-frame Pedestrians."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("vision_msgs")

from geometry_msgs.msg import TransformStamped
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from arena_planners.perception_node import detections_to_pedestrians


def _detections(points: list[tuple[float, float]]) -> Detection3DArray:
    msg = Detection3DArray()
    msg.header.frame_id = "env_0/jackal/lidar_link"
    msg.header.stamp.sec = 12
    msg.header.stamp.nanosec = 300_000_000
    for x, y in points:
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.score = 0.8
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


def test_detections_are_moved_into_the_map_frame():
    detections = _detections([(2.1, 0.4), (4.0, -1.2)])

    out = detections_to_pedestrians(detections, _lidar_in_map(10.0, 5.0, math.pi / 2), 101, 0.25)

    positions = [(p.pose.position.x, p.pose.position.y) for p in out.pedestrians]
    assert positions == [pytest.approx((9.6, 7.1)), pytest.approx((11.2, 9.0))]
    assert out.header.frame_id == "map"


def test_header_keeps_the_scan_stamp_for_latency():
    out = detections_to_pedestrians(_detections([(1.0, 0.0)]), _lidar_in_map(0.0, 0.0, 0.0), 1, 0.25)

    assert (out.header.stamp.sec, out.header.stamp.nanosec) == (12, 300_000_000)


def test_each_detection_gets_the_next_id_zero_velocity_and_the_radius():
    detections = _detections([(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])

    out = detections_to_pedestrians(detections, _lidar_in_map(0.0, 0.0, 0.0), 7, 0.3)

    assert [p.id for p in out.pedestrians] == [7, 8, 9]
    assert all(p.twist.linear.x == 0.0 and p.twist.linear.y == 0.0 for p in out.pedestrians)
    assert all(p.radius == pytest.approx(0.3) for p in out.pedestrians)


def test_no_detections_gives_an_empty_message():
    out = detections_to_pedestrians(_detections([]), _lidar_in_map(0.0, 0.0, 0.0), 1, 0.25)

    assert out.pedestrians == []

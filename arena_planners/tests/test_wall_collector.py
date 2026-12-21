"""Tests for WallSegmentsCollector on the env's world_markers."""

from __future__ import annotations

import numpy as np
import pytest

visualization_msgs = pytest.importorskip("visualization_msgs.msg")

from geometry_msgs.msg import Point  # noqa: E402
from rclpy.qos import DurabilityPolicy  # noqa: E402
from std_msgs.msg import ColorRGBA  # noqa: E402

from arena_planners.observations.data_sources.collectors import WallSegmentsCollector  # noqa: E402
from arena_planners.observations.pipeline import _TYPE_REGISTRY  # noqa: E402

_CLOSED = ColorRGBA(r=0.85, g=0.2, b=0.2, a=0.8)
_OPEN = ColorRGBA(r=0.2, g=0.8, b=0.3, a=0.8)


def _walls(*segments: tuple[float, float, float, float]) -> visualization_msgs.Marker:
    marker = visualization_msgs.Marker(ns="walls", type=visualization_msgs.Marker.LINE_LIST)
    for x0, y0, x1, y1 in segments:
        marker.points.extend((Point(x=x0, y=y0, z=0.03), Point(x=x1, y=y1, z=0.03)))
    return marker


def _doors(*doors: tuple[list[tuple[float, float]], ColorRGBA]) -> visualization_msgs.Marker:
    marker = visualization_msgs.Marker(ns="doors", type=visualization_msgs.Marker.TRIANGLE_LIST)
    for corners, color in doors:
        a, b, c, d = (Point(x=x, y=y, z=0.04) for x, y in corners)
        marker.points.extend((a, b, c, a, c, d))
        marker.colors.extend([color] * 6)
    return marker


def _segments(*markers: visualization_msgs.Marker) -> np.ndarray:
    collector = WallSegmentsCollector("walls", topic="world_markers")
    collector.update(visualization_msgs.MarkerArray(markers=list(markers)))
    return collector.get_observation()


def test_registered_for_marker_arrays_and_scoped_to_the_env():
    assert _TYPE_REGISTRY["visualization_msgs/MarkerArray"] is WallSegmentsCollector
    assert WallSegmentsCollector.simulation_scoped


def test_subscribes_transient_local_to_get_the_world_published_at_load():
    collector = WallSegmentsCollector("walls", topic="world_markers")
    assert collector.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL


def test_every_wall_line_becomes_a_segment():
    out = _segments(_walls((0, 0, 4, 0), (4, 0, 4, 3)))
    np.testing.assert_allclose(out, [[0, 0, 4, 0], [4, 0, 4, 3]])
    assert out.dtype == np.float32


def test_a_closed_door_blocks_along_its_long_axis_and_an_open_one_does_not():
    closed = ([(1.0, -0.1), (2.0, -0.1), (2.0, 0.1), (1.0, 0.1)], _CLOSED)
    opened = ([(5.0, 1.0), (5.2, 1.0), (5.2, 2.0), (5.0, 2.0)], _OPEN)
    np.testing.assert_allclose(_segments(_doors(closed, opened)), [[1.0, 0.0, 2.0, 0.0]], atol=1e-6)


def test_other_layers_and_an_empty_world_give_no_segments():
    zones = visualization_msgs.Marker(ns="zones", type=visualization_msgs.Marker.LINE_LIST)
    zones.points.extend((Point(x=0.0, y=0.0), Point(x=1.0, y=1.0)))
    assert _segments(zones).shape == (0, 4)
    assert _segments().shape == (0, 4)


def test_takes_the_world_without_a_header_stamp():
    assert not WallSegmentsCollector.stamped

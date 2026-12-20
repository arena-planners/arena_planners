"""LaserScanCollector turns a scan by the scanner's mount unless it is published in the base frame."""

from __future__ import annotations

import numpy as np
import pytest

sensor_msgs = pytest.importorskip("sensor_msgs.msg")

from arena_planners.observations.data_sources.collectors import LaserScanCollector  # noqa: E402

BEAMS = 360
UPSIDE_DOWN = {"base": "base_link", "yaw": 0.0, "flipped": True, "x": 0.0, "y": 0.0}


def _hit_ray(frame_id: str, beam: int, mount: dict | None) -> int:
    """The canonical ray that sees the one return of a full-circle scan, on `beam`."""
    ranges = np.full(BEAMS, 10.0, dtype=np.float32)
    ranges[beam] = 1.0
    scan = sensor_msgs.LaserScan(angle_min=0.0, angle_increment=2 * np.pi / BEAMS, range_min=0.1, range_max=10.0)
    scan.header.frame_id = frame_id
    scan.ranges = ranges.tolist()
    collector = LaserScanCollector("laser", topic="lidar", mount=mount)
    return int(np.argmin(collector._preprocess(scan)))


def test_a_scan_in_the_scanner_frame_is_turned_by_the_mount() -> None:
    assert (
        _hit_ray(
            "env_0/robot/lidar_link", 90, {"base": "base_link", "yaw": np.pi / 2, "flipped": False, "x": 0.0, "y": 0.0}
        )
        == 180
    )
    assert _hit_ray("env_0/robot/lidar_link", 90, UPSIDE_DOWN) == 270


def test_a_scan_in_the_base_frame_or_without_a_mount_keeps_its_bearings() -> None:
    assert _hit_ray("env_0/robot/base_link", 90, UPSIDE_DOWN) == 90
    assert _hit_ray("env_0/robot/lidar_link", 90, None) == 90

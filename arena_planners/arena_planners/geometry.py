"""Planner-side geometry helpers.

Shared between planner subprocesses (drlvo, crowdnav) for path-following
subgoal extraction. Pure numpy, no ROS, no rclpy.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np


class _Arc(NamedTuple):
    """The part of a path ahead of the robot, with the arc length at the end of each segment."""

    start: tuple[float, float]
    points: np.ndarray
    segments: np.ndarray
    ends: np.ndarray

    def at(self, distance: float) -> tuple[float, float]:
        i = int(np.searchsorted(self.ends, distance))
        if i == len(self.ends):
            return float(self.points[-1, 0]), float(self.points[-1, 1])
        seg = float(self.segments[i])
        if i == 0:
            s = distance / seg if seg > 0 else 0.0
            px, py = self.start
            return px + s * (float(self.points[0, 0]) - px), py + s * (float(self.points[0, 1]) - py)
        s = (distance - float(self.ends[i - 1])) / seg
        a, b = self.points[i - 1], self.points[i]
        return float(a[0] + s * (b[0] - a[0])), float(a[1] + s * (b[1] - a[1]))


def _arc(path: np.ndarray, robot_pose: np.ndarray) -> _Arc:
    """Arc of a non-empty path from the point closest to the robot."""
    pts = np.asarray(path[:, :2], dtype=np.float32)
    if pts.shape[0] == 1:
        return _Arc((float(pts[0, 0]), float(pts[0, 1])), pts, np.empty(0), np.empty(0))

    head = pts[:-1]
    delta = pts[1:] - head
    seg_len2 = (delta * delta).sum(axis=1)
    robot_xy = np.array((float(robot_pose[0]), float(robot_pose[1])), dtype=np.float32)
    offset = robot_xy - head
    along = np.divide((offset * delta).sum(axis=1), seg_len2, out=np.zeros_like(seg_len2), where=seg_len2 > 0)
    proj = head + np.clip(along, 0.0, 1.0)[:, None] * delta
    closest = int(np.argmin(((proj - robot_xy) ** 2).sum(axis=1)))

    px, py = float(proj[closest, 0]), float(proj[closest, 1])
    ahead = pts[closest + 1 :]
    segments = np.empty(len(ahead), dtype=np.float64)
    segments[0] = np.hypot(float(ahead[0, 0]) - px, float(ahead[0, 1]) - py)
    segments[1:] = np.hypot(delta[closest + 1 :, 0], delta[closest + 1 :, 1])
    return _Arc((px, py), ahead, segments, np.cumsum(segments))


def lookahead_on_path(
    path: np.ndarray,
    robot_pose: np.ndarray,
    lookahead: float,
) -> tuple[float, float] | None:
    """Pure-pursuit lookahead point on a path, returned in world frame.

    Args:
        path: (N, >=2) array of [x, y, ...] world-frame waypoints.
        robot_pose: (>=2,) array [x, y, ...] in the same frame as path.
        lookahead: target distance from robot along the path, in meters.

    Returns:
        (x, y) lookahead point in world frame, or None if path is empty.
        If the path is shorter than lookahead, returns the last path point.
    """
    if path.shape[0] == 0:
        return None

    return _arc(path, robot_pose).at(lookahead)


def lookahead_clear_on_path(
    path: np.ndarray,
    robot_pose: np.ndarray,
    lookahead: float,
    is_clear: Callable[[float, float], bool],
    *,
    step: float = 0.25,
    minimum: float = 0.3,
) -> tuple[float, float] | None:
    """Furthest lookahead point whose straight chord from the robot stays clear.

    Planners consuming this steer at the chord, not along the path, so a carrot in
    free space is not enough - the whole segment to it has to be traversable.
    Candidates are scanned inward from the end of the path rather than bisected: chord
    admissibility is not monotone in distance along the path.

    Falls back to the `minimum` carrot when nothing is clear, so a robot that has
    already drifted into an obstacle still gets a target to move toward instead of
    being handed its own position.
    """
    if path.shape[0] == 0:
        return None

    arc = _arc(path, robot_pose)
    rx, ry = float(robot_pose[0]), float(robot_pose[1])
    length = float(arc.ends[-1]) if len(arc.ends) else 0.0

    distances = []
    distance = minimum
    while distance <= lookahead:
        distances.append(distance)
        if distance >= length:
            break
        distance += step

    for distance in reversed(distances):
        x, y = arc.at(distance)
        samples = max(2, int(np.hypot(x - rx, y - ry) / 0.05))
        if all(is_clear(rx + (x - rx) * t, ry + (y - ry) * t) for t in np.linspace(0.0, 1.0, samples)):
            return x, y

    return arc.at(minimum)


def world_to_robot_frame(
    point: tuple[float, float],
    robot_pose: np.ndarray,
) -> tuple[float, float]:
    """Transform a world-frame (x, y) into the robot's local frame."""
    rx, ry, rtheta = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    cos_t = float(np.cos(rtheta))
    sin_t = float(np.sin(rtheta))
    dx = point[0] - rx
    dy = point[1] - ry
    return cos_t * dx + sin_t * dy, -sin_t * dx + cos_t * dy

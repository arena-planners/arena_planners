"""Topic-subscriber collectors. Each preprocess returns a wire-friendly value."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import arena_people_msgs.msg as arena_people_msgs
import geometry_msgs.msg as geometry_msgs
import nav_msgs.msg as nav_msgs
import numpy as np
import sensor_msgs.msg as sensor_msgs
import visualization_msgs.msg as visualization_msgs
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from ..utils.costmap import CostmapGrid
from ..utils.pose import Pose2DType, pose3d_to_pose2d
from ..utils.scan import canonical_scan
from ..utils.types import (
    ArenaPedestrianDetections,
    ImageData,
    LidarRanges,
    NavigationPath,
    Pose2D,
    RobotState,
    RobotVelocity,
    WallSegments,
)
from .base import Collector

_ENCODING_TABLE: dict[str, tuple[type, int]] = {
    "rgb8": (np.uint8, 3),
    "bgr8": (np.uint8, 3),
    "rgba8": (np.uint8, 4),
    "bgra8": (np.uint8, 4),
    "mono8": (np.uint8, 1),
    "mono16": (np.uint16, 1),
    "16UC1": (np.uint16, 1),
    "32FC1": (np.float32, 1),
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _apply_resize(arr: np.ndarray, output_size: tuple[int, int] | None) -> np.ndarray:
    if output_size is None:
        return arr
    import cv2

    if arr.dtype == np.uint8:
        h, w = arr.shape[:2]
        # area-downsample anti-aliases; nearest-neighbour on depth/float preserves valid ranges at edges.
        interp = cv2.INTER_AREA if (output_size[0] <= w and output_size[1] <= h) else cv2.INTER_LINEAR
    else:
        interp = cv2.INTER_NEAREST
    return cv2.resize(arr, output_size, interpolation=interp)


def _apply_normalize(arr: np.ndarray, mode: str | None) -> np.ndarray:
    if mode is None:
        return arr
    if mode == "unit":
        return arr.astype(np.float32) / 255.0
    if mode == "imagenet":
        f = arr.astype(np.float32) / 255.0
        return (f - _IMAGENET_MEAN) / _IMAGENET_STD
    if mode == "depth_mm_to_m":
        return (arr.astype(np.float32) / 1000.0).clip(0.0, 10.0)
    raise ValueError(f"unknown normalize mode {mode!r}; expected one of: unit, imagenet, depth_mm_to_m")


class LaserScanCollector(Collector[sensor_msgs.LaserScan, LidarRanges]):
    """The canonical scan at `canonical_beams` or the message's count, `mount` applied unless in its base frame."""

    def __init__(
        self,
        name: str,
        topic: str,
        canonical_beams: int | None = None,
        mount: dict | None = None,
        own: Sequence[Sequence[float]] = (),
        **kwargs,
    ) -> None:
        if canonical_beams is not None and (not isinstance(canonical_beams, int) or canonical_beams <= 0):
            raise ValueError(f"{name}: canonical_beams must be a positive int, got {canonical_beams!r}")
        self._canonical_beams = canonical_beams
        self._mount = mount
        self._own = own
        super().__init__(name, topic, **kwargs)

    def _preprocess(self, msg: sensor_msgs.LaserScan) -> LidarRanges:
        mount = self._mount
        if mount is not None and msg.header.frame_id.rsplit("/", 1)[-1] == mount["base"]:
            mount = None
        return canonical_scan(
            msg.ranges,
            float(msg.angle_min),
            float(msg.angle_increment),
            float(msg.range_min),
            float(msg.range_max),
            self._canonical_beams or len(msg.ranges),
            yaw=0.0 if mount is None else float(mount["yaw"]),
            flipped=mount is not None and bool(mount["flipped"]),
            x=0.0 if mount is None else float(mount["x"]),
            y=0.0 if mount is None else float(mount["y"]),
            own=self._own,
        )


class OdometryCollector(Collector[nav_msgs.Odometry, RobotState]):
    period_s = 0.0
    lag_steps = 1

    def _preprocess(self, msg: nav_msgs.Odometry) -> RobotState:
        pose2d = pose3d_to_pose2d(msg.pose.pose)
        return np.array(
            (
                pose2d.x,
                pose2d.y,
                msg.twist.twist.linear.x,
                msg.twist.twist.linear.y,
                pose2d.theta,
                msg.twist.twist.angular.z,
            ),
            dtype=Pose2DType,
        )


class PoseStampedCollector(Collector[geometry_msgs.PoseStamped, Pose2D]):
    def _preprocess(self, msg: geometry_msgs.PoseStamped) -> Pose2D:
        pose2d = pose3d_to_pose2d(msg.pose)
        return np.array((pose2d.x, pose2d.y, pose2d.theta), dtype=Pose2DType)


class PathCollector(Collector[nav_msgs.Path, NavigationPath]):
    """Flattens nav_msgs/Path poses to (N, 3) ndarray: [x, y, yaw]."""

    strict = True

    def _preprocess(self, msg: nav_msgs.Path) -> NavigationPath:
        if not msg.poses:
            return np.empty((0, 3), dtype=Pose2DType)
        out = np.empty((len(msg.poses), 3), dtype=Pose2DType)
        for i, ps in enumerate(msg.poses):
            pose2d = pose3d_to_pose2d(ps.pose)
            out[i] = (pose2d.x, pose2d.y, pose2d.theta)
        return out


class TwistCollector(Collector[geometry_msgs.Twist, RobotVelocity]):
    stamped = False

    def _preprocess(self, msg: geometry_msgs.Twist) -> RobotVelocity:
        return np.array((msg.linear.x, msg.linear.y, msg.angular.z), dtype=np.float32)


class OccupancyGridCollector(Collector[nav_msgs.OccupancyGrid, CostmapGrid]):
    """Costmap for planner-side clearance queries.

    `CostmapGrid` is deliberately not wire-serialisable: the grid is only needed
    by generators running in this process, and the bridge drops it rather than
    paying tens of kilobytes per tick to send it to every planner subprocess.
    """

    strict = True

    def _preprocess(self, msg: nav_msgs.OccupancyGrid) -> CostmapGrid:
        info = msg.info
        if info.width == 0 or info.height == 0:
            return CostmapGrid(np.zeros((0, 0), dtype=np.int8), 0.0, 0.0, 0.0)
        grid = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
        return CostmapGrid(
            grid,
            float(info.resolution),
            float(info.origin.position.x),
            float(info.origin.position.y),
        )


class StaleCrowdError(RuntimeError):
    """The last crowd a planner would see is older than its collector allows."""

    def __init__(self, source: str, message: str) -> None:
        super().__init__(message)
        self.source = source


class ArenaPedestrianCollector(Collector[arena_people_msgs.PedestrianFrame, ArenaPedestrianDetections]):
    """Flattens arena_people_msgs/PedestrianFrame to (N, 5) ndarray: [id, x, y, vx, vy], never over `timeout` old."""

    simulation_scoped = True  # arena_peds is published at the env (simulation) namespace, not the robot's
    timeout = 0.5

    def _preprocess(self, msg: arena_people_msgs.PedestrianFrame) -> ArenaPedestrianDetections:
        n = len(msg.id)
        out = np.empty((n, 5), dtype=np.float32)
        if n:
            out[:, 0] = msg.id
            out[:, 1:3] = np.frombuffer(msg.position, dtype=np.float64).reshape(n, 3)[:, :2]
            out[:, 3:5] = np.frombuffer(msg.linear, dtype=np.float64).reshape(n, 3)[:, :2]
        return out

    def __init__(self, *args: Any, first_within_s: float | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tick_ns: int | None = None
        self._first_within_s = first_within_s
        self._waiting_since_ns: int | None = None

    def select(self, now_ns: int) -> None:
        self._tick_ns = now_ns
        super().select(now_ns)

    def get_observation(self, *args: object, **kwargs: object) -> ArenaPedestrianDetections | None:
        crowd = super().get_observation(*args, **kwargs)
        tick_ns, self._tick_ns = self._tick_ns, None
        if crowd is None and tick_ns is not None and self._first_within_s is not None and self.update_count:
            self._await_first(tick_ns, self._first_within_s)
        if crowd is not None:
            self._waiting_since_ns = None
        if crowd is None or tick_ns is None or self._latest_msg is None:
            return crowd
        stamp = self._latest_msg.header.stamp
        age = (tick_ns - stamp.sec * 10**9 - stamp.nanosec) / 1e9
        if age > self.timeout:
            raise StaleCrowdError(
                self.name,
                f"the crowd on {self.topic} is {age:.2f} sim s old, over its {self.timeout:g} s timeout: "
                "its publisher stopped",
            )
        return crowd

    def _await_first(self, tick_ns: int, within_s: float) -> None:
        """Refuse a tick more than `within_s` sim seconds after the first one since the reset without a crowd."""
        if self._waiting_since_ns is None or tick_ns < self._waiting_since_ns:
            self._waiting_since_ns = tick_ns
        if tick_ns - self._waiting_since_ns > within_s * 1e9:
            raise StaleCrowdError(self.name, f"no crowd on {self.topic} for {within_s:g} sim s after the reset")


class ImageCollector(Collector[sensor_msgs.Image, ImageData]):
    """sensor_msgs/Image -> (H, W) or (H, W, C) ndarray, optionally resized + normalized."""

    def __init__(
        self,
        name: str,
        topic: str,
        encoding: str | None = None,
        output_size: list[int] | tuple[int, int] | None = None,
        normalize: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(name, topic, **kwargs)
        self._expected_encoding = encoding
        self._output_size: tuple[int, int] | None = (
            (output_size[0], output_size[1]) if output_size is not None else None
        )
        self._normalize = normalize

    def _preprocess(self, msg: sensor_msgs.Image) -> ImageData:
        if msg.height == 0 or msg.width == 0 or not msg.data:
            return np.empty((0,), dtype=np.uint8)
        if self._expected_encoding and msg.encoding != self._expected_encoding:
            raise ValueError(
                f"{self.name}: encoding mismatch, expected {self._expected_encoding!r}, got {msg.encoding!r}"
            )
        if msg.encoding not in _ENCODING_TABLE:
            raise ValueError(
                f"{self.name}: unsupported encoding {msg.encoding!r}; supported: {sorted(_ENCODING_TABLE)}"
            )
        dtype, ch = _ENCODING_TABLE[msg.encoding]
        arr = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, msg.width, ch)
        if ch == 1:
            arr = arr.squeeze(-1)
        arr = _apply_resize(arr, self._output_size)
        arr = _apply_normalize(arr, self._normalize)
        return arr


class CompressedImageCollector(Collector[sensor_msgs.CompressedImage, ImageData]):
    """sensor_msgs/CompressedImage -> uint8 BGR ndarray via cv2.imdecode, optionally resized + normalized."""

    def __init__(
        self,
        name: str,
        topic: str,
        output_size: list[int] | tuple[int, int] | None = None,
        normalize: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(name, topic, **kwargs)
        self._output_size: tuple[int, int] | None = (
            (output_size[0], output_size[1]) if output_size is not None else None
        )
        self._normalize = normalize

    def _preprocess(self, msg: sensor_msgs.CompressedImage) -> ImageData:
        if not msg.data:
            return np.empty((0,), dtype=np.uint8)
        import cv2

        buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"{self.name}: cv2.imdecode returned None (corrupt frame on {self.topic}?)")
        arr = _apply_resize(arr, self._output_size)
        arr = _apply_normalize(arr, self._normalize)
        return arr


_OPEN_DOOR_RGB = (0.2, 0.8, 0.3)


def _door_segment(corners: np.ndarray) -> np.ndarray:
    """Long axis of a door quad `(4, 2)`: the segment between the midpoints of its two short edges."""
    a, b, c, d = corners
    if np.linalg.norm(b - a) >= np.linalg.norm(c - b):
        return np.concatenate(((a + d) / 2, (b + c) / 2))
    return np.concatenate(((a + b) / 2, (c + d) / 2))


class WallSegmentsCollector(Collector[visualization_msgs.MarkerArray, WallSegments]):
    """The env's `world_markers` as (N, 4) segments in `map`: every wall, plus each door that is not open."""

    simulation_scoped = True
    stamped = False

    def __init__(self, name: str, topic: str, **kwargs) -> None:
        super().__init__(name, topic, **kwargs)
        self.set_qos_profile(
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        )

    def _preprocess(self, msg: visualization_msgs.MarkerArray) -> WallSegments:
        segments: list[np.ndarray] = []
        for marker in msg.markers:
            points = np.array([(p.x, p.y) for p in marker.points], dtype=np.float32).reshape(-1, 2)
            if marker.ns == "walls" and marker.type == visualization_msgs.Marker.LINE_LIST:
                segments.extend(points[: len(points) // 2 * 2].reshape(-1, 4))
            elif marker.ns == "doors" and marker.type == visualization_msgs.Marker.TRIANGLE_LIST:
                for index in range(len(points) // 6):
                    color = marker.colors[6 * index] if len(marker.colors) > 6 * index else marker.color
                    if np.allclose((color.r, color.g, color.b), _OPEN_DOOR_RGB, atol=0.05):
                        continue
                    quad = points[6 * index : 6 * index + 6]
                    segments.append(_door_segment(quad[[0, 1, 2, 5]]))
        return np.array(segments, dtype=np.float32).reshape(-1, 4)

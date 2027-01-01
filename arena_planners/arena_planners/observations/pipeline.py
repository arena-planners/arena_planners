"""KISS observation pipeline: YAML-declared collectors + (optional) TF generator -> dict.

Each planner ships a YAML naming its sources by ROS message type or by built-in
generator name (currently just RobotPoseTFGenerator). The pipeline subscribes,
preprocesses, and on collect() returns the latest value per source. reset()
marks every collector stale.

Future sensor combination plugs in here as additional Generator subclasses (which
already exist via the Generator base class in data_sources.base).
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from arena_rclpy_mixins import Namespace
from builtin_interfaces.msg import Time as TimeMsg
from rclpy.node import Node
from rclpy.qos import QoSProfile

from .data_sources.base import Collector, DataSource, Generator
from .data_sources.collectors import (
    ArenaPedestrianCollector,
    CompressedImageCollector,
    ImageCollector,
    LaserScanCollector,
    OccupancyGridCollector,
    OdometryCollector,
    PathCollector,
    PoseStampedCollector,
    TwistCollector,
    WallSegmentsCollector,
)
from .data_sources.subgoal import SubgoalGenerator
from .data_sources.tf import RobotPoseTFGenerator

_TYPE_REGISTRY: dict[str, type[DataSource]] = {
    "sensor_msgs/LaserScan": LaserScanCollector,
    "sensor_msgs/Image": ImageCollector,
    "sensor_msgs/CompressedImage": CompressedImageCollector,
    "nav_msgs/Odometry": OdometryCollector,
    "nav_msgs/Path": PathCollector,
    "nav_msgs/OccupancyGrid": OccupancyGridCollector,
    "geometry_msgs/PoseStamped": PoseStampedCollector,
    "geometry_msgs/Twist": TwistCollector,
    "arena_people_msgs/PedestrianFrame": ArenaPedestrianCollector,
    "visualization_msgs/MarkerArray": WallSegmentsCollector,
    "RobotPoseTFGenerator": RobotPoseTFGenerator,
    "SubgoalGenerator": SubgoalGenerator,
}


class Pipeline:
    def __init__(self, node: Node, ns: str | Namespace = "", simulation_ns: str | Namespace = "") -> None:
        self._node = node
        self._ns = Namespace(ns)
        # Env-level topics (arena_peds) resolve at the simulation namespace, which the edge node's
        # own namespace nests too deep to derive by dirname, so the caller passes it explicitly.
        self._sim_ns = Namespace(simulation_ns) if simulation_ns else self._ns.simulation_ns
        self._collectors: dict[str, Collector] = {}
        self._generators: dict[str, Generator] = {}
        self._sub_handles: list = []
        self.generator_seconds: dict[str, float] = {}

    def add(self, name: str, source: DataSource, qos: QoSProfile | int | None = None) -> None:
        if isinstance(source, Collector):
            self._collectors[name] = source
            base_ns = self._sim_ns if source.simulation_scoped else self._ns
            topic = source.topic if source.topic.startswith("/") or not self._ns else str(base_ns(source.topic))
            qos_value = qos if qos is not None else source.qos_profile or 10
            self._sub_handles.append(
                self._node.create_subscription(source.message_type, topic, source.update, qos_value)
            )
            if source.refusals:
                refusals = str(base_ns(source.refusals)) if self._ns else source.refusals
                self._sub_handles.append(self._node.create_subscription(TimeMsg, refusals, source.refused, 10))
        elif isinstance(source, Generator):
            self._generators[name] = source
        else:
            raise TypeError(f"unsupported data source type {type(source).__name__}")

    def alias(self, alias: str, target: str) -> None:
        if target in self._collectors:
            self._collectors[alias] = self._collectors[target]
        elif target in self._generators:
            self._generators[alias] = self._generators[target]
        else:
            raise KeyError(f"alias {alias!r} -> unknown target {target!r}")

    def follow_steps(self, step_s: float) -> None:
        """Expect samples in step with a sim of `step_s` steps, so `owed` can name the ones a tick still lacks."""
        for source in self._sources():
            if isinstance(source, (Collector, RobotPoseTFGenerator)):
                source.follow_steps(step_s)

    def _sources(self) -> list[DataSource]:
        return list({id(s): s for s in (*self._collectors.values(), *self._generators.values())}.values())

    def owed(self, now_ns: int) -> dict[str, bool]:
        """The sources whose sample for `now_ns` is under way, False where that is not certain."""
        owed: dict[str, bool] = {}
        for source in self._sources():
            if isinstance(source, (Collector, RobotPoseTFGenerator)) and (state := source.owed(now_ns)) is not False:
                owed[source.name] = state is True
        return owed

    def unborn(self, now_ns: int) -> list[str]:
        """The sources without a sample since the last reset whose next is not due by a tick at `now_ns`."""
        return [source.name for source in self._sources() if isinstance(source, Collector) and source.unborn(now_ns)]

    def beat_ns(self, now_ns: int, within_s: float) -> int | None:
        """The oldest sample stamp a tick at `now_ns` takes from sources of a beat up to `within_s`, if any."""
        stamps = (s.beat_ns(now_ns, within_s) for s in self._sources() if isinstance(s, Collector))
        return min((s for s in stamps if s is not None), default=None)

    def beat(self, now_ns: int, within_s: float) -> tuple[int | None, bool | None] | None:
        """`Collector.beat` of the first source with a beat of up to `within_s`, None without one."""
        return next(
            (b for s in self._sources() if isinstance(s, Collector) and (b := s.beat(now_ns, within_s)) is not None),
            None,
        )

    def given_up(self) -> frozenset[str]:
        """The sources no longer waited for until their next sample."""
        return frozenset(s.name for s in self._sources() if isinstance(s, Collector) and s.given_up)

    def miss(self, names: Iterable[str], now_ns: int) -> list[str]:
        """Note that the samples of `names` for `now_ns` never came, the sources no longer waited for."""
        return [
            source.name
            for source in self._sources()
            if source.name in names and isinstance(source, Collector) and source.miss(now_ns)
        ]

    def collect(self, now_ns: int | None = None) -> dict[str, Any]:
        """The value of every source, as of the sim time `now_ns` when given."""
        if now_ns is not None:
            for collector in {id(c): c for c in self._collectors.values()}.values():
                collector.select(now_ns)
        out: dict[str, Any] = {name: c.get_observation() for name, c in self._collectors.items()}
        computed: dict[int, Any] = {}
        for name, gen in self._generators.items():
            if id(gen) not in computed:
                start = time.perf_counter()
                computed[id(gen)] = gen.get_observation(out)
                self.generator_seconds[name] = self.generator_seconds.get(name, 0.0) + time.perf_counter() - start
            out[name] = computed[id(gen)]
        return out

    def reset(self) -> None:
        for collector in {id(c): c for c in self._collectors.values()}.values():
            collector.stale = True
        for generator in {id(g): g for g in self._generators.values()}.values():
            generator.reset()

    def shutdown(self) -> None:
        for sub in self._sub_handles:
            self._node.destroy_subscription(sub)
        self._sub_handles.clear()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        node: Node,
        ns: str | Namespace = "",
        source_frame: str = "",
        target_frame: str = "map",
        simulation_ns: str | Namespace = "",
    ) -> Pipeline:
        """Build a pipeline from a YAML-shaped dict.

        Shape:
            aliases: {alias_name: source_name, ...}
            datasources:
              <name>:
                type: <ros_msg_type_string or generator_class_name>
                params:
                  topic: <topic_name>       # for collectors
                  sensor: <SensorType>      # instead of topic; the robot adapter binds it
                  ...                       # generator-specific kwargs
        """
        p = cls(node, ns=ns, simulation_ns=simulation_ns)
        aliases = config.get("aliases", {}) or {}

        for name, ds_config in (config.get("datasources") or {}).items():
            type_str = ds_config["type"]
            params = dict(ds_config.get("params") or {})
            cls_ = _TYPE_REGISTRY.get(type_str)
            if cls_ is None:
                raise KeyError(f"unknown observation type {type_str!r}; registered: {sorted(_TYPE_REGISTRY)}")

            if issubclass(cls_, Collector):
                if "sensor" in params:
                    raise KeyError(
                        f"datasource {name!r} declares sensor {params['sensor']!r}; "
                        "only the robot adapter can bind that to a topic"
                    )
                topic = params.pop("topic", name)
                source = cls_(name, topic=topic, node=node, **params)
            else:
                source = cls_(name, node=node, source_frame=source_frame, target_frame=target_frame, **params)
            p.add(name, source)

        for alias, target in aliases.items():
            p.alias(alias, target)

        return p

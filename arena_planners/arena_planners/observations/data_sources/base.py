"""Base classes for observation data sources.

DataSource → Collector (topic-driven) | Generator (derived from other sources).

These are intentionally small. Heavyweight orchestration (dependency resolution,
schema validation, error aggregation, sync/wait_for_obs) lives in rosnav_rl.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Generic, TypeVar, cast

from builtin_interfaces.msg import Time as TimeMsg
from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile
from rclpy.time import Time

from ..sampling import SampleChain, SampleGrid

RosMessageType = TypeVar("RosMessageType")
ProcessedDataType = TypeVar("ProcessedDataType")


_HISTORY = 64
_MISSES = 5


class DataSource(ABC):
    def __init__(self, name: str, **_: Any):
        self.name = name

    @abstractmethod
    def get_observation(self, obs_dict: dict[str, Any], **kwargs: Any) -> Any: ...

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class Collector(Generic[RosMessageType, ProcessedDataType], DataSource):  # noqa: UP046
    """Topic-subscribing data source. Subclasses provide `_preprocess`."""

    message_type: type[RosMessageType]
    data_class: type[ProcessedDataType]

    timeout: float = 0.1
    fallback_value: ProcessedDataType | None = None
    up_to_date_required: bool = False
    simulation_scoped: bool = False  # resolve topic at the simulation namespace, not the robot one
    stamped: bool = True  # header.stamp is the sim time of the sample
    strict: bool = False  # a tick takes only samples older than itself
    period_s: float | None = None  # sim seconds between samples, 0 = every sim step, None = unknown
    lag_steps: int = 0  # sim steps a sample is stamped behind the clock it comes with

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in getattr(cls, "__orig_bases__", ()):
            origin = getattr(base, "__origin__", None)
            args = getattr(base, "__args__", ())
            if origin is Collector and len(args) == 2:
                cls.message_type = args[0]
                cls.data_class = args[1]
                break

    def __init__(
        self,
        name: str,
        topic: str,
        node: Any = None,
        up_to_date_required: bool = False,
        period_s: float | None = None,
        lag_s: float = 0.0,
        refusals: str = "",
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self.topic = topic
        self.refusals = refusals
        self._period_s = period_s if period_s is not None else self.period_s
        self._missed = 0
        self._absent = False
        self._given_up = False
        self._refused = False
        self._lag_ns = round(lag_s * 1e9)
        self._grid: SampleGrid | SampleChain | None = None
        self._last_ns: int | None = None
        self._node = node
        self.up_to_date_required = up_to_date_required

        self._clock = Clock(clock_type=ClockType.ROS_TIME) if node else None
        self._value: ProcessedDataType | None = self._preprocess(self.message_type())
        self._stale: bool = True
        self._timestamp: Time | None = None
        self._qos_profile: QoSProfile | None = None
        self._latest_msg: RosMessageType | None = self.message_type()

        self._history: deque[tuple[int, ProcessedDataType]] = deque(maxlen=_HISTORY)
        self._lock = threading.Lock()

        self.update_count: int = 0
        self.error_count: int = 0

    @abstractmethod
    def _preprocess(self, msg: RosMessageType) -> ProcessedDataType: ...

    def update(self, msg: RosMessageType) -> None:
        value = self._preprocess(msg)
        with self._lock:
            self._latest_msg = msg
            self._value = value
            if self.stamped:
                stamp = cast("Any", msg).header.stamp
                stamp_ns = stamp.sec * 10**9 + stamp.nanosec
                self._history.append((stamp_ns, self._value))
                self._last_ns = stamp_ns
                if self._grid is not None:
                    self._grid.observe(stamp_ns)
            self._stale = False
            self._missed = 0
            self._absent = False
            self._given_up = False
            self._timestamp = self._clock.now() if self._clock else None
            self.update_count += 1

    def refused(self, stamp: TimeMsg) -> None:
        """Take word that the sample due at `stamp` has no content, the last one stays in force."""
        with self._lock:
            if self._grid is not None:
                self._grid.observe(stamp.sec * 10**9 + stamp.nanosec)
            self._refused = True
            self._missed = 0
            self._given_up = False

    @property
    def stale(self) -> bool:
        return self._stale

    @stale.setter
    def stale(self, value: bool) -> None:
        with self._lock:
            self._stale = bool(value)
            self._refused = False
            self._missed = 0
            self._given_up = False
            if self._stale:
                self._history.clear()

    def follow_steps(self, step_s: float) -> None:
        """Expect a sample every `period_s`, on a sim of `step_s` steps."""
        if self._period_s is None:
            return
        step_ns = round(step_s * 1e9)
        self._lag_ns += self.lag_steps * step_ns
        grid = SampleChain if self.strict else SampleGrid
        self._grid = grid(round(self._period_s * 1e9), step_ns)

    def owed(self, now_ns: int) -> bool | None:
        """Whether the sample a tick at `now_ns` takes is still under way, None when unknown."""
        with self._lock:
            if self._given_up:
                return False
            if self._stale and not self._refused:
                if self._unborn(now_ns):
                    return False
                return (self._grid is not None or self.strict) and not self._absent
            return False if self._grid is None else self._grid.owed(self._limit(now_ns))

    def _limit(self, now_ns: int) -> int:
        return now_ns - self._lag_ns - (1_000_000 if self.strict else 0)

    def unborn(self, now_ns: int) -> bool:
        """Whether no sample came since the last reset and the next is not due by a tick at `now_ns`."""
        with self._lock:
            return self._stale and not self._refused and self._unborn(now_ns)

    def _unborn(self, now_ns: int) -> bool:
        grid = self._grid
        return isinstance(grid, SampleGrid) and not self._absent and grid.owed(now_ns - self._lag_ns) is False

    def beat_ns(self, now_ns: int, within_s: float) -> int | None:
        """The stamp of the sample a tick at `now_ns` takes, None for a source without a beat of up to `within_s`."""
        if (
            self.strict
            or self._grid is None
            or not self._period_s
            or self._period_s > within_s
            or self._stale
            or self._given_up
        ):
            return None
        with self._lock:
            return max((s[0] for s in self._history if s[0] <= now_ns - self._lag_ns), default=None)

    def beat(self, now_ns: int, within_s: float) -> tuple[int | None, bool | None] | None:
        """Newest sample stamp across resets and whether the next is due by `now_ns`, None past a `within_s` beat."""
        if self.strict or self._grid is None or not self._period_s or self._period_s > within_s or self._given_up:
            return None
        with self._lock:
            return None if self._last_ns is None else self._last_ns + self._lag_ns, self._grid.owed(
                now_ns - self._lag_ns
            )

    @property
    def given_up(self) -> bool:
        """Whether the source missed `_MISSES` samples in a row and none came since."""
        return self._given_up

    def miss(self, now_ns: int) -> bool:
        """Count the sample a tick at `now_ns` went without, True once the source is no longer waited for."""
        with self._lock:
            self._absent = self._stale
            self._missed += 1
            if self._grid is not None:
                self._grid.skip(self._limit(now_ns))
            self._given_up = self._missed >= _MISSES
            return self._given_up

    def select(self, now_ns: int) -> None:
        """Take the newest sample stamped up to `now_ns` less the lag, the latest one when none is."""
        limit = now_ns - self._lag_ns - (1 if self.strict else 0)
        with self._lock:
            if self._stale or not self._history:
                return
            past = (s for s in self._history if s[0] <= limit)
            self._value = max(past, key=lambda s: s[0], default=self._history[-1])[1]

    @property
    def age(self) -> float:
        if not self._timestamp or not self._clock:
            return float("inf")
        return (self._clock.now() - self._timestamp).nanoseconds / 1e9

    @property
    def timestamp(self) -> Time | None:
        return self._timestamp

    def set_qos_profile(self, profile: QoSProfile) -> None:
        self._qos_profile = profile

    @property
    def qos_profile(self) -> QoSProfile | None:
        return self._qos_profile

    def get_observation(self, *_: Any, **__: Any) -> ProcessedDataType | None:
        if self._stale:
            return self.fallback_value
        return self._value


class Generator(Generic[ProcessedDataType], DataSource):  # noqa: UP046
    """Derived data source. Declares deps in `requires`; computes via `_generate`."""

    requires: dict[str, Any] = {}
    data_class: type[ProcessedDataType]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in getattr(cls, "__orig_bases__", ()):
            origin = getattr(base, "__origin__", None)
            args = getattr(base, "__args__", ())
            if origin is Generator and len(args) == 1:
                cls.data_class = args[0]
                break

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self.required_keys = list(self.requires.keys())

    @abstractmethod
    def _generate(self, **kwargs: Any) -> ProcessedDataType | None: ...

    def reset(self) -> None:
        return None

    def get_observation(self, obs_dict: dict[str, Any], **kwargs: Any) -> ProcessedDataType | None:
        deps = {k: obs_dict[k] for k in self.required_keys if k in obs_dict}
        missing = [k for k in self.required_keys if k not in obs_dict]
        if missing:
            raise KeyError(f"Generator {self.name!r}: missing deps {missing}; have {sorted(obs_dict)}")
        return self._generate(**deps, **kwargs)

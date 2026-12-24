"""A crowd whose publisher stopped is refused, not fed to the planner as current."""

from __future__ import annotations

import pytest

rclpy = pytest.importorskip("rclpy")
arena_people_msgs = pytest.importorskip("arena_people_msgs.msg")

from builtin_interfaces.msg import Time  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402

from arena_planners.observations.data_sources.collectors import StaleCrowdError  # noqa: E402
from arena_planners.observations.pipeline import Pipeline  # noqa: E402

CONFIG = {"datasources": {"peds": {"type": "arena_people_msgs/PedestrianFrame", "params": {"topic": "arena_peds"}}}}


class Env:
    """An arena_peds publisher beside a planner pipeline whose ticks carry the sim time."""

    def __init__(self, **params: object) -> None:
        config = {
            "datasources": {"peds": {**CONFIG["datasources"]["peds"], "params": {"topic": "arena_peds", **params}}}
        }
        self.planner = Node("crowd_planner", namespace="/env_7")
        self.sim = Node("crowd_sim", namespace="/env_7")
        self.peds = self.sim.create_publisher(arena_people_msgs.PedestrianFrame, "arena_peds", 10)
        self.pipeline = Pipeline.from_config(config, self.planner, ns="/env_7", simulation_ns="/env_7")
        self.executor = SingleThreadedExecutor()
        for node in (self.planner, self.sim):
            self.executor.add_node(node)
        self.now = 0.0

    def step(self, seconds: float, *, publish: bool) -> None:
        """Advance sim time in 0.05 s steps, with `publish` a one-person crowd stamped 0.1 s behind it."""
        for _ in range(round(seconds / 0.05)):
            self.now += 0.05
            if publish:
                frame = arena_people_msgs.PedestrianFrame(id=[3], position=[1.0, 2.0, 0.0], linear=[0.5, 0.0, 0.0])
                frame.header.stamp = _stamp(self.now - 0.1)
                self.peds.publish(frame)
            self.spin()

    def spin(self) -> None:
        for _ in range(5):
            self.executor.spin_once(timeout_sec=0.01)

    def collect(self) -> dict:
        """A planner tick at the sim time now, the planner's own clock left on wall time as in the edge node."""
        return self.pipeline.collect(round(self.now * 1e9))

    def close(self) -> None:
        self.pipeline.shutdown()
        self.executor.shutdown()
        self.planner.destroy_node()
        self.sim.destroy_node()


def _stamp(seconds: float) -> Time:
    return Time(sec=int(seconds), nanosec=round((seconds % 1.0) * 1e9))


@pytest.fixture
def env():
    env = Env()
    yield env
    env.close()


def test_a_live_crowd_reaches_the_planner(env: Env) -> None:
    env.step(1.0, publish=True)
    assert env.collect()["peds"].tolist() == [[3.0, 1.0, 2.0, 0.5, 0.0]]


def test_a_crowd_whose_publisher_stopped_fails_loudly(env: Env) -> None:
    env.step(1.0, publish=True)
    env.step(0.3, publish=False)
    env.collect()
    env.step(0.2, publish=False)
    with pytest.raises(StaleCrowdError, match="0.6. sim s old") as stale:
        env.collect()
    assert stale.value.source == "peds"


def test_a_reset_crowd_is_absent_until_the_next_frame(env: Env) -> None:
    env.step(1.0, publish=True)
    env.pipeline.reset()
    env.step(1.0, publish=False)
    assert env.collect()["peds"] is None
    env.step(0.05, publish=True)
    assert len(env.collect()["peds"]) == 1


def test_a_perceived_crowd_that_never_comes_after_a_reset_fails_loudly() -> None:
    env = Env(first_within_s=1.0)
    try:
        for _ in range(3):
            env.step(1.0, publish=False)
            assert env.collect()["peds"] is None
        env.step(1.0, publish=True)
        env.collect()
        env.pipeline.reset()
        env.step(0.1, publish=False)
        assert env.collect()["peds"] is None
        env.step(1.1, publish=False)
        with pytest.raises(StaleCrowdError, match="no crowd"):
            env.collect()
    finally:
        env.close()

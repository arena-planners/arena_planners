"""Collectors pick the sample of a tick by its stamp and know when one is still under way."""

from __future__ import annotations

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("nav_msgs")

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan

from arena_planners.observations.data_sources.collectors import LaserScanCollector, OdometryCollector, PathCollector

STEP_S = 0.0333
STEP = round(STEP_S * 1e9)


def _time(ns: int) -> Time:
    return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def _odometry(steps: int) -> Odometry:
    msg = Odometry()
    msg.header.stamp = _time(steps * STEP)
    msg.pose.pose.position.x = float(steps)
    msg.pose.pose.orientation.w = 1.0
    return msg


def _path(stamp_ns: int, x: float) -> Path:
    msg = Path()
    msg.header.stamp = _time(stamp_ns)
    pose = PoseStamped()
    pose.pose.position.x = x
    pose.pose.orientation.w = 1.0
    msg.poses = [pose]
    return msg


def test_a_tick_takes_the_odometry_of_the_step_before_whatever_arrived_since() -> None:
    odometry = OdometryCollector("robot_state", "odom")
    odometry.follow_steps(STEP_S)
    for steps in (5, 6, 8, 7):
        odometry.update(_odometry(steps))
    odometry.select(7 * STEP)
    assert odometry.get_observation()[0] == 6.0


def test_odometry_is_owed_until_the_step_before_the_tick_arrives() -> None:
    odometry = OdometryCollector("robot_state", "odom")
    odometry.follow_steps(STEP_S)
    odometry.update(_odometry(5))
    assert odometry.owed(6 * STEP) is False
    assert odometry.owed(7 * STEP) is True
    odometry.update(_odometry(6))
    assert odometry.owed(7 * STEP) is False


def test_a_plan_counts_only_for_ticks_after_its_stamp() -> None:
    plan = PathCollector("global_plan", "plan", period_s=1.0)
    plan.follow_steps(STEP_S)
    plan.update(_path(0, 1.0))
    plan.update(_path(10**9, 2.0))
    plan.select(10**9)
    assert plan.get_observation()[0][0] == 1.0
    plan.select(10**9 + STEP)
    assert plan.get_observation()[0][0] == 2.0


def test_a_source_that_never_comes_after_a_reset_is_given_up_until_it_returns() -> None:
    odometry = OdometryCollector("robot_state", "odom")
    odometry.follow_steps(STEP_S)
    odometry.update(_odometry(5))
    odometry.stale = True
    assert odometry.owed(9 * STEP) is True
    odometry.miss()
    assert odometry.owed(9 * STEP) is False
    odometry.update(_odometry(9))
    assert odometry.owed(12 * STEP) is True


def _scan(steps: int) -> LaserScan:
    msg = LaserScan()
    msg.header.stamp = _time(steps * STEP)
    msg.angle_min, msg.angle_max, msg.angle_increment = -1.0, 1.0, 1.0
    msg.ranges = [1.0, 1.0, 1.0]
    return msg


def test_the_scan_beat_survives_a_reset_and_names_the_next_scan_due() -> None:
    scan = LaserScanCollector("laser_scan", "scan", period_s=6 * STEP_S)
    scan.follow_steps(STEP_S)
    assert scan.beat(0, 0.5) == (None, None)
    for steps in (6, 12):
        scan.update(_scan(steps))
    scan.stale = True
    assert scan.beat(15 * STEP, 0.5) == (12 * STEP, False)
    assert scan.beat(18 * STEP, 0.5) == (12 * STEP, True)
    assert scan.beat(18 * STEP, 0.1) is None


def test_after_a_reset_a_scan_not_yet_due_is_unborn_until_it_is_due_and_owed_until_it_comes() -> None:
    scan = LaserScanCollector("laser_scan", "scan", period_s=6 * STEP_S)
    scan.follow_steps(STEP_S)
    assert (scan.unborn(0), scan.owed(0)) == (False, True)
    for steps in (6, 12):
        scan.update(_scan(steps))
    scan.stale = True
    assert (scan.unborn(15 * STEP), scan.owed(15 * STEP)) == (True, False)
    assert (scan.unborn(18 * STEP), scan.owed(18 * STEP)) == (False, True)
    scan.update(_scan(18))
    assert (scan.unborn(19 * STEP), scan.owed(19 * STEP)) == (False, False)


def test_a_plan_after_a_reset_is_never_unborn_and_is_waited_for() -> None:
    plan = PathCollector("global_plan", "plan", period_s=1.0)
    plan.follow_steps(STEP_S)
    plan.update(_path(0, 1.0))
    plan.stale = True
    assert (plan.unborn(STEP), plan.owed(STEP)) == (False, True)


def test_a_refused_plan_leaves_the_last_one_in_force_until_the_next_is_due() -> None:
    plan = PathCollector("global_plan", "plan", period_s=1.0, refusals="plan_refused")
    plan.follow_steps(STEP_S)
    plan.update(_path(10**9, 1.0))
    assert plan.owed(2 * 10**9 + STEP) is True
    plan.refused(_time(2 * 10**9))
    assert plan.owed(2 * 10**9 + STEP) is False
    plan.select(2 * 10**9 + STEP)
    assert plan.get_observation()[0][0] == 1.0
    assert plan.owed(3 * 10**9 + STEP) is True


def test_a_plan_refused_at_the_start_of_an_episode_ends_the_wait_for_it() -> None:
    plan = PathCollector("global_plan", "plan", period_s=1.0, refusals="plan_refused")
    plan.follow_steps(STEP_S)
    plan.update(_path(10**9, 1.0))
    plan.stale = True
    assert plan.owed(5 * 10**9) is True
    plan.refused(_time(5 * 10**9))
    assert plan.owed(5 * 10**9 + STEP) is False
    assert plan.get_observation() is None
    assert plan.owed(6 * 10**9 + STEP) is True


def test_a_source_silent_after_a_refusal_is_given_up() -> None:
    plan = PathCollector("global_plan", "plan", period_s=1.0, refusals="plan_refused")
    plan.follow_steps(STEP_S)
    plan.update(_path(10**9, 1.0))
    assert [plan.miss() for _ in range(4)] == [False] * 4
    plan.refused(_time(2 * 10**9))
    assert [plan.miss() for _ in range(5)] == [False] * 4 + [True]

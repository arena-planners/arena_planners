"""The sim step the bridge snaps its tick to, from the physics and ROS periods of each simulator."""

from __future__ import annotations

import pytest

pytest.importorskip("rclpy")

from arena_planners.bridge.edge_node import _sim_step


@pytest.mark.parametrize(
    ("physics", "ros", "step"),
    [
        pytest.param(0.002, 0.02, 0.02, id="mujoco"),
        pytest.param(0.004, 0.02, 0.02, id="isaac"),
        pytest.param(0.0333, 0.0333, 0.0333, id="gazebo"),
        pytest.param(0.0333, 0.05, 0.0333, id="ros-off-the-physics-grid"),
    ],
)
def test_sim_step(physics: float, ros: float, step: float) -> None:
    assert _sim_step(physics, ros) == pytest.approx(step)

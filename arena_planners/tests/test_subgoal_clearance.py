from __future__ import annotations

import numpy as np

from arena_planners.observations.data_sources.subgoal import SubgoalGenerator
from arena_planners.observations.utils.costmap import CostmapGrid

_RES = 0.05


def _grid(lethal_cells: list[tuple[int, int]], shape: tuple[int, int] = (80, 240)) -> CostmapGrid:
    data = np.zeros(shape, dtype=np.int8)
    for row, col in lethal_cells:
        data[row, col] = 100
    return CostmapGrid(data, _RES, -1.0, -2.0)


def _wall_along_x(y: float, x0: float, x1: float) -> CostmapGrid:
    row = int((y + 2.0) / _RES)
    return _grid([(row, col) for col in range(int((x0 + 1.0) / _RES), int((x1 + 1.0) / _RES))])


def _center(row: int, col: int) -> tuple[float, float]:
    return -1.0 + (col + 0.5) * _RES, -2.0 + (row + 0.5) * _RES


def test_clearance_is_the_euclidean_distance_between_cell_centers():
    grid = _grid([(40, 100)])
    clear = grid.keeps_clearance(*_center(10, 10), 0.24)
    assert clear(*_center(44, 103))
    assert not clear(*_center(43, 103))


def test_clearance_requires_the_radius_when_the_robot_has_it():
    grid = _wall_along_x(0.5, -1.0, 10.0)
    clear = grid.keeps_clearance(0.0, -0.5, 0.334)
    assert clear(2.0, 0.1)
    assert not clear(2.0, 0.25)


def test_clearance_near_a_wall_requires_only_what_the_robot_has():
    grid = _wall_along_x(0.5, -1.0, 10.0)
    clear = grid.keeps_clearance(0.0, 0.3, 0.334)
    assert clear(2.0, 0.3)
    assert not clear(2.0, 0.4)


def test_clearance_outside_the_grid_is_clear():
    clear = _wall_along_x(0.5, -1.0, 10.0).keeps_clearance(0.0, 0.0, 0.334)
    assert clear(50.0, 50.0)


def _carrot(costmap: CostmapGrid, robot_radius: float) -> np.ndarray:
    gen = SubgoalGenerator("subgoal_from_plan", lookahead=5.0, robot_radius=robot_radius)
    plan = np.array([(x, 0.0, 0.0) for x in np.arange(0.0, 10.01, 0.05)], dtype=np.float32)
    obs = {"global_plan": plan, "robot_pose_from_tf": np.zeros(3, np.float32), "goal_pose": None, "costmap": costmap}
    return gen.get_observation(obs)


def test_subgoal_with_the_robot_radius_stops_before_a_chord_grazes_a_wall():
    carrot = _carrot(_wall_along_x(0.3, 3.0, 10.0), 0.334)
    assert 2.0 <= carrot[0] < 2.86


def test_subgoal_without_the_robot_radius_checks_only_the_inscribed_region():
    carrot = _carrot(_wall_along_x(0.3, 3.0, 10.0), 0.0)
    assert carrot[0] > 4.5

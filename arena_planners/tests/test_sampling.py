"""SampleGrid against sensors that sample on a fixed grid and stamp on the sim step."""

from __future__ import annotations

import math

import pytest

from arena_planners.observations.sampling import SampleGrid

STEP = 33_300_000


def _stamps(period: int, phase: int, steps: int) -> list[int]:
    count = (steps * STEP - phase) // period
    return sorted({math.ceil((phase + k * period) / STEP) * STEP for k in range(count + 1)})


@pytest.mark.parametrize("period", [STEP, 50_000_000, 100_000_000, 200_000_000])
@pytest.mark.parametrize("phase", [0, 7_000_000, 33_299_999, 91_000_000])
def test_owed_never_contradicts_the_sensor(period: int, phase: int) -> None:
    grid = SampleGrid(period, STEP)
    stamps = _stamps(period, phase, 3000)
    checks = open_cases = 0
    for last, following in zip(stamps, stamps[1:], strict=False):
        grid.observe(last)
        for now in range(last, following + STEP, STEP):
            owed = grid.owed(now)
            checks += 1
            open_cases += owed is None
            assert owed is None or owed == (following <= now)
    assert open_cases < 0.15 * checks


def test_a_sample_off_the_grid_starts_over() -> None:
    grid = SampleGrid(100_000_000, STEP)
    for stamp in (0, 4 * STEP, 7 * STEP):
        grid.observe(stamp)
    grid.observe(8 * STEP)
    assert grid.owed(9 * STEP) is False
    assert grid.owed(12 * STEP) is True


def test_nothing_is_known_without_a_sample() -> None:
    assert SampleGrid(STEP, STEP).owed(0) is None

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


def test_an_odd_first_sample_one_step_before_the_grid_is_forgotten() -> None:
    step, period = 20_000_000, 100_000_000
    grid = SampleGrid(period, step)
    grid.observe(8_679_840_000)
    for stamp in range(8_700_000_000, 12_000_000_000, period):
        grid.observe(stamp)
        assert grid.owed(stamp + period - step) is False
        assert grid.owed(stamp + period) is True


def test_a_stamp_between_sim_steps_counts_as_the_step_after_it() -> None:
    step = 20_000_000
    grid = SampleGrid(step, step)
    grid.observe(1_750_000_000)
    for stamp in range(1_760_000_000, 8_180_000_000, step):
        grid.observe(stamp)
        assert grid.owed(stamp) is False
        assert grid.owed(stamp + step) is True


def test_samples_stamped_a_lag_off_the_steps_behind_the_clock_are_never_owed_once_in() -> None:
    lag = 100_000_000
    grid = SampleGrid(STEP, STEP)
    for clock in range(10 * STEP, 400 * STEP, STEP):
        grid.observe(clock - lag)
        assert grid.owed(clock - lag) is False


def test_nothing_is_known_without_a_sample() -> None:
    assert SampleGrid(STEP, STEP).owed(0) is None

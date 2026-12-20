"""canonical_scan yields one layout from every simulator's LaserScan convention."""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np

_SCAN_PY = pathlib.Path(__file__).parents[1] / "arena_planners" / "observations" / "utils" / "scan.py"
_spec = importlib.util.spec_from_file_location("scan", _SCAN_PY)
assert _spec is not None and _spec.loader is not None
_scan_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scan_mod)
canonical_scan = _scan_mod.canonical_scan

RANGE_MIN, RANGE_MAX, BEAMS = 0.2, 12.0, 720


def _room(bearing: np.ndarray) -> np.ndarray:
    """Square room, 4 m half-width, robot at center: range along each bearing."""
    return 4.0 / np.maximum(np.abs(np.cos(bearing)), np.abs(np.sin(bearing)))


def _scan(n: int, angle_min: float, increment: float, miss: float, miss_from: float = 5.0) -> np.ndarray:
    bearing = angle_min + increment * np.arange(n)
    r = _room(bearing)
    r[r > miss_from] = miss
    return r.astype(np.float32)


def _canon(n: int, angle_min: float, increment: float, miss: float) -> np.ndarray:
    return canonical_scan(_scan(n, angle_min, increment, miss), angle_min, increment, RANGE_MIN, RANGE_MAX, BEAMS)


def _away_from_edges(*scans: np.ndarray) -> np.ndarray:
    """Mask out rays within two beams of a hit/miss discontinuity, where interpolation is placement-dependent."""
    keep = np.ones(BEAMS, dtype=bool)
    for a in scans:
        edge = np.abs(np.diff(a, append=a[0])) > 1.0
        for k in range(-2, 3):
            keep &= ~np.roll(edge, k)
    return keep


def test_gz_and_isaac_conventions_agree():
    gz = _canon(640, -np.pi, 2 * np.pi / 639, np.inf)
    isaac = _canon(900, 0.0, 2 * np.pi / 900, -1.0)
    clockwise = _canon(720, np.pi, -2 * np.pi / 720, np.nan)
    assert gz.shape == isaac.shape == clockwise.shape == (BEAMS,)
    keep = _away_from_edges(gz, isaac, clockwise)
    assert keep.sum() > BEAMS * 0.9
    np.testing.assert_allclose(gz[keep], isaac[keep], atol=0.05)
    np.testing.assert_allclose(gz[keep], clockwise[keep], atol=0.05)


def test_layout_is_heading_first_ccw():
    out = _canon(640, -np.pi, 2 * np.pi / 639, np.inf)
    phi = 2 * np.pi * np.arange(BEAMS) / BEAMS
    expected = np.minimum(_room(phi), RANGE_MAX)
    expected[expected > 5.0] = RANGE_MAX
    keep = _away_from_edges(out, expected)
    np.testing.assert_allclose(out[keep], expected[keep], atol=0.05)


def test_misses_and_floor():
    out = _canon(900, 0.0, 2 * np.pi / 900, -1.0)
    assert np.all(out >= RANGE_MIN)
    assert np.all(np.isfinite(out))
    assert np.any(out == RANGE_MAX)


def test_sector_pads_uncovered_bearings():
    n, inc = 180, np.pi / 179
    front = canonical_scan(_scan(n, -np.pi / 2, inc, np.inf), -np.pi / 2, inc, RANGE_MIN, RANGE_MAX, BEAMS)
    rear = canonical_scan(_scan(n, np.pi / 2, inc, np.inf), np.pi / 2, inc, RANGE_MIN, RANGE_MAX, BEAMS)
    q, m = BEAMS // 4, 4
    assert np.all(front[q + m : 3 * q - m] == RANGE_MAX)
    assert np.any(front[:q] < RANGE_MAX)
    assert np.all(rear[m : q - m] == RANGE_MAX) and np.all(rear[3 * q + m : -m] == RANGE_MAX)
    assert np.any(rear[q + m : 3 * q - m] < RANGE_MAX)


def _corridor(bearing: np.ndarray) -> np.ndarray:
    """Range along each bearing to a wall 1 m left of the robot and one 3 m right of it."""
    s = np.sin(bearing)
    side = np.where(s >= 0.0, 1.0, 3.0) / np.maximum(np.abs(s), 1e-9)
    return np.minimum(side, RANGE_MAX)


def _mounted(yaw: float, flipped: bool, angle_min: float = -np.pi, n: int = 1440) -> np.ndarray:
    """The canonical scan of a scanner mounted at `yaw`, upside down when `flipped`, in the corridor."""
    inc = -2.0 * angle_min / (n - 1)
    angle = angle_min + inc * np.arange(n)
    ranges = _corridor(yaw - angle if flipped else yaw + angle).astype(np.float32)
    return canonical_scan(ranges, angle_min, inc, RANGE_MIN, RANGE_MAX, BEAMS, yaw=yaw, flipped=flipped)


def test_the_mount_of_the_scanner_does_not_change_the_scan():
    left, right = BEAMS // 4, 3 * BEAMS // 4
    for yaw, flipped in ((0.0, False), (np.pi / 2, False), (np.pi / 4, False), (-np.pi / 4, True), (np.pi / 4, True)):
        out = _mounted(yaw, flipped)
        np.testing.assert_allclose((out[left], out[right]), (1.0, 3.0), atol=0.01, err_msg=f"{yaw} {flipped}")
        np.testing.assert_allclose(out, _corridor(2 * np.pi * np.arange(BEAMS) / BEAMS), rtol=0.05)


def test_a_flipped_sector_covers_the_side_it_looks_at():
    out = _mounted(-np.pi / 4, True, angle_min=-0.75 * np.pi, n=541)
    left, right = BEAMS // 4, 3 * BEAMS // 4
    assert out[right] < 3.1
    assert out[left + 4] == RANGE_MAX


def test_a_scanner_off_the_center_is_measured_from_the_center():
    x, y, n = 0.4, 0.3, 1440
    inc = 2 * np.pi / (n - 1)
    angle = -np.pi + inc * np.arange(n)
    s = np.sin(np.pi / 4 + angle)
    ranges = (np.where(s >= 0.0, 1.0 - y, 3.0 + y) / np.maximum(np.abs(s), 1e-9)).astype(np.float32)
    out = canonical_scan(
        np.minimum(ranges, RANGE_MAX), -np.pi, inc, RANGE_MIN, RANGE_MAX, BEAMS, yaw=np.pi / 4, x=x, y=y
    )
    np.testing.assert_allclose((out[BEAMS // 4], out[3 * BEAMS // 4]), (1.0, 3.0), atol=0.01)


def test_bearings_an_off_center_scanner_does_not_reach_read_free():
    x, n = 0.2, 441
    inc = np.deg2rad(220.0) / (n - 1)
    angle = np.deg2rad(-110.0) + inc * np.arange(n)
    ranges = np.where(np.sin(angle) > 0.0, 0.5 / np.maximum(np.sin(angle), 1e-9), np.inf).astype(np.float32)
    out = canonical_scan(np.minimum(ranges, RANGE_MAX), np.deg2rad(-110.0), inc, RANGE_MIN, RANGE_MAX, BEAMS, x=x)
    phi = 2 * np.pi * np.arange(BEAMS) / BEAMS
    left = (phi > np.deg2rad(30.0)) & (phi < np.deg2rad(85.0))
    np.testing.assert_allclose(out[left], 0.5 / np.sin(phi[left]), rtol=0.02)
    assert np.all(out[(phi > np.deg2rad(92.0)) & (phi < np.deg2rad(108.0))] == RANGE_MAX)


def test_an_aligned_mount_leaves_the_scan_bit_for_bit():
    args = (_scan(640, -np.pi, 2 * np.pi / 639, np.inf), -np.pi, 2 * np.pi / 639, RANGE_MIN, RANGE_MAX, BEAMS)
    np.testing.assert_array_equal(canonical_scan(*args), canonical_scan(*args, yaw=0.0, flipped=False, x=0.0, y=0.0))


def test_degenerate_inputs():
    assert canonical_scan(np.array([]), 0.0, 0.1, RANGE_MIN, RANGE_MAX, BEAMS).size == 0
    out = canonical_scan(np.array([1.0]), 0.0, 0.0, RANGE_MIN, RANGE_MAX, BEAMS)
    assert out.shape == (BEAMS,) and np.all(out == RANGE_MAX)

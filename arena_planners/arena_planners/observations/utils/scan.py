"""Canonical 2D scan: `beams` rays over a full circle, ray 0 along the robot heading, CCW."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

_TAU = 2.0 * np.pi


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % _TAU - np.pi


def canonical_scan(
    ranges: ArrayLike,
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    beams: int,
    yaw: float = 0.0,
    flipped: bool = False,
    x: float = 0.0,
    y: float = 0.0,
) -> np.ndarray:
    """Resample a LaserScan to the canonical layout around the center, the scanner at `x`, `y`, `yaw`."""
    r = np.array(ranges, dtype=np.float32)
    n = r.size
    if n == 0:
        return r
    r[~np.isfinite(r) | (r <= 0.0) | (r < range_min)] = range_max
    np.clip(r, range_min, range_max, out=r)
    if n < 2 or angle_increment == 0.0:
        return np.full(beams, range_max, dtype=np.float32)

    bearing = angle_min + angle_increment * np.arange(n, dtype=np.float64)
    theta = _wrap(yaw - bearing if flipped else yaw + bearing)
    seen = theta
    if x or y:
        hit = r < range_max
        px, py = x + r * np.cos(theta), y + r * np.sin(theta)
        seen = np.where(hit, _wrap(np.arctan2(py, px)), theta)
        r = np.where(hit, np.clip(np.hypot(px, py), range_min, range_max), r)
    phi = _wrap((_TAU / beams) * np.arange(beams, dtype=np.float64))
    by_seen = np.argsort(seen, kind="stable")
    ordered = seen[by_seen]
    out = np.interp(phi, ordered, r[by_seen], period=_TAU)

    idx = np.searchsorted(ordered, phi)
    below, above = (idx - 1) % n, idx % n
    gap = np.minimum(np.abs(_wrap(phi - ordered[below])), np.abs(_wrap(phi - ordered[above])))
    apart = np.abs(by_seen[below] - by_seen[above]) != 1
    out[apart & (gap > 1.5 * abs(angle_increment))] = range_max
    return out.astype(np.float32)

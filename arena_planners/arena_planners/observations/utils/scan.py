"""Canonical 2D scan: `beams` rays over a full circle, ray 0 along the robot heading, CCW."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

_TAU = 2.0 * np.pi
_OWN_MARGIN = 0.1  # m
_OWN_EDGE = np.deg2rad(0.5)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % _TAU - np.pi


def _own(r: np.ndarray, bearing: np.ndarray, arcs: Sequence[Sequence[float]]) -> np.ndarray:
    """Per beam whether it ends on the robot itself, at or before the part an arc (from, to, distance) names."""
    out = np.zeros(r.size, dtype=bool)
    for start, stop, distance in arcs:
        within = (bearing - start + _OWN_EDGE) % _TAU <= stop - start + 2.0 * _OWN_EDGE
        out |= within & (r <= distance + _OWN_MARGIN)
    return out


def _joined(r: np.ndarray, hit: np.ndarray, step: float) -> np.ndarray:
    """Per beam whether it and the next one hit the same surface, the last beam's next one being the first."""
    rise = np.roll(r, -1) - r
    before, after = np.sign(rise) * np.roll(rise, 1), np.sign(rise) * np.roll(rise, -1)
    smooth = np.abs(rise) <= 0.05 + 5.0 * step * r
    slanted = np.abs(rise) <= 2.0 * np.maximum(before, after)
    return hit & np.roll(hit, -1) & (smooth | slanted)


def _arcs(start: np.ndarray, sweep: np.ndarray, beams: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(arc, beam, share of the sweep) of every canonical ray within an arc."""
    a, b = start * beams / _TAU, (start + sweep) * beams / _TAU
    first = np.ceil(np.minimum(a, b)).astype(np.intp)
    count = np.maximum(np.floor(np.maximum(a, b)).astype(np.intp) - first + 1, 0)
    arc = np.repeat(np.arange(start.size), count)
    ray = first[arc] + np.arange(arc.size) - np.repeat(np.cumsum(count) - count, count)
    span = np.where(a == b, 1.0, b - a)
    return arc, ray % beams, np.clip((ray - a[arc]) / span[arc], 0.0, 1.0)


def _from_center(
    r: np.ndarray,
    theta: np.ndarray,
    step: float,
    range_min: float,
    range_max: float,
    beams: int,
    x: float,
    y: float,
    own: np.ndarray,
) -> np.ndarray:
    """The nearest hit along each canonical ray of a scanner at `x`, `y`, the beams in `own` left out."""
    hit = (r < range_max) & ~own
    miss = ~hit & ~own
    px, py = x + r * np.cos(theta), y + r * np.sin(theta)
    seen = np.where(hit, np.arctan2(py, px), theta)
    dist = np.where(hit, np.clip(np.hypot(px, py), range_min, range_max), range_max)
    after, sweep = np.roll(dist, -1), _wrap(np.roll(seen, -1) - seen)
    whole = r.size * step > _TAU - 1.5 * step

    joined, free = _joined(r, hit, step), miss & np.roll(miss, -1)
    if not whole:
        joined[-1] = free[-1] = False
    out = np.full(beams, np.inf)
    arc, ray, share = _arcs(seen[joined], sweep[joined], beams)
    np.minimum.at(out, ray, 1.0 / ((1.0 - share) / dist[joined][arc] + share / after[joined][arc]))
    ends = hit & ~(joined & np.roll(joined, 1))
    np.minimum.at(out, np.rint(seen[ends] * beams / _TAU).astype(np.intp) % beams, dist[ends])

    _, ray, _ = _arcs(seen[free], sweep[free], beams)
    np.minimum.at(out, ray, range_max)
    np.minimum.at(out, np.rint(theta[miss] * beams / _TAU).astype(np.intp) % beams, range_max)
    if not whole:
        turn = 1.0 if _wrap(theta[1] - theta[0]) > 0.0 else -1.0
        _, ray, _ = _arcs(seen[-1:], turn * np.mod(turn * (seen[:1] - seen[-1:]), _TAU), beams)
        np.minimum.at(out, ray, range_max)

    known = np.flatnonzero(np.isfinite(out))
    if not known.size:
        return np.full(beams, range_max)
    dark = np.flatnonzero(~np.isfinite(out))
    at = np.searchsorted(known, dark)
    out[dark] = np.maximum(out[known[at - 1]], out[known[at % known.size]])
    return out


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
    own: Sequence[Sequence[float]] = (),
) -> np.ndarray:
    """Resample a LaserScan to the canonical layout around the center, the scanner at `x`, `y`, `yaw`, less `own`."""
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
    blocked = _own(r, bearing, own)
    if x or y or blocked.any():
        return _from_center(
            r.astype(np.float64), theta, abs(angle_increment), range_min, range_max, beams, x, y, blocked
        ).astype(np.float32)
    phi = _wrap((_TAU / beams) * np.arange(beams, dtype=np.float64))
    by_seen = np.argsort(theta, kind="stable")
    ordered = theta[by_seen]
    out = np.interp(phi, ordered, r[by_seen], period=_TAU)

    idx = np.searchsorted(ordered, phi)
    below, above = (idx - 1) % n, idx % n
    gap = np.minimum(np.abs(_wrap(phi - ordered[below])), np.abs(_wrap(phi - ordered[above])))
    apart = np.abs(by_seen[below] - by_seen[above]) != 1
    out[apart & (gap > 1.5 * abs(angle_increment))] = range_max
    return out.astype(np.float32)

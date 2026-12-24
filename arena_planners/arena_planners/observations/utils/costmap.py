"""Costmap grid wrapper for clearance queries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

# nav2 publishes its costmap as an OccupancyGrid rescaled to 0-100, where the
# inscribed (253) and lethal (254) costs land on 99 and 100. A robot centre at or
# above the inscribed cost is in collision by definition, which makes 99 the
# threshold regardless of the robot's footprint.
_BLOCKED = 99
_LETHAL = 100


@dataclass(frozen=True)
class CostmapGrid:
    """Occupancy costmap with world->cell lookup. Not wire-serialisable by design."""

    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float
    _clearance: dict[float, np.ndarray] = field(default_factory=dict, compare=False, repr=False)

    def is_clear(self, x: float, y: float) -> bool:
        """True if a robot centre at (x, y) is outside the inscribed region; unknown is unobserved, not blocked."""
        if self.resolution <= 0.0 or self.data.size == 0:
            return True
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)
        if not (0 <= row < self.data.shape[0] and 0 <= col < self.data.shape[1]):
            return True
        return int(self.data[row, col]) < _BLOCKED

    def keeps_clearance(self, x: float, y: float, radius: float) -> Callable[[float, float], bool]:
        """Test of a robot center keeping `radius` from lethal cells, or the clearance (x, y) has if less."""
        if self.resolution <= 0.0 or self.data.size == 0:
            return lambda _x, _y: True
        grid = self._clearance.get(radius)
        if grid is None:
            grid = _capped_distance(self.data >= _LETHAL, radius / self.resolution) * self.resolution
            self._clearance[radius] = grid
        need = min(radius, self._lookup(grid, x, y, radius))
        return lambda px, py: self._lookup(grid, px, py, radius) >= need

    def _lookup(self, grid: np.ndarray, x: float, y: float, outside: float) -> float:
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            return outside
        return float(grid[row, col])


def _capped_distance(lethal: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean distance in cells from each cell center to the nearest `lethal` one, `cap` where none is nearer."""
    n = int(np.ceil(cap))
    rows, cols = lethal.shape
    across = np.full((rows, cols), float(n + 1))
    for dx in range(-n, n + 1):
        c0, c1 = max(0, -dx), min(cols, cols - dx)
        if c0 < c1:
            hit = lethal[:, c0 + dx : c1 + dx]
            across[:, c0:c1] = np.where(hit, np.minimum(across[:, c0:c1], abs(dx)), across[:, c0:c1])
    square = np.full((rows, cols), float(n + 1) ** 2)
    for dy in range(-n, n + 1):
        r0, r1 = max(0, -dy), min(rows, rows - dy)
        if r0 < r1:
            square[r0:r1] = np.minimum(square[r0:r1], dy * dy + across[r0 + dy : r1 + dy] ** 2)
    return np.minimum(np.sqrt(square), cap)

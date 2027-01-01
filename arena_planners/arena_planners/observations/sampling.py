"""When a source on the sim clock samples next, inferred from the stamps it produced."""

from __future__ import annotations

_EPS_NS = 1_000


class SampleGrid:
    """Samples every `period_ns`, each stamped at the first sim step of `step_ns` at or after its grid point."""

    def __init__(self, period_ns: int, step_ns: int) -> None:
        self._period = max(period_ns, step_ns)
        self._step = step_ns
        self._base: int | None = None
        self._count = 0
        self._skipped = 0
        self._low = 0
        self._high = 0

    def clear(self) -> None:
        self._base = None

    def observe(self, stamp_ns: int) -> None:
        """Narrow the offset by a sample taken at its first sim step, starting over at one that does not fit."""
        stamp_ns = self._on_step(stamp_ns)
        if self._base is not None:
            count = round((stamp_ns - self._base) / self._period)
            offset = stamp_ns - self._base - count * self._period
            low = max(self._low, offset - self._step)
            high = min(self._high, offset)
            if count >= self._count and low + _EPS_NS < high:
                self._count, self._skipped, self._low, self._high = count, 0, low, high
                return
        self._base, self._count, self._skipped, self._low, self._high = stamp_ns, 0, 0, -self._step, 0

    def skip(self, now_ns: int) -> None:
        """Take the samples due up to `now_ns` as not coming, the next one is owed again."""
        while self.owed(now_ns):
            self._skipped += 1

    def owed(self, now_ns: int) -> bool | None:
        """Whether a sample after the last one is stamped up to `now_ns`, None when the stamps leave it open."""
        if self._base is None:
            return None
        now_ns = self._on_step(now_ns)
        point = self._base + (self._count + self._skipped + 1) * self._period
        if point + self._high <= now_ns + _EPS_NS:
            return True
        if point + self._low >= now_ns - _EPS_NS:
            return False
        return None

    def _on_step(self, stamp_ns: int) -> int:
        """The first sim step at or after `stamp_ns`."""
        return -(-stamp_ns // self._step) * self._step


class SampleChain:
    """Samples each taken at the first sim step `period_ns` or more after the one before."""

    def __init__(self, period_ns: int, step_ns: int) -> None:
        self._period = max(period_ns, step_ns)
        self._stride = -(-self._period // step_ns) * step_ns
        self._last: int | None = None

    def observe(self, stamp_ns: int) -> None:
        self._last = stamp_ns

    def skip(self, now_ns: int) -> None:
        """Take the samples due up to `now_ns` as not coming, the next one is owed again."""
        while self._last is not None and self.owed(now_ns):
            self._last += self._stride

    def owed(self, now_ns: int) -> bool | None:
        """Whether a sample after the last one is stamped up to `now_ns`, None before the first."""
        return None if self._last is None else self._last + self._period <= now_ns + _EPS_NS

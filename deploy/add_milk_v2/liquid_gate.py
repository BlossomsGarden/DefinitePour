"""Validate upright S2 detector landmarks and latch one observed liquid crossing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

_MAX_AGE_NS = 200_000_000
_MAX_GAP_NS = 250_000_000
_MIN_VISIBILITY = 0.5
_MAX_RATIO_STEP = 0.20
_BELOW_FRAMES = 2
_AT_LINE_FRAMES = 5
_MIN_HOLD_NS = 50_000_000

_Point = tuple[float, float]


@dataclass(frozen=True)
class _Reading:
    positions: tuple[_Point, ...]
    height: float
    ratio: float


def _valid_rim(left: _Point, right: _Point, front: _Point) -> bool:
    width = right[0] - left[0]
    if width < 24 or abs(right[1] - left[1]) > 0.6 * width:
        return False
    center_x = (left[0] + right[0]) / 2
    center_y = (left[1] + right[1]) / 2
    return abs(front[0] - center_x) <= 0.4 * width and abs(front[1] - center_y) <= 0.5 * width


def _measure(points: list[list[float]]) -> _Reading | None:
    if not isinstance(points, (list, tuple)) or len(points) != 7:
        return None
    positions: list[_Point] = []
    for row in points:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return None
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in row):
            return None
        horizontal, vertical, probability = row
        if not (0 <= horizontal <= 511 and 0 <= vertical <= 511 and _MIN_VISIBILITY <= probability <= 1):
            return None
        positions.append((float(horizontal), float(vertical)))

    top_left, top_right, top, bottom_left, bottom_right, bottom, fluid = positions
    if not _valid_rim(top_left, top_right, top) or not _valid_rim(bottom_left, bottom_right, bottom):
        return None
    top_width = top_right[0] - top_left[0]
    bottom_width = bottom_right[0] - bottom_left[0]
    if not 0.4 <= bottom_width / top_width <= 2:
        return None

    axis_x = top[0] - bottom[0]
    axis_y = top[1] - bottom[1]
    if -axis_y < 32 or abs(axis_x) > -axis_y:
        return None
    for upper, lower in ((top_left, bottom_left), (top_right, bottom_right)):
        if not 0.4 <= (upper[1] - lower[1]) / axis_y <= 2:
            return None

    offset_x = fluid[0] - bottom[0]
    offset_y = fluid[1] - bottom[1]
    height_squared = axis_x**2 + axis_y**2
    ratio = (offset_x * axis_x + offset_y * axis_y) / height_squared
    if not 0 <= ratio <= 1:
        return None
    height = math.sqrt(height_squared)
    left = bottom_left[0] + ratio * (top_left[0] - bottom_left[0])
    width = bottom_width + ratio * (top_width - bottom_width)
    lateral = abs(offset_x * axis_y - offset_y * axis_x) / height
    if not left <= fluid[0] <= left + width or lateral > 0.35 * width:
        return None
    return _Reading(tuple(positions), height, ratio)


def _jumped(previous: _Reading, current: _Reading) -> bool:
    if abs(current.ratio - previous.ratio) > _MAX_RATIO_STEP:
        return True
    limit = max(24.0, 0.25 * previous.height)
    return any(math.dist(old, new) > limit for old, new in zip(previous.positions, current.positions, strict=True))


class LiquidGate:
    """Latch one geometric crossing after two low and five high observations.

    The image landmarks only screen for inconsistent detections and sudden
    motion. Only the near-wall intersection in millimetres decides crossing.
    Rejection clears evidence; a confirmed crossing remains latched.

    Args:
        target_mm: Selected ring height above the bottom.
        cup_mm: Total cup height for the arming margin and jump limit.
    """

    def __init__(self, target_mm: float, cup_mm: float) -> None:
        for value in (target_mm, cup_mm):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("Expected finite target_mm and cup_mm")
        if not 0 < target_mm < cup_mm:
            raise ValueError("target_mm must be strictly inside the cup")
        self._target = target_mm
        self._cup_mm = cup_mm
        self._arm_level = target_mm - min(0.02 * cup_mm, target_mm / 2)
        self._last_stamp: int | None = None
        self._previous: _Reading | None = None
        self._below = 0
        self._at_line = 0
        self._first_at_line_ns = 0
        self.height_mm: float | None = None
        self.fired: bool = False

    def _accept_stamp(self, stamp_ns: int, now_ns: int) -> bool:
        if type(stamp_ns) is not int or type(now_ns) is not int or not 0 <= stamp_ns <= now_ns:
            return False
        previous = self._last_stamp
        if previous is not None and stamp_ns <= previous:
            return False
        self._last_stamp = stamp_ns
        return now_ns - stamp_ns <= _MAX_AGE_NS and (previous is None or stamp_ns - previous <= _MAX_GAP_NS)

    def observe(self, points: list[list[float]], stamp_ns: int, now_ns: int, height_mm: float | None) -> bool:
        """Consume one detection in capture order.

        Args:
            points: Seven [x, y, visibility] rows in 512-square detector pixels.
                Top and bottom each have left, right and front points, followed
                by the fluid point. All visibility probabilities must be at least 0.5.
            stamp_ns: Capture time in nanoseconds, strictly increasing with gaps up to 250 ms.
            now_ns: Current time on the same clock. Accepted age is 0 through 200 ms.
            height_mm: Same-frame geometric solution, or None for an unsolved frame.

        Returns:
            True only on the observation that first confirms the crossing.
        """
        if self.fired:
            return False
        reading = _measure(points) if self._accept_stamp(stamp_ns, now_ns) else None
        if (
            reading is None
            or isinstance(height_mm, bool)
            or not isinstance(height_mm, Real)
            or not 0 <= height_mm <= self._cup_mm
            or (self.height_mm is not None and abs(height_mm - self.height_mm) > _MAX_RATIO_STEP * self._cup_mm)
            or (self._previous is not None and _jumped(self._previous, reading))
        ):
            self._previous = None
            self.height_mm = None
            self._below = 0
            self._at_line = 0
            return False

        self._previous = reading
        self.height_mm = height_mm
        if self._below < _BELOW_FRAMES:
            self._below = self._below + 1 if self.height_mm <= self._arm_level else 0
            return False
        if self.height_mm < self._target:
            self._at_line = 0
            return False
        if self._at_line == 0:
            self._first_at_line_ns = stamp_ns
        self._at_line += 1
        self.fired = self._at_line >= _AT_LINE_FRAMES and stamp_ns - self._first_at_line_ns >= _MIN_HOLD_NS
        return self.fired

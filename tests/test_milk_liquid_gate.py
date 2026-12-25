"""Exercise S2 liquid crossing decisions with synthetic detector rows and capture times."""

import math

import pytest

from deploy.add_milk_v2.liquid_gate import LiquidGate

_STEP_NS = 50_000_000


def _points(ratio: float) -> list[list[float]]:
    return [
        [130, 100, 0.9],
        [370, 100, 0.9],
        [250, 130, 0.9],
        [150, 350, 0.9],
        [350, 350, 0.9],
        [250, 370, 0.9],
        [250, 370 - 240 * ratio, 0.9],
    ]


def _feed(gate: LiquidGate, ratios: list[float], start_ns: int = 0) -> list[bool]:
    results = []
    for index, ratio in enumerate(ratios):
        stamp = start_ns + index * _STEP_NS
        results.append(gate.observe(_points(ratio), stamp, stamp, ratio))
    return results


def _pending_gate() -> LiquidGate:
    gate = LiquidGate(0.5, 1.0)
    assert not any(_feed(gate, [0.4, 0.45, 0.5, 0.51]))
    assert gate.height_mm == pytest.approx(0.51)
    return gate


@pytest.mark.parametrize("target", [-0.1, 0, 1, 1.1, math.nan, math.inf, True, "0.5", None])
def test_invalid_target(target: object) -> None:
    """Reject unusable targets before consuming detector output."""
    with pytest.raises(ValueError, match=".*target_mm"):
        LiquidGate(target, 1.0)


def test_tilted_front_axis() -> None:
    """A tilted but plausible cup must pass the landmark filter."""
    gate = LiquidGate(0.75, 1.0)
    assert gate.height_mm is None and not gate.fired
    points = _points(0.5)
    for row in points[:3]:
        row[0] += 40
    points[6] = [294, 254, 0.5]
    assert not gate.observe(points, 0, 200_000_000, 0.5)
    assert gate.height_mm == pytest.approx(0.5)


def test_crossing_requires_stable_below_then_consecutive_at_line() -> None:
    """Reject a high start, isolated dips, near-line jitter and interrupted high runs."""
    gate = LiquidGate(0.5, 1.0)
    ratios = [0.53, 0.52, 0.51, 0.4, 0.49, 0.49, 0.5, 0.52, 0.51]
    ratios += [0.42, 0.45, 0.49, 0.5, 0.51, 0.49, 0.5, 0.51, 0.5, 0.52, 0.5]
    assert _feed(gate, ratios) == [False] * (len(ratios) - 1) + [True]
    assert gate.fired
    assert not any(_feed(gate, [0.4, 0.4, 0.5, 0.5, 0.5], len(ratios) * _STEP_NS))
    assert not gate.observe([], 0, 0, None)
    assert gate.fired


def test_target_controls_crossing() -> None:
    """A different target changes both arming and crossing levels."""
    gate = LiquidGate(0.75, 1.0)
    ratios = [0.625, 0.625, 0.7, 0.7, 0.7, 0.75, 0.75, 0.75, 0.75, 0.75]
    assert _feed(gate, ratios) == [False] * 9 + [True]


def test_hold_uses_capture_time_and_restarts_after_dip() -> None:
    """A burst of distinct stamps cannot substitute for sustained evidence."""
    gate = LiquidGate(0.5, 1.0)
    assert not any(_feed(gate, [0.4, 0.45, 0.5]))
    assert not gate.observe(_points(0.49), 150_000_000, 150_000_000, 0.49)
    for stamp in (200_000_000, 200_000_001, 200_000_002, 200_000_003, 249_999_999):
        assert not gate.observe(_points(0.5), stamp, 300_000_000, 0.5)
    assert gate.observe(_points(0.5), 250_000_000, 300_000_000, 0.5)


@pytest.mark.parametrize(
    "stamp,now",
    [
        (200_000_000, 400_000_001),
        (200_000_000, 199_999_999),
        (150_000_000, 200_000_000),
        (149_999_999, 200_000_000),
        (400_000_001, 400_000_001),
    ],
    ids=["stale", "future", "duplicate", "out-of-order", "gap"],
)
def test_bad_stamp_cancels_pending_crossing(stamp: int, now: int) -> None:
    """Reject the closing sample and require a fresh approach from below."""
    gate = _pending_gate()
    assert not gate.observe(_points(0.52), stamp, now, 0.52)
    assert gate.height_mm is None
    ratios = [0.52, 0.51, 0.5, 0.45, 0.45, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert _feed(gate, ratios, max(stamp, now) + 1) == [False] * 9 + [True]


def test_gap_and_age_limits_are_inclusive() -> None:
    """Allow the last qualifying capture at both time boundaries."""
    gate = _pending_gate()
    for stamp in (150_000_001, 150_000_002):
        assert not gate.observe(_points(0.5), stamp, stamp, 0.5)
    assert gate.observe(_points(0.5), 400_000_002, 600_000_002, 0.5)


def test_replayed_rows_cannot_rebuild_crossing() -> None:
    """A rejected timestamp must not roll back the stream's high-water mark."""
    gate = _pending_gate()
    for stamp in (0, 50_000_000, 100_000_000, 150_000_000):
        assert not gate.observe(_points(0.4), stamp, 200_000_000, 0.4)
        assert gate.height_mm is None
    assert not any(_feed(gate, [0.5, 0.5, 0.5], 200_000_000))
    assert gate.height_mm == 0.5
    assert not gate.fired


@pytest.mark.parametrize("index", range(7))
def test_every_landmark_must_be_visible(index: int) -> None:
    """A single unreliable landmark breaks the crossing sequence."""
    gate = _pending_gate()
    points = _points(0.52)
    points[index][2] = 0.49
    assert not gate.observe(points, 200_000_000, 200_000_000, 0.5)
    assert gate.height_mm is None
    assert not any(_feed(gate, [0.52, 0.52, 0.52], 250_000_000))


@pytest.mark.parametrize(
    "points",
    [None, [], _points(0.5)[:-1], _points(0.5) + [[0, 0, 1]], [[0, 1]] * 7, [[0, 1, 1, 1]] * 7],
)
def test_malformed_payload(points: object) -> None:
    """Malformed detector responses invalidate pending evidence without raising."""
    gate = _pending_gate()
    assert not gate.observe(points, 200_000_000, 200_000_000, 0.5)
    assert gate.height_mm is None


@pytest.mark.parametrize(
    "index,row",
    [
        (0, [math.nan, 100, 1]),
        (1, [370, math.inf, 1]),
        (2, [250, 130, math.nan]),
        (3, [150, 350, 1.01]),
        (4, [512, 350, 1]),
        (5, [250, -1, 1]),
        (6, [250, "250", 1]),
        (0, [380, 100, 1]),
        (1, [135, 100, 1]),
        (2, [250, 370, 1]),
        (3, [150, 90, 1]),
        (5, [105, 350, 1]),
        (6, [250, 110, 1]),
        (6, [250, 400, 1]),
        (6, [400, 250, 1]),
    ],
)
def test_invalid_landmarks_rejected_on_first_frame(index: int, row: list[float]) -> None:
    """Detect bad coordinates and impossible geometry without a previous reference."""
    points = _points(0.5)
    points[index] = row
    gate = LiquidGate(0.5, 1.0)
    assert not gate.observe(points, 0, 0, 0.5)
    assert gate.height_mm is None


def test_fluid_outside_wall_with_off_center_front_points() -> None:
    """Check the interpolated wall even when the fluid point is near the front axis."""
    points = _points(0.5)
    points[2][0] = points[5][0] = 320
    points[6][0] = 370
    gate = LiquidGate(0.5, 1.0)
    assert not gate.observe(points, 0, 0, 0.5)
    assert gate.height_mm is None


@pytest.mark.parametrize("translate", [False, True], ids=["fluid-jump", "whole-cup-jump"])
def test_jump_clears_evidence(translate: bool) -> None:
    """Reject both sudden changes in height and a relocated cup at the same height."""
    gate = _pending_gate()
    points = _points(0.51 if translate else 0.74)
    if translate:
        for row in points:
            row[0] += 80
    assert not gate.observe(points, 200_000_000, 200_000_000, 0.5)
    assert gate.height_mm is None
    for stamp in (250_000_000, 300_000_000, 350_000_000):
        assert not gate.observe(points, stamp, stamp, 0.5)
    assert not gate.fired


@pytest.mark.parametrize("invalid", [None, True, math.nan, math.inf, -1, 1.01, 0.8])
def test_geometry_rejection_resets_evidence(invalid: object) -> None:
    """Never substitute the image fraction for a missing or implausible solution."""
    gate = _pending_gate()
    assert not gate.observe(_points(0.52), 200_000_000, 200_000_000, invalid)
    assert gate.height_mm is None
    assert not any(_feed(gate, [0.52] * 6, 250_000_000))


def test_ring_overrides_projected_fraction() -> None:
    """The same high image point can be physically below or above the mark."""
    gate = LiquidGate(59.182, 121.0)
    results = []
    for index, height in enumerate([54.0] * 6 + [59.182] * 5):
        stamp = index * _STEP_NS
        results.append(gate.observe(_points(0.65), stamp, stamp, height))
    assert results == [False] * 10 + [True]

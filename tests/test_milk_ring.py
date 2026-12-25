"""Check cup configuration and left-wrist liquid heights against independent replay data.

Each sample pairs the left DINOv3 stage-two predictions in task_{id}.npz
with independent four-hypothesis geometric measurements by source frame number.
"""

import json
import math
from pathlib import Path

import pytest

from deploy.add_milk_v2.liquid_geometry import RingEstimator
from deploy.add_milk_v2.liquid_profile import load_profile

_DATA = Path(__file__).resolve().parents[1] / "deploy" / "add_milk_v2"
_CUP = _DATA / "cup.json"
_CAMERA = _DATA / "left_wrist.json"
_MILK_ROI = (180, 455, 1110, 1110)
_MILK_715 = [
    [152.89764404, 120.70866394, 0.99998879],
    [362.12597656, 112.6614151, 0.9999944],
    [257.5118103, 72.42519379, 0.99999988],
    [181.06298828, 446.62203979, 0.99995303],
    [337.98425293, 442.59841919, 0.99995816],
    [261.53543091, 474.78741455, 0.99998856],
    [261.53543091, 362.12597656, 0.99998879],
]


@pytest.mark.parametrize("mark,target_mm", [(1, 32.258), (4, 59.182), (5, 92.710)])
def test_measured_profile(mark: int, target_mm: float) -> None:
    """Include both endpoints and select the one-based mark above the base."""
    profile = load_profile(_CUP, _CAMERA, mark)
    assert profile.heights_mm == pytest.approx((0, 32.258, 44.450, 51.562, 59.182, 92.710, 121))
    assert profile.radii_mm == pytest.approx((31.350, 34.671, 35.941, 36.449, 37.465, 40.259, 48.850))
    assert profile.target_mm == pytest.approx(target_mm)


@pytest.mark.parametrize("mark", [-1, 0, 6, True, 4.0, "4"])
def test_invalid_target_mark(mark: object) -> None:
    """Reject endpoints, unknown marks and values that merely coerce to integers."""
    with pytest.raises(ValueError, match="target mark"):
        load_profile(_CUP, _CAMERA, mark)


@pytest.mark.parametrize(
    "field,value",
    [
        ("unit", "cm"),
        ("bottom_diameter_mm", 0),
        ("height_mm", 92.710),
        ("top_diameter_mm", 80.518),
        ("height_mm", math.inf),
    ],
)
def test_invalid_cup_dimensions(tmp_path: Path, field: str, value: object) -> None:
    """Enforce millimetres and a positive, strictly expanding wall through the rim."""
    cup = json.loads(_CUP.read_text(encoding="utf-8"))
    cup[field] = value
    path = tmp_path / "cup.json"
    path.write_text(json.dumps(cup), encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(path, _CAMERA, 4)


@pytest.mark.parametrize("field,value", [("id", 1), ("height_mm", 32.258), ("diameter_mm", 69.0), ("height_mm", True)])
def test_invalid_intermediate_mark(tmp_path: Path, field: str, value: object) -> None:
    """Validate intermediate knots even when the requested mark is elsewhere."""
    cup = json.loads(_CUP.read_text(encoding="utf-8"))
    cup["marks"][1][field] = value
    path = tmp_path / "cup.json"
    path.write_text(json.dumps(cup), encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(path, _CAMERA, 4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("frame_id", "camera_fisheye_righthand_up_optical"),
        ("distortion_model", "plumb_bob"),
        ("width", 1536),
        ("height", 1920),
        ("K", [1, 0, 0]),
        ("K", [0, 0, 952, 0, 445, 760, 0, 0, 1]),
        ("K", [445, 0, 1920, 0, 445, 760, 0, 0, 1]),
        ("D", [0, 0, 0]),
        ("D", [0, math.nan, 0, 0]),
    ],
)
def test_invalid_wrist_calibration(tmp_path: Path, field: str, value: object) -> None:
    """Reject incompatible raw images, intrinsics and fisheye coefficients."""
    camera = json.loads(_CAMERA.read_text(encoding="utf-8"))
    camera[field] = value
    path = tmp_path / "left_wrist.json"
    path.write_text(json.dumps(camera), encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(_CUP, path, 4)


@pytest.mark.parametrize(
    "roi,mark,points,expected_mm",
    [
        pytest.param(
            _MILK_ROI,
            4,
            [
                [152.89764404, 120.70866394, 0.99990773],
                [366.14959717, 128.75590515, 0.99955732],
                [257.5118103, 76.44882202, 0.99999928],
                [181.06298828, 438.57479858, 0.99958807],
                [337.98425293, 442.59841919, 0.99957842],
                [261.53543091, 474.78741455, 0.99959439],
                [257.5118103, 454.66928101, 0.98840511],
            ],
            14.04271583,
            id="task-1-frame-365",
        ),
        pytest.param(
            _MILK_ROI,
            4,
            _MILK_715,
            42.52693153,
            id="task-1-frame-715",
        ),
        pytest.param(
            _MILK_ROI,
            4,
            [
                [156.92126465, 120.70866394, 0.99996591],
                [366.14959717, 128.75590515, 0.99998856],
                [257.5118103, 72.42519379, 0.99999976],
                [181.06298828, 442.59841919, 0.99987376],
                [337.98425293, 442.59841919, 0.9999032],
                [261.53543091, 474.78741455, 0.99995804],
                [261.53543091, 342.00787354, 0.99996936],
            ],
            47.89160845,
            id="task-1-frame-765",
        ),
        pytest.param(
            _MILK_ROI,
            4,
            [
                [156.92126465, 120.70866394, 0.99997723],
                [366.14959717, 120.70866394, 0.99999344],
                [253.4881897, 72.42519379, 0.99999988],
                [181.06298828, 442.59841919, 0.99991119],
                [337.98425293, 442.59841919, 0.99990654],
                [261.53543091, 474.78741455, 0.99996674],
                [261.53543091, 317.8661499, 0.99994051],
            ],
            53.13488654,
            id="task-1-frame-815",
        ),
        pytest.param(
            _MILK_ROI,
            4,
            [
                [152.89764404, 120.70866394, 0.99991179],
                [366.14959717, 124.73228455, 0.99996233],
                [257.5118103, 72.42519379, 0.99999976],
                [181.06298828, 442.59841919, 0.99993944],
                [337.98425293, 442.59841919, 0.99996889],
                [261.53543091, 474.78741455, 0.99998152],
                [261.53543091, 297.74801636, 0.99995148],
            ],
            59.22201997,
            id="task-1-frame-858",
        ),
        pytest.param(
            _MILK_ROI,
            4,
            [
                [152.89764404, 120.70866394, 0.99992335],
                [362.12597656, 136.80314636, 0.99995255],
                [253.4881897, 72.42519379, 0.99999976],
                [181.06298828, 442.59841919, 0.99992669],
                [337.98425293, 438.57479858, 0.99997163],
                [261.53543091, 474.78741455, 0.99997866],
                [265.55905151, 273.60629272, 0.99996412],
            ],
            63.90727379,
            id="task-1-frame-915",
        ),
        pytest.param(
            (250, 560, 960, 960),
            1,
            [
                [148.87400818, 136.80314636, 0.99999857],
                [337.98425293, 128.75590515, 0.99902833],
                [241.41732788, 88.51968384, 1],
                [197.15748596, 406.38583374, 0.99999428],
                [329.93701172, 406.38583374, 0.99999917],
                [265.55905151, 430.52755737, 0.99999917],
                [261.53543091, 366.14959717, 0.99999881],
            ],
            29.01525004,
            id="task-7-frame-445",
        ),
    ],
)
def test_replay_height(
    roi: tuple[int, int, int, int], mark: int, points: list[list[float]], expected_mm: float
) -> None:
    """Recover absolute height from a single frame without any preceding pose."""
    estimator = RingEstimator(load_profile(_CUP, _CAMERA, mark), roi)
    assert estimator.measure(points) == pytest.approx(expected_mm, abs=0.01)


@pytest.mark.parametrize(
    "row,column,value",
    [
        pytest.param(2, 0, math.nan, id="nonfinite-rim"),
        pytest.param(6, 1, math.inf, id="nonfinite-liquid"),
        pytest.param(6, 2, 0.49, id="low-confidence"),
        pytest.param(1, 2, 0.1, id="low-rim-confidence"),
        pytest.param(2, 2, 1.1, id="invalid-probability"),
        pytest.param(6, 2, math.nan, id="nonfinite-probability"),
        pytest.param(2, 1, 400.0, id="inconsistent-rim"),
        pytest.param(6, 0, 0.0, id="ray-misses-cup"),
    ],
)
def test_unmeasurable_frame(row: int, column: int, value: float) -> None:
    """Reject unreliable poses and missing intersections even after a valid frame."""
    estimator = RingEstimator(load_profile(_CUP, _CAMERA, 4), _MILK_ROI)
    points = [point.copy() for point in _MILK_715]
    assert estimator.measure(points) == pytest.approx(42.52693153, abs=0.01)
    points[row][column] = value
    assert estimator.measure(points) is None


def test_incomplete_detection() -> None:
    """Reject missing visibility, missing liquid and unexpected extra points."""
    estimator = RingEstimator(load_profile(_CUP, _CAMERA, 4), _MILK_ROI)
    assert estimator.measure(_MILK_715[:-1]) is None
    assert estimator.measure(_MILK_715 + [[0, 0, 1]]) is None
    assert estimator.measure([*_MILK_715[:-1], [250, 300]]) is None

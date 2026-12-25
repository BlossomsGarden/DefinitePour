"""Load the measured cup wall and raw S2 left-wrist fisheye calibration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CupProfile:
    """Immutable bottom-to-rim wall knots in mm and raw-pixel camera intrinsics."""

    heights_mm: tuple[float, ...]
    radii_mm: tuple[float, ...]
    target_mm: float
    matrix: tuple[tuple[float, ...], ...]
    distortion: tuple[float, ...]


def _number(value: object, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected finite number for {field}")
    return float(value)


def _read(path: Path) -> dict:
    data = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _vector(camera: dict, key: str, size: int) -> tuple[float, ...]:
    values = camera.get(key)
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"Expected {size} entries for {key}")
    return tuple(_number(value, key) for value in values)


def load_profile(cup_path: Path, calibration_path: Path, target_mark: int) -> CupProfile:
    """Validate the cup and camera files before starting the isolated reader.

    Args:
        cup_path: Millimetre profile with strictly increasing diameters and heights.
        calibration_path: Unrotated left optical frame with flat K and D arrays.
        target_mark: One-based mark number counted from the bottom.

    Raises:
        ValueError: If dimensions, mark numbering or intrinsics are inconsistent.
        OSError: If a configuration file is inaccessible.
    """
    cup = _read(cup_path)
    marks = cup.get("marks")
    if cup.get("unit") != "mm" or not isinstance(marks, list):
        raise ValueError("Expected cup unit mm and a marks array")
    if type(target_mark) is not int or not 1 <= target_mark <= len(marks):
        raise ValueError(f"Unknown target mark: {target_mark}")
    heights = [0.0]
    diameters = [_number(cup.get("bottom_diameter_mm"), "bottom_diameter_mm")]
    for index, mark in enumerate(marks, 1):
        if not isinstance(mark, dict) or type(mark.get("id")) is not int or mark["id"] != index:
            raise ValueError(f"Expected bottom-up mark id {index}")
        heights.append(_number(mark.get("height_mm"), f"mark {index} height_mm"))
        diameters.append(_number(mark.get("diameter_mm"), f"mark {index} diameter_mm"))
    heights.append(_number(cup.get("height_mm"), "height_mm"))
    diameters.append(_number(cup.get("top_diameter_mm"), "top_diameter_mm"))
    if diameters[0] <= 0 or any(
        upper <= lower for values in (heights, diameters) for lower, upper in zip(values[:-1], values[1:], strict=True)
    ):
        raise ValueError("Cup heights and positive diameters must increase from bottom to rim")

    camera = _read(calibration_path)
    if (
        camera.get("frame_id") != "camera_fisheye_lefthand_up_optical"
        or camera.get("distortion_model") != "equidistant"
        or (camera.get("width"), camera.get("height")) != (1920, 1536)
    ):
        raise ValueError("Expected raw left wrist 1920x1536 equidistant calibration")
    intrinsic = _vector(camera, "K", 9)
    if (
        min(intrinsic[0], intrinsic[4]) <= 0
        or not 0 <= intrinsic[2] < 1920
        or not 0 <= intrinsic[5] < 1536
        or intrinsic[1] != 0
        or intrinsic[3] != 0
        or intrinsic[6:] != (0, 0, 1)
    ):
        raise ValueError("Invalid camera K matrix")
    return CupProfile(
        tuple(heights),
        tuple(diameter / 2 for diameter in diameters),
        heights[target_mark],
        (intrinsic[:3], intrinsic[3:6], intrinsic[6:]),
        _vector(camera, "D", 4),
    )

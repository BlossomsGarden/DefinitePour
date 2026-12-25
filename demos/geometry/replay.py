"""Replay saved left-wrist DINOv3 peaks without using printed marks."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from geometry import Camera, Cup, fit, read_height


def load_clip(folder: Path, task: int, calibration: Path) -> tuple[Camera, int, np.ndarray]:
    """Read matching sensor intrinsics, crop and left-wrist stage-two peaks."""
    series = json.loads((folder / f"task_{task}.json").read_text())
    target = json.loads(calibration.with_name("cup.json").read_text())["targets"][f"3.{task}"]
    sensor = json.loads(calibration.read_text())
    if (sensor["width"], sensor["height"]) != (1920, 1536) or sensor["distortion_model"] != "equidistant":
        raise ValueError(f"Unexpected calibration for {task}")
    camera = Camera(np.array(sensor["K"]).reshape(3, 3), np.array(sensor["D"]), np.array(target["roi"]))
    peaks = np.asarray(series["points"], dtype=float)
    count = target["stop"] - target["first"]
    if series["first"] != target["first"] or peaks.shape != (count, 7, 3) or not np.isfinite(peaks).all():
        raise ValueError(f"Invalid prediction sequence for task {task}")
    return camera, series["first"], peaks


def main() -> None:
    """Write per-frame diagnostics for near/far rim hypotheses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("task", type=int, choices=(1, 7))
    parser.add_argument("output", type=Path)
    parser.add_argument("--dimensions", nargs=3, type=float, required=True, metavar=("BASE_D", "TOP_D", "HEIGHT"))
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    bottom, top, height = args.dimensions
    if not 0 < bottom <= top or height <= 0 or args.stride <= 0:
        raise ValueError("Expected positive cup dimensions and stride")
    cup = Cup(bottom / 2, top / 2, height)
    camera, first, peaks = load_clip(args.folder, args.task, args.calibration)
    print(args.task, camera, cup.volume(height), flush=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "visible", "branch", "rms_px", "height_mm", "ml",
                         "bottom_x", "bottom_y", "bottom_z", "axis_x", "axis_z"])
        for index in range(0, len(peaks), args.stride):
            points = peaks[index, :, :2]
            visible = int(np.all(peaks[index, :, 2] > 0.5))
            for branch in itertools.product((0, 1), repeat=2):
                tilt = (branch[0] - branch[1]) * 0.5
                pose, error = min((fit(camera, cup, points, branch, start)
                                   for start in (tilt, -0.6 if tilt >= 0 else 0.6)), key=lambda item: item[1])
                level = read_height(camera, cup, pose, points[6]) if np.isfinite(error) else np.nan
                name = "".join("NF"[side] for side in branch)
                writer.writerow([first + index, visible, name, error, level, cup.volume(level), *pose])


if __name__ == "__main__":
    main()

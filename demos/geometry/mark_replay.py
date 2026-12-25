"""Compare measured cup sections and a tracked near-wall ink stroke to DINOv3."""

import argparse
import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from geometry import Camera, Cup, basis, read_height
from replay import load_clip


@dataclass
class Profile:
    """Piecewise linear measured wall with an indexed target section."""

    heights: np.ndarray
    radii: np.ndarray
    target: int
    name: str

    def level(self, camera: Camera, pose: np.ndarray, point: np.ndarray) -> float:
        """Intersect one pixel ray with each section of the near wall."""
        axis, _, _ = basis(pose)
        for index, start in enumerate(self.heights[:-1]):
            segment = Cup(*self.radii[index:index + 2], self.heights[index + 1] - start)
            shifted = pose.copy()
            shifted[:3] += axis * start
            value = read_height(camera, segment, shifted, point)
            if np.isfinite(value):
                return start + value
        return np.nan

    def ring(self, camera: Camera, pose: np.ndarray, level: float) -> np.ndarray:
        """Return a projected circle with the central sample on the near side."""
        axis, front, side = basis(pose)
        angle = np.linspace(-np.pi, np.pi, 161)[:, None]
        direction = front * np.cos(angle) + side * np.sin(angle)
        radius = np.interp(level, self.heights, self.radii)
        return camera.project(pose[:3] + axis * level + radius * direction)


def profile(path: Path, key: str) -> Profile:
    """Validate the selected task and ordered physical sections."""
    config = json.loads(path.read_text())
    target = config["targets"][key]
    if config["unit"] != "mm":
        raise ValueError("Expected dimensions in millimetres")
    marks = config["marks"]
    heights = np.array([0, *[mark["height_mm"] for mark in marks], config["height_mm"]])
    diameters = np.array([config["bottom_diameter_mm"], *[mark["diameter_mm"] for mark in marks],
                          config["top_diameter_mm"]])
    if [mark["id"] for mark in marks] != list(range(1, 6)) or not np.all(np.diff(heights) > 0):
        raise ValueError("Expected five ordered marks between base and rim")
    if not np.all(np.diff(diameters) > 0) or target["mark_id"] not in range(1, 6):
        raise ValueError("Invalid tapered profile or target")
    return Profile(heights, diameters / 2, target["mark_id"], target["name"])


def ink_line(image: np.ndarray, seed: tuple[int, int, int]) -> tuple[np.ndarray, int]:
    """Fit a local quadratic to a hand-initialized dark stroke in a fixed ROI.

    Args:
        image: Unmarked 512-square BGR crop.
        seed: Left and right columns and approximate stroke row in that crop.

    Returns:
        Polynomial coefficients in descending order and supported column count.
        Missing observations have NaN coefficients.
    """
    left, right, center = seed
    if not 0 <= left < right <= 512 or right - left < 8 or not 12 <= center < 500:
        raise ValueError("Search window must fit inside the 512-square image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    patch = gray[center - 12:center + 13, left:right]
    contrast = np.minimum(patch[:-8], patch[8:]) - patch[4:-4]
    columns = np.arange(left, right)
    peaks = contrast.argmax(axis=0)
    rows = peaks + center - 8
    accepted = contrast.max(axis=0) > 10
    for _ in range(3):
        if accepted.sum() < len(columns) * 0.4:
            return np.full(3, np.nan), int(accepted.sum())
        fit = np.polyfit(columns[accepted], rows[accepted], 2)
        accepted &= np.abs(np.polyval(fit, columns) - rows) <= 1.8
    if accepted.sum() < len(columns) * 0.4:
        return np.full(3, np.nan), int(accepted.sum())
    return np.polyfit(columns[accepted], rows[accepted], 2), int(accepted.sum())


def source_frames(path: Path, first: int, count: int, camera: Camera) -> Iterator[np.ndarray]:
    """Yield upright square BGR images in the exact original detector crop."""
    stream = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    left, top, width, height = camera.crop
    try:
        for frame in range(first + count):
            if not stream.grab():
                raise ValueError(f"Missing video frame {frame}")
            if frame < first:
                continue
            success, raw = stream.retrieve()
            if not success or raw.shape[:2] != (1536, 1920):
                raise ValueError(f"Bad camera image at {frame}")
            upright = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
            yield cv2.resize(upright[top:top + height, left:left + width], (512, 512))
    finally:
        stream.release()


def load_poses(path: Path, first: int, count: int) -> list[dict]:
    """Select lowest six-point RMS per frame from the earlier four-branch replay."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 4 * count:
        raise ValueError("Expected four hypotheses per frame")
    result = []
    for index in range(count):
        batch = rows[4 * index:4 * index + 4]
        if any(int(row["frame"]) != first + index for row in batch):
            raise ValueError("Frame alignment failed")
        result.append(min(batch, key=lambda row: float(row["rms_px"])))
    return result


def pose_vector(row: dict) -> np.ndarray:
    """Read the bottom center and two axis coordinates from a replay row."""
    return np.array([float(row[key]) for key in ("bottom_x", "bottom_y", "bottom_z", "axis_x", "axis_z")])


def main() -> None:
    """Measure direct and geometric crossings and optionally export a video."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=(1, 7))
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", nargs=3, type=int, required=True)
    parser.add_argument("--confirm", type=int, default=5)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.confirm < 1:
        raise ValueError("Confirmation needs at least one frame")
    cv2.setNumThreads(1)
    key = f"3.{args.task}"
    stem = f"task_{args.task}"
    config = Path(__file__).resolve().parents[2] / "deploy" / "add_milk_v2"
    cup = profile(config / "cup.json", key)
    target = cup.heights[cup.target]
    camera, first, peaks = load_clip(Path(__file__).parent, args.task, config / "left_wrist.json")
    args.output.mkdir(parents=True, exist_ok=True)
    poses = load_poses(args.output / f"{stem}.poses.csv", first, len(peaks))
    rows = []
    streaks = {"ink": 0, "geometry": 0}
    confirmed = dict.fromkeys(streaks)
    frames = source_frames(args.raw, first, len(peaks), camera)
    for index, image in enumerate(frames):
        point = peaks[index, 6, :2]
        pose = pose_vector(poses[index])
        valid = bool(np.all(peaks[index, :, 2] > 0.5))
        level = cup.level(camera, pose, point) if valid else np.nan
        line, support = ink_line(image, tuple(args.seed))
        section = cup.ring(camera, pose, target)[56:105]
        section = section[section[:, 0].argsort()]
        inside = args.seed[0] <= point[0] < args.seed[1]
        projected = np.interp(point[0], *section.T, left=np.nan, right=np.nan)
        observed = np.polyval(line, point[0]) if inside else np.nan
        gap = observed - point[1] if valid else np.nan
        frame = first + index
        for method, difference in (("ink", gap), ("geometry", level - target)):
            streaks[method] = streaks[method] + 1 if difference >= 0 else 0
            if confirmed[method] is None and streaks[method] >= args.confirm:
                confirmed[method] = frame
        rows.append(dict(frame=frame, point_x=point[0], point_y=point[1], height_mm=level,
                         target_mm=target, projected_y=projected, ink_y=observed,
                         support=support, gap_px=gap, valid=valid, reached=confirmed["ink"] is not None,
                         geometry_reached=confirmed["geometry"] is not None,
                         quadratic=line[0], linear=line[1], constant=line[2]))
    destination = args.output / stem
    with destination.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    offsets = np.array([row["projected_y"] - row["ink_y"] for row in rows if row["valid"]])
    summary = dict(task=key, target=cup.target, target_mm=target, confirmed=confirmed,
                   confirmation_frames=args.confirm, search=args.seed, frames=len(rows),
                   comparable=int(np.isfinite(offsets).sum()),
                   projection_minus_ink_median_px=float(np.nanmedian(offsets)),
                   absolute_p95_px=float(np.nanpercentile(abs(offsets), 95)),
                   last15_gap_median_px=float(np.nanmedian([row["gap_px"] for row in rows[-15:]])),
                   last15_height_median_mm=float(np.nanmedian([row["height_mm"] for row in rows[-15:]])))
    destination.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary, flush=True)
    if args.video:
        from mark_video import render

        render(destination, source_frames(args.raw, first, len(peaks), camera),
               camera, cup, rows, poses, summary)


if __name__ == "__main__":
    main()

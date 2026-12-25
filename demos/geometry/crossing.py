"""Replay saved DINOv3 keypoints through the deployment geometry and gate."""

import argparse
import json
from pathlib import Path

from deploy.add_milk_v2.liquid_gate import LiquidGate
from deploy.add_milk_v2.liquid_geometry import RingEstimator
from deploy.add_milk_v2.liquid_image import validate_box
from deploy.add_milk_v2.liquid_profile import load_profile

DEMO = Path(__file__).resolve().parent
CONFIG = DEMO.parents[1] / "deploy" / "add_milk_v2"


def replay(task: int) -> int | None:
    """Return the first frame passing the geometric gate, or None.

    Args:
        task: Recorded demo ID, 1 for coconut milk or 7 for orange juice.

    The clock assumes 30 Hz with zero inference delay. Each frame contains
    seven [x, y, visibility] rows in the rotated 512-square detector crop.
    """
    cup = CONFIG / "cup.json"
    target = json.loads(cup.read_text(encoding="utf-8"))["targets"][f"3.{task}"]
    profile = load_profile(cup, CONFIG / "left_wrist.json", target["mark_id"])
    roi = tuple(target["roi"])
    validate_box(roi)
    estimator = RingEstimator(profile, roi)
    gate = LiquidGate(profile.target_mm, profile.heights_mm[-1])
    series = json.loads((DEMO / f"task_{task}.json").read_text(encoding="utf-8"))
    if series["first"] != target["first"] or len(series["points"]) != target["stop"] - target["first"]:
        raise ValueError(f"Frame range mismatch for task {task}")
    crossing = None
    for frame, points in enumerate(series["points"], start=series["first"]):
        stamp = frame * 1_000_000_000 // 30
        height = estimator.measure(points)
        if gate.observe(points, stamp, stamp, height):
            if crossing is not None:
                raise RuntimeError("A single pour must never trigger twice")
            crossing = frame
    return crossing


def main() -> None:
    """Print observed gate events without opening a network or robot connection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="*", type=int, default=[1, 7])
    for task in parser.parse_args().task:
        if task not in (1, 7):
            parser.error("Choose demo 1 or 7")
        print(f"3.{task}: first geometric crossing = {replay(task)}")


if __name__ == "__main__":
    main()

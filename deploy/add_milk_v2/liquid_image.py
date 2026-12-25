"""Prepare raw S2 left wrist images without the WAM mosaic or lens correction."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def validate_box(roi: Box, width: int = 1536, height: int = 1920) -> None:
    """Require an in-bounds upright pixel box, never silently clip a stale calibration."""
    left, top, span_x, span_y = roi
    if not (0 <= left < left + span_x <= width and 0 <= top < top + span_y <= height):
        raise ValueError(f"ROI {roi} outside upright {width}x{height} image")


def prepare_left(frame: np.ndarray, roi: Box) -> np.ndarray:
    """Return a 512 x 512 RGB uint8 crop of the unrectified clockwise-rotated image.

    Args:
        frame: Unrotated HWC uint8 BGR left wrist image, width:height = 5:4.
        roi: Left, top, width, height in the rotated image's actual pixels.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR left wrist frame")
    height, width = frame.shape[:2]
    if width * 4 != height * 5:
        raise ValueError(f"Expected an unrotated 5:4 left wrist frame, got {width}x{height}")
    validate_box(roi, height, width)
    left, top, span_x, span_y = roi
    source = frame[height - left - span_x : height - left, top : top + span_y]
    upright = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE)
    resized = cv2.resize(upright, (512, 512), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

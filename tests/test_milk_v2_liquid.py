"""Check raw camera geometry and reject unrelated liquid weights without robot hardware."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from deploy.add_milk_v2.liquid_detector import LiquidDetector, prepare_left


@pytest.mark.parametrize("height,width", [(512, 640), (1536, 1920)])
def test_raw_left_matches_replay(height: int, width: int) -> None:
    """Compare an asymmetric ROI against the full rotate-then-crop reference."""
    frame = np.random.default_rng(17).integers(0, 256, (height, width, 3), dtype=np.uint8)
    expected = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)[37:355, 11:309]
    expected = cv2.resize(expected, (512, 512), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(prepare_left(frame, (11, 37, 298, 318)), expected[:, :, ::-1])


@pytest.mark.parametrize("box", [(-1, 0, 100, 100), (0, 0, 0, 5), (0, 0, 513, 5), (0, 639, 1, 2)])
def test_invalid_roi_is_not_clipped(box: tuple[int, int, int, int]) -> None:
    """Prevent a stale or wrong-resolution crop from silently selecting a different region."""
    with pytest.raises(ValueError, match="ROI"):
        prepare_left(np.zeros((512, 640, 3), np.uint8), box)


def test_already_rotated_image_is_rejected() -> None:
    """Do not silently rotate a portrait GUI export twice."""
    with pytest.raises(ValueError, match="unrotated"):
        prepare_left(np.zeros((640, 512, 3), np.uint8), (0, 0, 512, 640))


def test_reject_wrong_stage_weights(tmp_path: Path) -> None:
    """Fail before model construction or deserializing an unverified file."""
    (tmp_path / "dinos_stage2.pt").write_bytes(b"wrong decoder")
    with pytest.raises(ValueError, match="Unexpected liquid checkpoint"):
        LiquidDetector(tmp_path, "cpu")

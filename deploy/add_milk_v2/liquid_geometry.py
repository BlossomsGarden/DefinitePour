"""Measure liquid height from two near-facing rings in the S2 left fisheye image."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .liquid_profile import CupProfile
else:
    from liquid_profile import CupProfile

_ANGLES = np.arange(48) * (2 * np.pi / 48)
_OFFSETS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)
_ZERO = np.zeros(3)
_MAX_RMS_PX = 24.0


def _basis(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the upward cup axis, camera-facing radius and tangent."""
    axis = np.array([pose[3], -1.0, pose[4]])
    axis /= np.linalg.norm(axis)
    front = axis * (axis @ pose[:3]) - pose[:3]
    front /= np.linalg.norm(front)
    return axis, front, np.cross(axis, front)


def _landmarks(projected: np.ndarray) -> np.ndarray:
    """Refine each ring's horizontal extrema parabolically and take sample zero as near."""
    horizontal = projected[..., 0]
    indices = np.stack((horizontal.argmin(1), horizontal.argmax(1)), axis=1)
    rows = np.arange(2)[:, None]
    middle = projected[rows, indices]
    before = projected[rows, indices - 1]
    after = projected[rows, (indices + 1) % len(_ANGLES)]
    slope = (after - before) / 2
    curvature = after + before - 2 * middle
    shift = -slope[..., :1] / curvature[..., :1]
    extrema = middle + shift * (slope + shift * curvature / 2)
    return np.concatenate((extrema, projected[:, :1]), axis=1).reshape(6, 2)


class RingEstimator:
    """Fit cup pose independently per frame and intersect the measured near wall.

    Args:
        profile: Validated wall sections in mm and raw 1920 x 1536 fisheye calibration.
        roi: Left, top, width and height in pixels after clockwise rotation.
    """

    def __init__(self, profile: CupProfile, roi: tuple[int, int, int, int]) -> None:
        self._matrix = np.asarray(profile.matrix, dtype=float)
        self._distortion = np.asarray(profile.distortion, dtype=float)
        self._crop = np.asarray(roi, dtype=float)
        self._heights = np.asarray(profile.heights_mm, dtype=float)
        self._radii = np.asarray(profile.radii_mm, dtype=float)
        self._slopes = np.diff(self._radii) / np.diff(self._heights)
        self._ring_heights = self._heights[[-1, 0], None]
        self._ring_radii = self._radii[[-1, 0], None, None]

    def _rays(self, points: np.ndarray) -> np.ndarray:
        upright = (points + 0.5) * self._crop[2:] / 512 + self._crop[:2] - 0.5
        raw = np.stack((upright[:, 1], 1535 - upright[:, 0]), axis=1)
        normalized = cv2.fisheye.undistortPoints(raw[:, None, :], self._matrix, self._distortion).reshape(-1, 2)
        if not np.isfinite(normalized).all() or np.any(normalized == -1e6):
            raise ValueError("Invalid fisheye inverse projection")
        rays = np.stack((-normalized[:, 1], normalized[:, 0], np.ones(len(points))), axis=1)
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def _residual(self, pose: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        axis, front, side = _basis(pose)
        centers = pose[:3] + self._ring_heights * axis
        radial = _OFFSETS @ np.stack((front, side))
        rings = centers[:, None] + self._ring_radii * radial
        raw = np.stack((rings[..., 1], -rings[..., 0], rings[..., 2]), axis=-1)
        pixels = cv2.fisheye.projectPoints(raw.reshape(-1, 1, 3), _ZERO, _ZERO, self._matrix, self._distortion)[0]
        upright = np.stack((1535 - pixels[..., 1], pixels[..., 0]), axis=-1).reshape(2, -1, 2)
        projected = (upright - self._crop[:2] + 0.5) * 512 / self._crop[2:] - 0.5
        return (_landmarks(projected) - landmarks).ravel()

    def _fit(self, landmarks: np.ndarray, initial: np.ndarray) -> np.ndarray | None:
        best_pose = None
        best_error = _MAX_RMS_PX * np.sqrt(6)
        for tilt in (0.0, -0.6):
            try:
                result = least_squares(
                    self._residual, np.r_[initial, 0.0, tilt], args=(landmarks,), max_nfev=45, ftol=1e-7, x_scale="jac"
                )
                if not result.success or not np.isfinite(result.x).all():
                    continue
                error = np.linalg.norm(result.fun)
                if not np.isfinite(error) or error >= best_error:
                    continue
                axis, front, side = _basis(result.x)
                min_depth = result.x[2] + self._heights * axis[2] - self._radii * np.hypot(front[2], side[2])
                if np.any(min_depth <= 0) or np.linalg.matrix_rank(result.jac) < 5:
                    continue
                best_pose = result.x
                best_error = error
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                continue
        return best_pose

    def _height(self, pose: np.ndarray, ray: np.ndarray) -> float | None:
        """Intersect successive truncated cones from bottom to rim, nearest root first."""
        axis, front, _ = _basis(pose)
        rate = ray @ axis
        origin = pose[:3] @ axis
        radial = ray - rate * axis
        offset = pose[:3] - origin * axis
        for index, slope in enumerate(self._slopes):
            start = self._heights[index]
            base = self._radii[index] - slope * (origin + start)
            roots = np.roots(
                [
                    radial @ radial - (slope * rate) ** 2,
                    -2 * (radial @ offset + slope * rate * base),
                    offset @ offset - base**2,
                ]
            )
            for distance in sorted(roots.real[np.isreal(roots)]):
                height = distance * rate - origin
                if distance <= 0 or not start <= height <= self._heights[index + 1]:
                    continue
                if (distance * ray - pose[:3]) @ front > 0:
                    return float(height)
        return None

    def measure(self, points: list[list[float]]) -> float | None:
        """Estimate the liquid level from a single RPC-validated detection.

        Args:
            points: Seven [x, y, visibility] rows in 512-square crop pixels. Rim and
                base each supply left, right and near points, followed by the liquid.

        Returns:
            Axial height in mm above the base, or None for an unreliable pose
            (including six-point RMS at least 24 px) or a missing near-wall hit.
        """
        try:
            detection = np.asarray(points, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if detection.shape != (7, 3) or not np.isfinite(detection).all():
            return None
        if np.any(detection[:, 2] < 0.5) or np.any(detection[:, 2] > 1):
            return None
        pixels = detection[:, :2]
        if np.any(pixels < 0) or np.any(pixels > 511):
            return None
        center = pixels[[0, 1, 3, 4]].mean(axis=0)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            try:
                direction, left, right, liquid = self._rays(np.stack((center, pixels[0], pixels[1], pixels[6])))
                depth = np.clip(2 * self._radii[-1] / max(np.linalg.norm(left - right), 0.01), 90, 500)
                initial = direction * depth + [0, self._heights[-1] / 2, 0]
                pose = self._fit(pixels[:6], initial)
                return None if pose is None else self._height(pose, liquid)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError, cv2.error):
                return None

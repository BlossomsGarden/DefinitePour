"""Fit an upright tapered cup in rotated fisheye camera coordinates, in mm."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Cup:
    """Nominal radii and height of a straight-sided cup in millimeters."""

    bottom: float
    top: float
    height: float

    def radius(self, height: float) -> float:
        """Return radius at axial height above the bottom."""
        return self.bottom + (self.top - self.bottom) * height / self.height

    def volume(self, height: float) -> float:
        """Return ideal liquid volume in mL for a level surface."""
        radius = self.radius(height)
        return np.pi * height * (self.bottom**2 + self.bottom * radius + radius**2) / 3000


@dataclass
class Camera:
    """Native fisheye intrinsics and upright square crop in sensor pixels."""

    matrix: np.ndarray
    distortion: np.ndarray
    crop: np.ndarray

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """Project upright camera coordinates to the 512-pixel model grid."""
        raw = np.stack((xyz[..., 1], -xyz[..., 0], xyz[..., 2]), axis=-1)
        pixels = cv2.fisheye.projectPoints(
            raw.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.matrix, self.distortion
        )[0].reshape(*xyz.shape[:-1], 2)
        upright = np.stack((1535 - pixels[..., 1], pixels[..., 0]), axis=-1)
        return (upright - self.crop[:2] + 0.5) * 512 / self.crop[2:] - 0.5

    def ray(self, point: np.ndarray) -> np.ndarray:
        """Map a crop pixel to a unit ray in upright camera coordinates."""
        horizontal, vertical = (point + 0.5) * self.crop[2:] / 512 + self.crop[:2] - 0.5
        raw = np.array([[[vertical, 1535 - horizontal]]], dtype=float)
        right, down = cv2.fisheye.undistortPoints(raw, self.matrix, self.distortion).ravel()
        direction = np.array([-down, right, 1.0])
        return direction / np.linalg.norm(direction)


def basis(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit cup axis, near-side radial direction and tangent."""
    axis = np.array([pose[3], -1.0, pose[4]])
    axis /= np.linalg.norm(axis)
    front = axis * np.dot(axis, pose[:3]) - pose[:3]
    front /= np.linalg.norm(front)
    return axis, front, np.cross(axis, front)


ANGLES = np.arange(48) * (2 * np.pi / 48)
OFFSETS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)


def rings(pose: np.ndarray, cup: Cup, heights: np.ndarray) -> np.ndarray:
    """Sample full 3D rings at the requested axial heights."""
    axis, front, side = basis(pose)
    centers = pose[:3] + heights[:, None] * axis
    radial = OFFSETS @ np.stack([front, side])
    return centers[:, None] + cup.radius(heights)[:, None, None] * radial


def silhouettes(pose: np.ndarray, cup: Cup) -> np.ndarray:
    """Sample the two tangent generators before nonlinear lens projection."""
    axis, front, side = basis(pose)
    cosine = cup.radius(-pose[:3] @ axis) / (-front @ pose[:3])
    if abs(cosine) >= 1:
        raise ValueError("Camera lies inside the extended cone")
    lateral = np.sqrt(1 - cosine**2) * side
    directions = cosine * front + np.stack([lateral, -lateral])
    heights = np.linspace(0, cup.height, 32)
    centers = pose[:3] + heights[:, None] * axis
    return centers + directions[:, None] * cup.radius(heights)[:, None]


def _features(projected: np.ndarray, branch: tuple[int, int]) -> np.ndarray:
    indices = np.stack([projected[:, :, 0].argmin(1), projected[:, :, 0].argmax(1)], axis=1)
    rows = np.arange(2)[:, None]
    middle = projected[rows, indices]
    before = projected[rows, indices - 1]
    after = projected[rows, (indices + 1) % len(ANGLES)]
    slope = (after - before) / 2
    curvature = after + before - 2 * middle
    shift = -slope[..., :1] / curvature[..., :1]
    extrema = middle + shift * (slope + shift * curvature / 2)
    fronts = projected[np.arange(2), np.array(branch) * (len(ANGLES) // 2)]
    return np.concatenate((extrema, fronts[:, None]), axis=1).reshape(6, 2)


def fit(camera: Camera, cup: Cup, points: np.ndarray, branch: tuple[int, int],
        tilt: float = 0.0) -> tuple[np.ndarray, float]:
    """Fit six landmarks, returning pose and RMS 2D distance in input pixels."""
    heights = np.array([cup.height, 0.0])
    center = camera.ray(points[[0, 1, 3, 4]].mean(axis=0))
    span = np.linalg.norm(camera.ray(points[0]) - camera.ray(points[1]))
    depth = np.clip(2 * cup.top / max(span, 0.01), 90, 500)
    initial = np.r_[center * depth + [0, cup.height / 2, 0], 0, tilt]

    def residual(pose: np.ndarray) -> np.ndarray:
        projected = camera.project(rings(pose, cup, heights))
        return (_features(projected, branch) - points[:6]).ravel()

    result = least_squares(residual, initial, max_nfev=45, ftol=1e-7, x_scale="jac")
    if not result.success or result.x[2] < 0 or np.min(rings(result.x, cup, heights)[..., 2]) <= 0:
        return result.x, np.inf
    return result.x, np.linalg.norm(result.fun) / np.sqrt(6)


def read_height(camera: Camera, cup: Cup, pose: np.ndarray, point: np.ndarray) -> float:
    """Intersect the liquid ray with the near wall; return NaN outside the cup."""
    axis, front, _ = basis(pose)
    ray = camera.ray(point)
    rate = np.dot(ray, axis)
    origin = np.dot(pose[:3], axis)
    radial = ray - rate * axis
    offset = pose[:3] - origin * axis
    slope = (cup.top - cup.bottom) / cup.height
    base = cup.bottom - slope * origin
    roots = np.roots([radial @ radial - (slope * rate)**2,
                      -2 * (radial @ offset + slope * rate * base),
                      offset @ offset - base**2])
    for distance in sorted(roots.real[np.isreal(roots)]):
        height = distance * rate - origin
        if distance > 0 and 0 <= height <= cup.height and (distance * ray - pose[:3]) @ front > 0:
            return float(height)
    return np.nan

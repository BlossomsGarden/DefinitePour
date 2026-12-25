"""WiTac force normalization and deform tile conversion for S2 samples."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TACTILE_FINGERS = 10
TACTILE_FORCE_DIM = 60
TACTILE_TARE_FRAMES = 10
TACTILE_TARE_MAX_NORM_N = 0.3


def apply_tactile_deadzone(force_10x6: np.ndarray, deadzone_n: float) -> np.ndarray:
    """Suppress free-space wrench noise using the reference force gate."""
    if deadzone_n <= 0.0:
        return force_10x6
    force_norm = np.linalg.norm(force_10x6[..., :3], axis=-1, keepdims=True)
    gate = np.clip((force_norm - float(deadzone_n)) / max(float(deadzone_n), 1e-6), 0.0, 1.0)
    return force_10x6 * gate.astype(np.float32)


def scale_asinh_by_q99(values: np.ndarray, stats: dict, *, asinh_scale: float = 1.0) -> np.ndarray:
    """Normalize a 60-D force stream with explicit quantile statistics."""
    transformed = np.arcsinh(np.asarray(values, dtype=np.float32) / float(asinh_scale))
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    denominator = np.maximum(np.maximum(np.abs(q01), np.abs(q99)), 0.05)
    return np.clip(transformed / denominator, -5.0, 5.0).astype(np.float32)


def split_tactile_deform_tiles(frame_rgb: np.ndarray, tile_size: int) -> torch.Tensor:
    """Split a stitched 2x5 tactile frame into ten grayscale tiles."""
    frame = np.asarray(frame_rgb, dtype=np.uint8)
    gray = frame[..., 0] if frame.ndim == 3 else frame
    if gray.ndim != 2 or gray.shape[0] % 2 or gray.shape[1] % 5:
        raise ValueError(f"Expected 2x5 tactile_deform image, got {frame.shape}")
    tile_height, tile_width = gray.shape[0] // 2, gray.shape[1] // 5
    tiles = gray.reshape(2, tile_height, 5, tile_width).transpose(0, 2, 1, 3)
    result = torch.from_numpy(np.ascontiguousarray(tiles.reshape(TACTILE_FINGERS, 1, tile_height, tile_width)))
    if (tile_height, tile_width) != (tile_size, tile_size):
        result = F.interpolate(result.float(), size=(tile_size, tile_size), mode="bilinear", align_corners=False)
        result = result.round().clamp(0, 255).to(torch.uint8)
    return result

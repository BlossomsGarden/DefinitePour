"""Training-parity WiTac tactile & force preprocessing for S2-Sharpa deployment and evaluation.

Mirrors ``S2SharpaDataset._build_tactile_force_payloads``, ``_build_tactile_deform_payloads``,
and ``_build_tactile_witac_context`` bit-for-bit:
  - 60-D 6-axis fingertip wrench history ``(H=16, 10, 12)`` with initial unloaded resting
    tare (first <=10 frames, ``||F_xyz|| < 0.3N``), left-padding with tared frame 0,
    ``0.1N`` smooth deadzone, first-order ``ΔF``, and ``asinh / max(|q01|, |q99|, 0.05)``
    normalization from ``<ckpt_dir>/tactile_stats.npy``.
  - 2x5 stitched ``tactile_deform`` image/JPEG/tiles -> ``(10, 1, 240, 240)`` ``uint8`` tiles.
  - Current-frame dual wrist RGB images (before L-shape resize) -> ``(2, 3, 224, 224)`` ``uint8``.
  - Current-frame 44-D Sharpa W1 hand joint angles ``state[7:29] || state[36:58]`` (float32 rad).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from openwam.dataloader.s2_witac import (
    TACTILE_FINGERS,
    TACTILE_FORCE_DIM,
    TACTILE_TARE_FRAMES,
    TACTILE_TARE_MAX_NORM_N,
    apply_tactile_deadzone,
    scale_asinh_by_q99,
    split_tactile_deform_tiles,
)
from openwam.deploy.s2_sharpa.contract import L_HAND_SLICE, R_HAND_SLICE, STATE_DIM


def compute_resting_tare_bias(
    head_frames_60d: np.ndarray,
    *,
    n_frames: int = TACTILE_TARE_FRAMES,
    max_init_force_n: float = TACTILE_TARE_MAX_NORM_N,
) -> np.ndarray:
    """Compute ``(1, 60)`` per-finger resting bias from the first ``<= n_frames`` samples."""
    arr = np.asarray(head_frames_60d, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != TACTILE_FORCE_DIM or len(arr) == 0:
        raise ValueError(f"Expected (N, {TACTILE_FORCE_DIM}) tactile head array, got {arr.shape}")
    head = arr[: min(len(arr), max(1, int(n_frames)))].reshape(-1, TACTILE_FINGERS, 6)
    f_norm = np.linalg.norm(head[..., :3], axis=-1)
    resting = f_norm.max(axis=0) < float(max_init_force_n)
    return np.where(resting[:, None], head.mean(axis=0), 0.0).reshape(1, TACTILE_FORCE_DIM).astype(np.float32)


def extract_s2_hand_joints_44d(state_58: np.ndarray) -> torch.Tensor:
    """Extract raw 44-D bimanual Sharpa W1 hand joint angles (radians) for URDF FK."""
    st = np.asarray(state_58, dtype=np.float32).reshape(-1)
    if st.shape[0] < STATE_DIM or not np.isfinite(st[:STATE_DIM]).all():
        raise ValueError(f"Expected finite (>=58,) state for hand FK, got shape {st.shape}")
    hand_q = np.concatenate([st[L_HAND_SLICE], st[R_HAND_SLICE]], axis=0).astype(np.float32)
    return torch.from_numpy(hand_q)


def encode_wrist_rgb_pair(
    left_wrist: Image.Image | np.ndarray,
    right_wrist: Image.Image | np.ndarray,
    *,
    wrist_image_size: int = 224,
) -> torch.Tensor:
    """Convert raw left/right wrist RGB images to ``(2, 3, S, S)`` uint8 matching dataloader resize."""
    S = int(wrist_image_size)
    out = torch.zeros((2, 3, S, S), dtype=torch.uint8)
    for slot, img in enumerate((left_wrist, right_wrist)):
        arr = np.array(img, dtype=np.uint8, copy=True)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB wrist image for slot {slot}, got shape {arr.shape}")
        t = torch.from_numpy(arr).permute(2, 0, 1)
        if t.shape[1:] != (S, S):
            t = (
                F.interpolate(t.unsqueeze(0).float(), size=(S, S), mode="bilinear", align_corners=False)
                .squeeze(0)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        out[slot] = t
    return out


def decode_tactile_deform_input(
    raw_deform: Any,
    *,
    tile_size: int = 240,
) -> torch.Tensor:
    """Convert JPEG/PNG bytes, PIL image, 2x5 stitched array, or pre-split tiles to ``(10, 1, S, S)`` uint8."""
    S = int(tile_size)
    if isinstance(raw_deform, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(raw_deform, dtype=np.uint8)
        decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ValueError("Failed to decode tactile_deform image bytes")
        if decoded.ndim == 3 and decoded.shape[2] == 3:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        elif decoded.ndim == 3 and decoded.shape[2] == 4:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
        return split_tactile_deform_tiles(decoded, S)

    if isinstance(raw_deform, Image.Image):
        return split_tactile_deform_tiles(np.asarray(raw_deform, dtype=np.uint8), S)

    if isinstance(raw_deform, torch.Tensor):
        t = raw_deform.detach().cpu()
        if t.ndim == 4 and t.shape[:2] == (TACTILE_FINGERS, 1):
            if t.shape[2:] != (S, S):
                t = F.interpolate(t.float(), size=(S, S), mode="bilinear", align_corners=False).round()
            return t.clamp(0, 255).to(torch.uint8).contiguous()
        arr = t.numpy()
    else:
        arr = np.asarray(raw_deform)

    if arr.ndim == 4 and arr.shape[:2] == (TACTILE_FINGERS, 1):
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if t.shape[2:] != (S, S):
            t = F.interpolate(t.float(), size=(S, S), mode="bilinear", align_corners=False).round()
        return t.clamp(0, 255).to(torch.uint8)

    if arr.ndim in (2, 3):
        return split_tactile_deform_tiles(np.asarray(arr, dtype=np.uint8), S)

    raise ValueError(
        f"Unsupported tactile_deform shape {arr.shape}: expected 2x5 image (H, W[, C]) or ({TACTILE_FINGERS}, 1, S, S)"
    )


class S2TactilePreprocessor:
    """Stateful observation-time WiTac tactile preprocessor for S2-Sharpa inference.

    Supports both:
      1. WebSocket serving with raw ``(60,)`` samples or a chronological
         ``(K, 60)`` window. The server resets segment history on prompt or
         generation changes and preserves physical tare until ``reset()``.
      2. Offline episode evaluation: ``preprocess_episode_step(...)`` slices
         the exact 30Hz episode array ``[max(0, t0 - H) .. t0]`` with episode-head tare
         so evaluated tactile tensors match ``S2SharpaDataset`` bit-for-bit.
    """

    def __init__(
        self,
        *,
        enable_force: bool = True,
        enable_deform: bool = True,
        tactile_stats: Mapping[str, Any] | None = None,
        force_history_frames: int = 16,
        force_deadzone_n: float = 0.1,
        force_asinh_scale: float = 1.0,
        force_tare_episode_start: bool = True,
        deform_tile_size: int = 240,
        wrist_image_size: int = 224,
    ) -> None:
        self.enable_force = bool(enable_force)
        self.enable_deform = bool(enable_deform)
        self.force_history_frames = int(force_history_frames)
        if self.force_history_frames != 16:
            raise ValueError(f"WiTac requires force_history_frames=16, got {force_history_frames}")
        self.force_deadzone_n = float(force_deadzone_n)
        if not np.isfinite(self.force_deadzone_n) or self.force_deadzone_n < 0:
            raise ValueError(f"force_deadzone_n must be finite and >= 0, got {force_deadzone_n}")
        self.force_asinh_scale = float(force_asinh_scale)
        if not np.isfinite(self.force_asinh_scale) or self.force_asinh_scale <= 0:
            raise ValueError(f"force_asinh_scale must be > 0, got {force_asinh_scale}")
        self.force_tare_episode_start = bool(force_tare_episode_start)
        self.deform_tile_size = int(deform_tile_size)
        self.wrist_image_size = int(wrist_image_size)
        if self.deform_tile_size != 240 or self.wrist_image_size != 224:
            raise ValueError("WiTac requires deform_tile_size=240 and wrist_image_size=224")

        stats_dict = dict(tactile_stats) if isinstance(tactile_stats, Mapping) else None
        self.force_stats = stats_dict.get("tactile_force_asinh") if stats_dict else None
        self.delta_stats = stats_dict.get("tactile_delta_force_asinh") if stats_dict else None
        if self.enable_force:
            for key, stats in (("tactile_force_asinh", self.force_stats), ("tactile_delta_force_asinh", self.delta_stats)):
                if not isinstance(stats, Mapping) or stats.get("representation") != key:
                    raise ValueError(f"checkpoint tactile_stats.npy missing compatible {key}")
                for quantile in ("q01", "q99"):
                    values = np.asarray(stats.get(quantile), dtype=np.float32)
                    if values.shape != (TACTILE_FORCE_DIM,) or not np.isfinite(values).all():
                        raise ValueError(f"{key}.{quantile} must be finite ({TACTILE_FORCE_DIM},)")
            if (stats_dict.get("asinh_scale") != self.force_asinh_scale or
                    bool(stats_dict.get("tare")) != self.force_tare_episode_start):
                raise ValueError("checkpoint tactile asinh_scale/tare differs from dataloader settings")

        self._tare_samples: list[np.ndarray] = []
        self._tare_bias = np.zeros((1, TACTILE_FORCE_DIM), dtype=np.float32)
        self._first_raw_frame: np.ndarray | None = None
        self._raw_history: list[np.ndarray] = []

    @property
    def enabled(self) -> bool:
        return self.enable_force or self.enable_deform

    @classmethod
    def from_model(
        cls, training_cfg: Any, architecture: Any, ckpt_dir: str | Path,
    ) -> "S2TactilePreprocessor | None":
        """Build WiTac preprocessing from the loaded model and checkpoint statistics."""
        tactile_encoder = getattr(architecture, "tactile_encoder", None)
        if tactile_encoder is None:
            return None

        enable_force = getattr(tactile_encoder, "force_encoder", None) is not None
        enable_deform = getattr(tactile_encoder, "deform_encoder", None) is not None
        if not enable_force and not enable_deform:
            return None

        force_history_frames = 16
        force_deadzone_n = 0.1
        force_asinh_scale = 1.0
        force_tare_episode_start = True
        deform_tile_size = 240
        wrist_image_size = int(getattr(getattr(tactile_encoder, "wrist_encoder", None), "image_size", 224))

        if training_cfg is not None:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(training_cfg):
                force_history_frames = int(
                    OmegaConf.select(training_cfg, "dataloader.force_history_frames", default=force_history_frames)
                )
                force_deadzone_n = float(
                    OmegaConf.select(training_cfg, "dataloader.force_deadzone_n", default=force_deadzone_n)
                )
                force_asinh_scale = float(
                    OmegaConf.select(training_cfg, "dataloader.force_asinh_scale", default=force_asinh_scale)
                )
                force_tare_episode_start = bool(
                    OmegaConf.select(
                        training_cfg, "dataloader.force_tare_episode_start", default=force_tare_episode_start
                    )
                )
                deform_tile_size = int(
                    OmegaConf.select(training_cfg, "dataloader.deform_tile_size", default=deform_tile_size)
                )
                wrist_image_size = int(
                    OmegaConf.select(training_cfg, "dataloader.wrist_image_size", default=wrist_image_size)
                )

        tactile_stats = None
        if enable_force:
            stats_path = Path(ckpt_dir) / "tactile_stats.npy"
            if not stats_path.is_file():
                raise FileNotFoundError(f"WiTac checkpoint requires {stats_path}")
            tactile_stats = np.load(stats_path, allow_pickle=True).item()
            if not isinstance(tactile_stats, dict):
                raise ValueError(f"{stats_path} must contain a dict")

        return cls(
            enable_force=enable_force,
            enable_deform=enable_deform,
            tactile_stats=tactile_stats,
            force_history_frames=force_history_frames,
            force_deadzone_n=force_deadzone_n,
            force_asinh_scale=force_asinh_scale,
            force_tare_episode_start=force_tare_episode_start,
            deform_tile_size=deform_tile_size,
            wrist_image_size=wrist_image_size,
        )

    def reset(self) -> None:
        """Start a new physical demonstration and clear tare and force history."""
        self._tare_samples.clear()
        self._tare_bias = np.zeros((1, TACTILE_FORCE_DIM), dtype=np.float32)
        self.reset_force_history()

    def reset_force_history(self) -> None:
        """Start a new prompt segment while preserving the physical tare bias."""
        self._first_raw_frame = None
        self._raw_history.clear()

    def _normalize_clean_window(self, hist_plus1_clean: np.ndarray) -> torch.Tensor:
        """Convert ``(H + 1, 60)`` tared physical force frames into ``(H, 10, 12)`` normalized tensor."""
        H = self.force_history_frames
        if hist_plus1_clean.shape != (H + 1, TACTILE_FORCE_DIM):
            raise ValueError(
                f"Expected ({H + 1}, {TACTILE_FORCE_DIM}) clean force window, got {hist_plus1_clean.shape}"
            )
        hist_gated = apply_tactile_deadzone(
            hist_plus1_clean.reshape(H + 1, TACTILE_FINGERS, 6),
            self.force_deadzone_n,
        ).reshape(H + 1, TACTILE_FORCE_DIM)
        f_cur = hist_gated[1:]
        df_cur = hist_gated[1:] - hist_gated[:-1]
        f_norm = scale_asinh_by_q99(f_cur, self.force_stats, asinh_scale=self.force_asinh_scale)
        df_norm = scale_asinh_by_q99(df_cur, self.delta_stats, asinh_scale=self.force_asinh_scale)
        packed = np.concatenate(
            [f_norm.reshape(H, TACTILE_FINGERS, 6), df_norm.reshape(H, TACTILE_FINGERS, 6)],
            axis=-1,
        ).astype(np.float32)
        return torch.from_numpy(packed)

    def _update_tare_with_raw_frames(self, new_frames_2d: np.ndarray) -> None:
        if not self.force_tare_episode_start:
            return
        needed = TACTILE_TARE_FRAMES - len(self._tare_samples)
        if needed <= 0:
            return
        for row in new_frames_2d[:needed]:
            self._tare_samples.append(row.copy())
        if self._tare_samples:
            self._tare_bias = compute_resting_tare_bias(np.stack(self._tare_samples, axis=0))

    def encode_force_input(self, raw_force: Any) -> torch.Tensor:
        """Encode raw Newton wrench samples or an ordered window of at most 17 frames."""
        H = self.force_history_frames
        arr = (
            raw_force.detach().cpu().numpy().astype(np.float32)
            if isinstance(raw_force, torch.Tensor)
            else np.asarray(raw_force, dtype=np.float32)
        )
        if not np.isfinite(arr).all():
            raise ValueError("tactile_force contains NaN or Inf")

        # Normalize raw physical shapes to 2-D (K, 60)
        if arr.ndim == 1 and arr.shape == (TACTILE_FORCE_DIM,):
            frames_2d = arr.reshape(1, TACTILE_FORCE_DIM)
        elif arr.ndim == 2 and arr.shape[1] == TACTILE_FORCE_DIM and 1 <= len(arr) <= H + 1:
            frames_2d = arr
        else:
            raise ValueError(f"tactile_force expected (60,) or (K, 60), 1 <= K <= {H + 1}; got {arr.shape}")

        is_window = len(frames_2d) > 1
        if not self._raw_history:
            new_frames = frames_2d
        elif is_window:
            overlap = 0
            previous = np.stack(self._raw_history, axis=0)
            for count in range(min(len(previous), len(frames_2d)), 0, -1):
                if np.array_equal(previous[-count:], frames_2d[:count]):
                    overlap = count
                    break
            new_frames = frames_2d[overlap:]
        else:
            new_frames = frames_2d
        if self._first_raw_frame is None:
            self._first_raw_frame = frames_2d[0:1].copy()
        self._update_tare_with_raw_frames(new_frames)
        if is_window:
            self._raw_history = [row.copy() for row in frames_2d]
        else:
            self._raw_history.extend(row.copy() for row in new_frames)
            self._raw_history = self._raw_history[-(H + 1) :]
        window_raw = np.stack(self._raw_history, axis=0)

        clean = window_raw - self._tare_bias
        pad_left = (H + 1) - len(clean)
        if pad_left > 0:
            first_clean = (
                (self._first_raw_frame - self._tare_bias)
                if self._first_raw_frame is not None
                else clean[0:1]
            )
            clean = np.concatenate([np.repeat(first_clean, pad_left, axis=0), clean], axis=0)
        return self._normalize_clean_window(clean)

    def preprocess_request(
        self,
        request: Mapping[str, Any],
        *,
        state_58: np.ndarray,
        raw_left_wrist: Image.Image | np.ndarray,
        raw_right_wrist: Image.Image | np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """Extract optional tactile conditions from an S2-Sharpa inference request.

        The server owns reset decisions and validates required wire modalities first.
        """
        if not self.enabled:
            return {}

        raw_force = request.get("tactile_force")
        if raw_force is None:
            raw_force = request.get("observation.tactile")

        raw_deform = request.get("tactile_deform")
        if raw_deform is None:
            imgs = request.get("images")
            if isinstance(imgs, Mapping):
                raw_deform = imgs.get("tactile_deform")
                if raw_deform is None:
                    raw_deform = imgs.get("observation.images.tactile_deform")

        out: dict[str, torch.Tensor] = {}
        if self.enable_force and raw_force is not None:
            out["tactile_force"] = self.encode_force_input(raw_force)
            raw_f_mask = request.get("tactile_force_mask")
            if raw_f_mask is None:
                out["tactile_force_mask"] = torch.ones((TACTILE_FINGERS,), dtype=torch.bool)
            else:
                m = torch.as_tensor(raw_f_mask, dtype=torch.bool).reshape(-1)
                if m.shape != (TACTILE_FINGERS,):
                    raise ValueError(f"tactile_force_mask expected ({TACTILE_FINGERS},), got {tuple(m.shape)}")
                out["tactile_force_mask"] = m

        if self.enable_deform and raw_deform is not None:
            out["tactile_deform"] = decode_tactile_deform_input(raw_deform, tile_size=self.deform_tile_size)
            raw_d_mask = request.get("tactile_deform_mask")
            if raw_d_mask is None:
                out["tactile_deform_mask"] = torch.ones((TACTILE_FINGERS,), dtype=torch.bool)
            else:
                m = torch.as_tensor(raw_d_mask, dtype=torch.bool).reshape(-1)
                if m.shape != (TACTILE_FINGERS,):
                    raise ValueError(f"tactile_deform_mask expected ({TACTILE_FINGERS},), got {tuple(m.shape)}")
                out["tactile_deform_mask"] = m

        if out:
            out["tactile_wrist_images"] = encode_wrist_rgb_pair(
                raw_left_wrist,
                raw_right_wrist,
                wrist_image_size=self.wrist_image_size,
            )
            out["tactile_hand_joints"] = extract_s2_hand_joints_44d(state_58)
        return out

    def preprocess_episode_step(
        self,
        *,
        t0: int,
        state_58: np.ndarray,
        raw_left_wrist: Image.Image | np.ndarray,
        raw_right_wrist: Image.Image | np.ndarray,
        episode_tactile_60d: np.ndarray | None = None,
        deform_frame: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Build exact training-parity tactile tensors at episode step ``t0`` for offline evaluation."""
        if not self.enabled:
            return {}

        out: dict[str, torch.Tensor] = {}
        if self.enable_force and episode_tactile_60d is not None:
            ep_tac = np.asarray(episode_tactile_60d, dtype=np.float32)
            if ep_tac.ndim != 2 or ep_tac.shape[1] != TACTILE_FORCE_DIM or not (0 <= t0 < len(ep_tac)):
                raise ValueError(f"Invalid episode_tactile_60d shape {ep_tac.shape} for t0={t0}")
            bias = (
                compute_resting_tare_bias(ep_tac[: min(len(ep_tac), TACTILE_TARE_FRAMES)])
                if self.force_tare_episode_start
                else np.zeros((1, TACTILE_FORCE_DIM), dtype=np.float32)
            )
            H = self.force_history_frames
            hist_start = max(0, int(t0) - H)
            clean_slice = ep_tac[hist_start : int(t0) + 1] - bias
            pad_left = (H + 1) - len(clean_slice)
            if pad_left > 0:
                first_clean = ep_tac[0:1] - bias
                clean_slice = np.concatenate([np.repeat(first_clean, pad_left, axis=0), clean_slice], axis=0)
            out["tactile_force"] = self._normalize_clean_window(clean_slice)
            out["tactile_force_mask"] = torch.ones((TACTILE_FINGERS,), dtype=torch.bool)

        if self.enable_deform and deform_frame is not None:
            out["tactile_deform"] = decode_tactile_deform_input(deform_frame, tile_size=self.deform_tile_size)
            out["tactile_deform_mask"] = torch.ones((TACTILE_FINGERS,), dtype=torch.bool)

        if out:
            out["tactile_wrist_images"] = encode_wrist_rgb_pair(
                raw_left_wrist,
                raw_right_wrist,
                wrist_image_size=self.wrist_image_size,
            )
            out["tactile_hand_joints"] = extract_s2_hand_joints_44d(state_58)
        return out


__all__ = [
    "S2TactilePreprocessor",
    "compute_resting_tare_bias",
    "decode_tactile_deform_input",
    "encode_wrist_rgb_pair",
    "extract_s2_hand_joints_44d",
]

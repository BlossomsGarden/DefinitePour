"""Pure wire contract and 58-D action/prefix math for S2-Sharpa deployment.

Implements the WebSocket + MessagePack wire protocol while bridging
OpenWAM's ``s2_joint_delta`` representation (step-local arm deltas + absolute
22-DoF Sharpa W1 hand targets) to the 58-D absolute joint-target contract
consumed by the S2-Sharpa robot client.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL = "s2-sharpa58-openwam-v1"
ACTION_SPACE = "s2_sharpa58_absolute_joint_radians"
DEFAULT_PROMPT = "s2 sharpa collect"
DEFAULT_PORT = 8031

CAMERA_NAMES: tuple[str, ...] = (
    "cam_fisheye_frontleft",
    "cam_left_wrist_up",
    "cam_right_wrist_up",
)
CAMERA_NAMES_V4_CAM_HIGH: tuple[str, ...] = (
    "cam_fisheye_frontleft",
    "cam_high",
    "cam_left_wrist_up",
    "cam_right_wrist_up",
)
CAMERA_NAMES_V5: tuple[str, ...] = (
    "cam_high",
    "cam_left_wrist_up",
    "cam_right_wrist_up",
)
CANVAS_IMAGE_KEY = "__canvas_rgb__"
TACTILE_DEFORM_IMAGE_KEYS = ("tactile_deform", "observation.images.tactile_deform")
VALID_CAMERA_NAME_TUPLES: tuple[tuple[str, ...], ...] = (
    CAMERA_NAMES,
    CAMERA_NAMES_V4_CAM_HIGH,
    CAMERA_NAMES_V5,
)
IMAGE_SHAPE: tuple[int, int] = (512, 640)  # (height, width)
CAM_HIGH_IMAGE_SHAPE: tuple[int, int] = (480, 640)  # (height, width)

STATE_DIM = 58
ACTION_DIM = 58
DECOUPLED_ACTION_DIM = 72
DEFAULT_ACTION_HORIZON = 32

L_ARM_SLICE = slice(0, 7)
L_HAND_SLICE = slice(7, 29)
R_ARM_SLICE = slice(29, 36)
R_HAND_SLICE = slice(36, 58)
L_FORCE_SLICE = slice(58, 65)
R_FORCE_SLICE = slice(65, 72)
COLLECT_ARM_STIFFNESS: tuple[float, ...] = (3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0)


def finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Validate that ``value`` converts to a finite float32 array with exact shape."""
    result = np.asarray(value, dtype=np.float32)
    if result.shape != tuple(shape) or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected finite {tuple(shape)}, got {result.shape}")
    return result


def validate_int(value: Any, low: int, high: int, name: str) -> int:
    """Validate an exact integer within ``[low, high]`` (rejecting booleans)."""
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}: expected integer in [{low}, {high}], got {value!r}")
    return value


@dataclass(frozen=True)
class S2SharpaServerConfig:
    """Configuration for the S2-Sharpa WebSocket + MessagePack OpenWAM server."""

    ckpt_dir: Path | str
    ckpt_name: str | None = None
    deploy_config: Path | str | None = None
    device: str = "cuda:0"

    # Wire contract (pushed as metadata on connect and validated on every request)
    protocol: str = PROTOCOL
    prompt: str = DEFAULT_PROMPT
    allowed_prompts: tuple[str, ...] | None = None
    allow_any_prompt: bool = False
    camera_names: tuple[str, ...] = CAMERA_NAMES
    image_shape: tuple[int, int] = IMAGE_SHAPE
    cam_high_image_shape: tuple[int, int] = CAM_HIGH_IMAGE_SHAPE
    state_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    action_horizon: int = DEFAULT_ACTION_HORIZON
    action_space: str = ACTION_SPACE

    # TTRTC / OpenWAM inference-time RTC settings
    enable_ttrtc: bool = False
    max_delay: int = 0
    rtc_weight: float = 1.0
    # TaskStatusHead completion/progress prediction: None = auto-detect from checkpoint
    enable_task_status: bool | None = None
    # Optional in-place checkpoint hot-swap across compatible checkpoints
    allow_hot_swap: bool = False
    hot_swap_root: str | Path | None = None

    # Network and payload limits
    host: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    min_image_bytes: int = 64
    max_image_bytes: int = 2_000_000
    tactile_force_enabled: bool = False
    tactile_deform_enabled: bool = False
    force_history_frames: int = 16
    deform_tile_size: int = 240

    # OpenWAM inference optimizations (production defaults: compile + dit_cache ON)
    denoise_steps: int = 10
    compile_enabled: bool = True
    dit_cache_enabled: bool = True
    decode_video: bool = False
    prompt_embed_cache_enabled: bool = True

    # Decoupled impedance synthesis (only active for s2_chunk_decoupled)
    arm_stiffness: tuple[float, ...] = COLLECT_ARM_STIFFNESS
    force_scale: float = 1.0
    # Inference-time state+effort modality guidance (1.0=default, 0.0=drop state+effort token, <1.0=weaken state reliance)
    state_guidance_scale: float = 1.0

    # Startup warmup (runs before listening on WS so torch.compile finishes up front)
    warmup_delays: tuple[int, ...] | None = None
    warmup_seed: int | None = 0
    warmup_only: bool = False

    def resolved_warmup_delays(self) -> tuple[int, ...]:
        if self.warmup_delays is not None:
            return tuple(self.warmup_delays)
        if self.enable_ttrtc and self.max_delay > 0:
            sample_delay = min(8, self.max_delay)
            return (0, sample_delay)
        return (0,)

    def expected_image_shape(self, cam_name: str) -> tuple[int, int]:
        """Return expected raw ``(H, W)`` for ``cam_name`` on the wire."""
        if cam_name == "cam_high":
            return self.cam_high_image_shape
        return self.image_shape

    def camera_shapes_dict(self) -> dict[str, list[int]]:
        """Serialize per-camera expected ``[H, W]`` map for metadata handshake."""
        return {cam: list(self.expected_image_shape(cam)) for cam in self.camera_names}

    def resolved_allowed_prompts(self) -> tuple[str, ...]:
        """Return all explicitly configured prompts (primary prompt first when single)."""
        if self.allowed_prompts is not None:
            return tuple(self.allowed_prompts)
        return (self.prompt,)

    def is_prompt_allowed(self, prompt: Any) -> bool:
        """Return whether ``prompt`` satisfies this server's prompt policy."""
        if not isinstance(prompt, str):
            return False
        if self.allow_any_prompt:
            return bool(prompt.strip()) or prompt == self.prompt
        if self.allowed_prompts is not None:
            return prompt in self.allowed_prompts
        return prompt == self.prompt

    def validate(self) -> "S2SharpaServerConfig":
        if not self.protocol or not isinstance(self.protocol, str):
            raise ValueError("protocol must be a non-empty string")
        if not isinstance(self.prompt, str):
            raise ValueError("prompt must be a string")
        if type(self.allow_any_prompt) is not bool:
            raise ValueError("allow_any_prompt must be a bool")
        if self.allowed_prompts is not None:
            if (
                not isinstance(self.allowed_prompts, tuple)
                or not self.allowed_prompts
                or any(not isinstance(p, str) or (not p.strip() and p != self.prompt) for p in self.allowed_prompts)
            ):
                raise ValueError(
                    f"allowed_prompts must be a non-empty tuple of non-empty strings, got {self.allowed_prompts!r}"
                )
            if self.prompt not in self.allowed_prompts:
                raise ValueError(
                    f"primary prompt {self.prompt!r} must be included in allowed_prompts={self.allowed_prompts!r}"
                )
        if tuple(self.camera_names) not in VALID_CAMERA_NAME_TUPLES:
            raise ValueError(
                f"camera_names must be one of {VALID_CAMERA_NAME_TUPLES}, got {self.camera_names!r}"
            )
        if (
            len(self.image_shape) != 2
            or any(type(v) is not int or v <= 0 for v in self.image_shape)
        ):
            raise ValueError(f"image_shape must be (H, W) positive ints, got {self.image_shape!r}")
        if (
            len(self.cam_high_image_shape) != 2
            or any(type(v) is not int or v <= 0 for v in self.cam_high_image_shape)
        ):
            raise ValueError(
                f"cam_high_image_shape must be (H, W) positive ints, got {self.cam_high_image_shape!r}"
            )
        if self.state_dim != STATE_DIM or self.action_dim != ACTION_DIM:
            raise ValueError(f"S2-Sharpa server requires 58D state/action, got {self.state_dim}/{self.action_dim}")
        if type(self.action_horizon) is not int or self.action_horizon <= 0:
            raise ValueError(f"action_horizon must be a positive int, got {self.action_horizon!r}")
        if type(self.enable_ttrtc) is not bool:
            raise ValueError("enable_ttrtc must be a bool")
        if self.enable_task_status not in (None, True, False):
            raise ValueError(f"enable_task_status must be None, True, or False, got {self.enable_task_status!r}")
        if type(self.allow_hot_swap) is not bool:
            raise ValueError("allow_hot_swap must be a bool")
        if type(self.max_delay) is not int or self.max_delay < 0:
            raise ValueError(f"max_delay must be a non-negative int, got {self.max_delay!r}")
        if self.enable_ttrtc:
            if not 1 <= self.max_delay < self.action_horizon:
                raise ValueError(
                    f"when enable_ttrtc=True, max_delay must be in [1, {self.action_horizon}), got {self.max_delay}"
                )
        else:
            if self.max_delay != 0:
                raise ValueError(f"when enable_ttrtc=False, max_delay must be 0, got {self.max_delay}")
        if not np.isfinite(self.rtc_weight) or self.rtc_weight <= 0:
            raise ValueError(f"rtc_weight must be finite and positive, got {self.rtc_weight!r}")
        if type(self.denoise_steps) is not int or self.denoise_steps <= 0:
            raise ValueError(f"denoise_steps must be a positive int, got {self.denoise_steps!r}")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError(f"port must be in 1..65535, got {self.port!r}")
        if type(self.tactile_force_enabled) is not bool or type(self.tactile_deform_enabled) is not bool:
            raise ValueError("tactile modality flags must be bool")
        if self.tactile_force_enabled and self.force_history_frames != 16:
            raise ValueError("WiTac requires force_history_frames=16")
        if self.tactile_deform_enabled and self.deform_tile_size != 240:
            raise ValueError("WiTac requires deform_tile_size=240")
        if len(self.arm_stiffness) != 7 or any(not np.isfinite(k) or k <= 0 for k in self.arm_stiffness):
            raise ValueError(f"arm_stiffness must contain 7 positive finite values, got {self.arm_stiffness!r}")
        if not np.isfinite(self.force_scale) or self.force_scale < 0:
            raise ValueError(f"force_scale must be finite and >= 0, got {self.force_scale!r}")
        if isinstance(self.state_guidance_scale, bool) or not np.isfinite(self.state_guidance_scale) or self.state_guidance_scale < 0:
            raise ValueError(f"state_guidance_scale must be finite and >= 0, got {self.state_guidance_scale!r}")
        for delay in self.resolved_warmup_delays():
            validate_int(delay, 0, self.max_delay, "warmup_delay")
        return self


def validate_request(
    request: Any,
    config: S2SharpaServerConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate one MessagePack inference request against ``config``.

    Returns:
        ``(state, previous_prefix, delay)`` where ``state`` has shape ``(58,)``
        and ``previous_prefix`` has shape ``(delay, 58)``.
    """
    if not isinstance(request, dict):
        raise ValueError("request must be a mapping")
    if request.get("protocol") != config.protocol or not config.is_prompt_allowed(request.get("prompt")):
        expected_prompts = (
            "<any non-empty prompt>"
            if config.allow_any_prompt
            else (config.resolved_allowed_prompts() if config.allowed_prompts is not None else config.prompt)
        )
        raise ValueError(
            f"protocol/prompt mismatch: expected ({config.protocol!r}, {expected_prompts!r}), "
            f"got ({request.get('protocol')!r}, {request.get('prompt')!r})"
        )
    for name in ("request_id", "generation", "start_step"):
        validate_int(request.get(name), 0, 2**53, name)

    delay = validate_int(request.get("inference_delay"), 0, config.max_delay, "inference_delay")
    state = finite_array(request.get("state"), (config.state_dim,), "state")
    if delay:
        previous = finite_array(request.get("prefix", []), (delay, config.action_dim), "prefix")
    else:
        if request.get("prefix") not in (None, []):
            raise ValueError("zero-delay request must have an empty prefix")
        previous = np.empty((0, config.action_dim), dtype=np.float32)

    images = request.get("images")
    if not isinstance(images, dict):
        raise ValueError(
            f"request images must be a dict containing {list(config.camera_names)} or [{CANVAS_IMAGE_KEY!r}], "
            f"got {type(images).__name__}"
        )
    image_keys = set(images)
    tactile_image_keys = image_keys.intersection(TACTILE_DEFORM_IMAGE_KEYS)
    if len(tactile_image_keys) > 1 or (tactile_image_keys and request.get("tactile_deform") is not None):
        raise ValueError("tactile_deform must have exactly one source")
    image_keys -= tactile_image_keys
    if image_keys == {CANVAS_IMAGE_KEY}:
        if config.tactile_force_enabled or config.tactile_deform_enabled:
            raise ValueError("WiTac requires raw wrist cameras; canvas JPEG is unsupported")
        expected_keys: tuple[str, ...] = (CANVAS_IMAGE_KEY,)
    elif image_keys == set(config.camera_names):
        expected_keys = config.camera_names
    else:
        raise ValueError(
            f"request must contain exactly the configured camera keys {list(config.camera_names)} "
            f"or [{CANVAS_IMAGE_KEY!r}], got {sorted(images.keys())}"
        )
    for key in expected_keys:
        data = images[key]
        if not isinstance(data, (bytes, bytearray)) or not (
            config.min_image_bytes <= len(data) <= config.max_image_bytes
        ):
            raise ValueError(
                f"invalid JPEG payload for {key}: expected bytes of length in "
                f"[{config.min_image_bytes}, {config.max_image_bytes}]"
            )
    raw_force = request.get("tactile_force")
    legacy_force = request.get("observation.tactile")
    if raw_force is not None and legacy_force is not None:
        raise ValueError("tactile_force must have exactly one source")
    raw_force = raw_force if raw_force is not None else legacy_force
    if config.tactile_force_enabled and raw_force is None:
        raise ValueError("tactile_force is required by this checkpoint")
    if raw_force is not None:
        if not config.tactile_force_enabled:
            raise ValueError("checkpoint does not enable tactile_force")
        try:
            force = np.asarray(raw_force, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("tactile_force must contain numeric values") from exc
        valid_force_shape = force.shape == (60,) or (
            force.ndim == 2 and 1 <= force.shape[0] <= config.force_history_frames + 1 and force.shape[1] == 60
        )
        if not valid_force_shape or not np.isfinite(force).all():
            raise ValueError("tactile_force must be finite (60,) or (K, 60), 1 <= K <= 17")
    deform_sources = [request.get("tactile_deform"), *(images.get(key) for key in TACTILE_DEFORM_IMAGE_KEYS)]
    raw_deform = next((value for value in deform_sources if value is not None), None)
    if config.tactile_deform_enabled and raw_deform is None:
        raise ValueError("tactile_deform is required by this checkpoint")
    if raw_deform is not None:
        if not config.tactile_deform_enabled:
            raise ValueError("checkpoint does not enable tactile_deform")
        if not isinstance(raw_deform, (bytes, bytearray)) or not (
            config.min_image_bytes <= len(raw_deform) <= config.max_image_bytes
        ):
            raise ValueError("tactile_deform must be bounded encoded image bytes")
    for key in ("tactile_force_mask", "tactile_deform_mask"):
        raw_mask = request.get(key)
        if raw_mask is not None and (
            (key == "tactile_force_mask" and raw_force is None)
            or (key == "tactile_deform_mask" and raw_deform is None)
        ):
            raise ValueError(f"{key} requires its corresponding tactile payload")
        if raw_mask is not None and (
            not isinstance(raw_mask, (list, tuple))
            or len(raw_mask) != 10
            or any(type(value) is not bool for value in raw_mask)
        ):
            raise ValueError(f"{key} must contain exactly 10 booleans")
    if request.get("reset_tactile") is not None and type(request["reset_tactile"]) is not bool:
        raise ValueError("reset_tactile must be bool")
    if (config.tactile_force_enabled or config.tactile_deform_enabled) and request.get("reset_tactile") is True and delay:
        raise ValueError("reset_tactile requires inference_delay=0")
    req_stiff = request.get("arm_stiffness")
    if req_stiff is not None:
        if not isinstance(req_stiff, (list, tuple)) or len(req_stiff) != 7 or any(
            isinstance(x, bool) or not np.isfinite(float(x)) or float(x) <= 0 for x in req_stiff
        ):
            raise ValueError(f"arm_stiffness must contain 7 positive finite values, got {req_stiff!r}")
    req_fscale = request.get("force_scale")
    if req_fscale is not None:
        if isinstance(req_fscale, bool) or not np.isfinite(float(req_fscale)) or float(req_fscale) < 0:
            raise ValueError(f"force_scale must be finite and >= 0, got {req_fscale!r}")
    req_sgs = request.get("state_guidance_scale")
    if req_sgs is not None:
        if isinstance(req_sgs, bool) or not np.isfinite(float(req_sgs)) or float(req_sgs) < 0:
            raise ValueError(f"state_guidance_scale must be finite and >= 0, got {req_sgs!r}")
    for step_key in ("history_steps", "effort_history_steps"):
        steps_val = request.get(step_key)
        if steps_val is not None:
            if not isinstance(steps_val, (list, tuple)) or any(
                validate_int(s, 0, 2**53, step_key) < 0 for s in steps_val
            ):
                raise ValueError(f"{step_key} must be a list of non-negative integers")
    return state, previous, delay


VALID_S2_ACTION_MODES: tuple[str, ...] = (
    "s2_joint_delta",
    "s2_chunk_delta",
    "s2_chunk_decoupled",
    "s2_joint_abs",
)


def s2_decoupled_to_absolute(
    chunk_72: np.ndarray,
    anchor_state_58: np.ndarray,
    *,
    collect_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    deploy_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    force_scale: float = 1.0,
) -> np.ndarray:
    """Synthesize 58-D absolute joint commands from 72-D decoupled geometric+force chunks."""
    chunk = np.asarray(chunk_72, dtype=np.float32)
    anchor = np.asarray(anchor_state_58, dtype=np.float32).reshape(-1)
    if chunk.ndim != 2 or chunk.shape[1] != DECOUPLED_ACTION_DIM:
        raise ValueError(f"Expected chunk shape (H, {DECOUPLED_ACTION_DIM}), got {chunk.shape}")
    if anchor.shape != (STATE_DIM,):
        raise ValueError(f"Expected anchor state shape ({STATE_DIM},), got {anchor.shape}")
    scale = float(force_scale) * (
        np.asarray(collect_stiffness, dtype=np.float64) / np.asarray(deploy_stiffness, dtype=np.float64)
    )
    out = chunk[:, :STATE_DIM].copy()
    out[:, L_ARM_SLICE] = (
        anchor[L_ARM_SLICE][None, :].astype(np.float64)
        + chunk[:, L_ARM_SLICE].astype(np.float64)
        + scale[None, :] * chunk[:, L_FORCE_SLICE].astype(np.float64)
    ).astype(np.float32)
    out[:, R_ARM_SLICE] = (
        anchor[R_ARM_SLICE][None, :].astype(np.float64)
        + chunk[:, R_ARM_SLICE].astype(np.float64)
        + scale[None, :] * chunk[:, R_FORCE_SLICE].astype(np.float64)
    ).astype(np.float32)
    return out


def s2_joint_delta_to_absolute(
    chunk_in: np.ndarray,
    anchor_state_58: np.ndarray,
    *,
    action_mode: str = "s2_joint_delta",
    deploy_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    force_scale: float = 1.0,
) -> np.ndarray:
    """Convert OpenWAM S2 action chunk ``(H, 58|72)`` to 58-D absolute joint commands."""
    chunk = np.asarray(chunk_in, dtype=np.float32)
    anchor = np.asarray(anchor_state_58, dtype=np.float32).reshape(-1)
    if action_mode == "s2_chunk_decoupled":
        return s2_decoupled_to_absolute(
            chunk, anchor, deploy_stiffness=deploy_stiffness, force_scale=force_scale
        )
    if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM:
        raise ValueError(f"Expected chunk shape (H, {STATE_DIM}), got {chunk.shape}")
    if anchor.shape != (STATE_DIM,):
        raise ValueError(f"Expected anchor state shape ({STATE_DIM},), got {anchor.shape}")

    out = chunk.copy()
    if action_mode == "s2_joint_abs":
        return out
    if action_mode == "s2_chunk_delta":
        out[:, L_ARM_SLICE] = (anchor[L_ARM_SLICE][None, :].astype(np.float64) + chunk[:, L_ARM_SLICE].astype(np.float64)).astype(np.float32)
        out[:, R_ARM_SLICE] = (anchor[R_ARM_SLICE][None, :].astype(np.float64) + chunk[:, R_ARM_SLICE].astype(np.float64)).astype(np.float32)
        return out
    if action_mode == "s2_joint_delta":
        out[:, L_ARM_SLICE] = anchor[L_ARM_SLICE] + np.cumsum(chunk[:, L_ARM_SLICE], axis=0, dtype=np.float64).astype(
            np.float32
        )
        out[:, R_ARM_SLICE] = anchor[R_ARM_SLICE] + np.cumsum(chunk[:, R_ARM_SLICE], axis=0, dtype=np.float64).astype(
            np.float32
        )
        return out
    raise ValueError(f"Unsupported action_mode={action_mode!r}; expected one of {VALID_S2_ACTION_MODES}")


def s2_absolute_to_joint_delta(
    abs_chunk_58: np.ndarray,
    anchor_state_58: np.ndarray,
    *,
    action_mode: str = "s2_joint_delta",
    prev_raw_force_14: np.ndarray | None = None,
    collect_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    deploy_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    force_scale: float = 1.0,
) -> np.ndarray:
    """Exact inverse of :func:`s2_joint_delta_to_absolute` for RTC prefix encoding."""
    abs_chunk = np.asarray(abs_chunk_58, dtype=np.float32)
    anchor = np.asarray(anchor_state_58, dtype=np.float32).reshape(-1)
    if abs_chunk.ndim != 2 or abs_chunk.shape[1] != STATE_DIM:
        raise ValueError(f"Expected abs_chunk shape (P, {STATE_DIM}), got {abs_chunk.shape}")
    if anchor.shape != (STATE_DIM,):
        raise ValueError(f"Expected anchor state shape ({STATE_DIM},), got {anchor.shape}")

    if action_mode == "s2_chunk_decoupled":
        out = np.zeros((len(abs_chunk), DECOUPLED_ACTION_DIM), dtype=np.float32)
        if len(abs_chunk) > 0:
            out[:, :STATE_DIM] = abs_chunk
            if prev_raw_force_14 is not None:
                force = np.asarray(prev_raw_force_14, dtype=np.float32)
                if force.shape != (len(abs_chunk), 14):
                    raise ValueError(
                        f"Expected prev_raw_force_14 shape ({len(abs_chunk)}, 14), got {force.shape}"
                    )
                scale = float(force_scale) * (
                    np.asarray(collect_stiffness, dtype=np.float64)
                    / np.asarray(deploy_stiffness, dtype=np.float64)
                )
                l_force = force[:, 0:7].astype(np.float64)
                r_force = force[:, 7:14].astype(np.float64)
                out[:, L_ARM_SLICE] = (
                    abs_chunk[:, L_ARM_SLICE].astype(np.float64)
                    - anchor[L_ARM_SLICE][None, :].astype(np.float64)
                    - scale[None, :] * l_force
                ).astype(np.float32)
                out[:, R_ARM_SLICE] = (
                    abs_chunk[:, R_ARM_SLICE].astype(np.float64)
                    - anchor[R_ARM_SLICE][None, :].astype(np.float64)
                    - scale[None, :] * r_force
                ).astype(np.float32)
                out[:, L_FORCE_SLICE] = force[:, 0:7]
                out[:, R_FORCE_SLICE] = force[:, 7:14]
            else:
                for sl in (L_ARM_SLICE, R_ARM_SLICE):
                    out[:, sl] = (
                        abs_chunk[:, sl].astype(np.float64) - anchor[sl][None, :].astype(np.float64)
                    ).astype(np.float32)
        return out

    out = abs_chunk.copy()
    if len(abs_chunk) == 0 or action_mode == "s2_joint_abs":
        return out
    if action_mode == "s2_chunk_delta":
        for sl in (L_ARM_SLICE, R_ARM_SLICE):
            out[:, sl] = (abs_chunk[:, sl].astype(np.float64) - anchor[sl][None, :].astype(np.float64)).astype(np.float32)
        return out
    if action_mode == "s2_joint_delta":
        for sl in (L_ARM_SLICE, R_ARM_SLICE):
            prev = np.vstack([anchor[sl][None, :], abs_chunk[:-1, sl]])
            out[:, sl] = (abs_chunk[:, sl].astype(np.float64) - prev.astype(np.float64)).astype(np.float32)
        return out
    raise ValueError(f"Unsupported action_mode={action_mode!r}; expected one of {VALID_S2_ACTION_MODES}")


def _normalize_raw_action_with_action_stats(inner_normalizer: Any, raw_action: np.ndarray) -> np.ndarray:
    """Normalize a raw-space action array using the normalizer's ACTION statistics.

    Note: ``Normalizer.normalize()`` uses ``normalize_stats`` (which is the
    sibling ``s2_joint_delta_state`` block for proprio). For RTC action prefixes
    we need the exact inverse of ``Normalizer.unnormalize()``, which uses
    ``inner_normalizer.stats`` (the ``s2_joint_delta`` action block).
    """
    if inner_normalizer is None:
        return np.asarray(raw_action, dtype=np.float32)

    from openwam.dataloader.transforms.normalize import Normalizer

    action_only = Normalizer(
        mode=inner_normalizer.mode,
        stats=inner_normalizer.stats,
        binary_threshold=inner_normalizer.binary_threshold,
        eps=inner_normalizer.eps,
    )
    return np.asarray(action_only.normalize(np.asarray(raw_action, dtype=np.float32)), dtype=np.float32)


def encode_action_prefix_for_rtc(
    normalizer: Any,
    abs_prefix_58: np.ndarray,
    anchor_state_58: np.ndarray,
    *,
    action_mode: str = "s2_joint_delta",
    prev_raw_force_14: np.ndarray | None = None,
    collect_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    deploy_stiffness: tuple[float, ...] | np.ndarray = COLLECT_ARM_STIFFNESS,
    force_scale: float = 1.0,
) -> np.ndarray:
    """Encode an absolute ``(P, 58)`` client prefix into OpenWAM model-space latents."""
    raw_delta = s2_absolute_to_joint_delta(
        abs_prefix_58,
        anchor_state_58,
        action_mode=action_mode,
        prev_raw_force_14=prev_raw_force_14,
        collect_stiffness=collect_stiffness,
        deploy_stiffness=deploy_stiffness,
        force_scale=force_scale,
    )
    if normalizer is None:
        return raw_delta

    # _UnifyAwareNormalizer wraps an inner Normalizer + action scatter map.
    if hasattr(normalizer, "_action_dst_index") and hasattr(normalizer, "_unify_dim"):
        normed = _normalize_raw_action_with_action_stats(normalizer._inner, raw_delta)
        unified, _mask = normalizer._map_to_unify(
            normed,
            normalizer._action_dst_index,
            normalizer._unify_dim,
        )
        return np.asarray(unified, dtype=np.float32)

    return _normalize_raw_action_with_action_stats(normalizer, raw_delta)

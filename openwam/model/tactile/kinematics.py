"""Batched pure-PyTorch URDF forward kinematics for Sharpa Wave 10 fingertips."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from torch import Tensor, nn

FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# Native 22-joint order per hand in SharpaDex / S2-Sharpa observation.state.
HAND_JOINT_SUFFIXES: tuple[str, ...] = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)

NUM_HAND_JOINTS_PER_HAND = len(HAND_JOINT_SUFFIXES)  # 22
NUM_HAND_JOINTS_TOTAL = 2 * NUM_HAND_JOINTS_PER_HAND  # 44
NUM_FINGERS = 10
DEFAULT_URDF_PATH = "assets/urdf/robot.urdf"


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    """Convert URDF fixed-axis XYZ (roll, pitch, yaw) to a 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _origin_to_se3(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> Tensor:
    mat = torch.eye(4, dtype=torch.float32)
    rot = _rpy_to_matrix(*rpy)
    mat[:3, :3] = torch.tensor(rot, dtype=torch.float32)
    mat[:3, 3] = torch.tensor(xyz, dtype=torch.float32)
    return mat


def _rodrigues_se3(axis: Tensor, angle: Tensor) -> Tensor:
    """Batch Rodrigues formula returning ``(..., 4, 4)`` SE(3) rotation matrices.

    Args:
        axis: Unit rotation axis ``(..., 3)``.
        angle: Rotation angle in radians ``(...)``.
    """
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    one_minus_cos = 1.0 - cos_a

    ux, uy, uz = axis[..., 0], axis[..., 1], axis[..., 2]
    r00 = cos_a + ux * ux * one_minus_cos
    r01 = ux * uy * one_minus_cos - uz * sin_a
    r02 = ux * uz * one_minus_cos + uy * sin_a
    r10 = uy * ux * one_minus_cos + uz * sin_a
    r11 = cos_a + uy * uy * one_minus_cos
    r12 = uy * uz * one_minus_cos - ux * sin_a
    r20 = uz * ux * one_minus_cos - uy * sin_a
    r21 = uz * uy * one_minus_cos + ux * sin_a
    r22 = cos_a + uz * uz * one_minus_cos

    zeros = torch.zeros_like(angle)
    ones = torch.ones_like(angle)
    row0 = torch.stack([r00, r01, r02, zeros], dim=-1)
    row1 = torch.stack([r10, r11, r12, zeros], dim=-1)
    row2 = torch.stack([r20, r21, r22, zeros], dim=-1)
    row3 = torch.stack([zeros, zeros, zeros, ones], dim=-1)
    return torch.stack([row0, row1, row2, row3], dim=-2)


def _resolve_urdf_path(urdf_path: str | Path) -> Path:
    path = Path(urdf_path).expanduser()
    if path.is_file():
        return path
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"URDF file not found: {urdf_path}")


class SharpaHandFK(nn.Module):
    """Pure-PyTorch batched FK from ``*_hand_base_link`` to all 10 ``*_fingertip`` links.

    Parses the URDF once at construction and stores compact chain tensors as module
    buffers so checkpoints are self-contained and require no external URDF library.
    Returns 9-D poses per finger: 3-D position ``xyz`` + 6-D continuous rotation
    (first two columns of the 3x3 rotation matrix).
    """

    POSE_DIM = 9

    def __init__(self, urdf_path: str | Path = DEFAULT_URDF_PATH):
        super().__init__()
        path = _resolve_urdf_path(urdf_path)
        root = ET.parse(path).getroot()

        joint_name_to_idx: dict[str, int] = {}
        for side_offset, side in ((0, "left"), (NUM_HAND_JOINTS_PER_HAND, "right")):
            for local_idx, suffix in enumerate(HAND_JOINT_SUFFIXES):
                joint_name_to_idx[f"{side}_{suffix}"] = side_offset + local_idx

        by_child: dict[str, tuple[str, str, str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {}
        for j in root.findall("joint"):
            jname = j.attrib["name"]
            jtype = j.attrib["type"]
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            orig_el = j.find("origin")
            xyz = tuple(float(v) for v in orig_el.attrib.get("xyz", "0 0 0").split()) if orig_el is not None else (0.0, 0.0, 0.0)
            rpy = tuple(float(v) for v in orig_el.attrib.get("rpy", "0 0 0").split()) if orig_el is not None else (0.0, 0.0, 0.0)
            axis_el = j.find("axis")
            axis = tuple(float(v) for v in axis_el.attrib.get("xyz", "1 0 0").split()) if axis_el is not None else (1.0, 0.0, 0.0)
            by_child[child] = (jname, jtype, parent, xyz, rpy, axis)

        chains: list[list[tuple[Tensor, int, Tensor]]] = []
        for side in ("left", "right"):
            base_link = f"{side}_hand_base_link"
            for finger in FINGER_ORDER:
                tip_link = f"{side}_{finger}_fingertip"
                steps: list[tuple[Tensor, int, Tensor]] = []
                cur = tip_link
                while cur != base_link:
                    if cur not in by_child:
                        raise ValueError(f"Broken URDF kinematic chain from {base_link} to {tip_link} at {cur}")
                    jname, jtype, parent, xyz, rpy, axis = by_child[cur]
                    origin_mat = _origin_to_se3(xyz, rpy)
                    if jtype in ("revolute", "continuous"):
                        if jname not in joint_name_to_idx:
                            raise ValueError(f"Unexpected revolute joint {jname!r} in chain {tip_link}")
                        j_idx = joint_name_to_idx[jname]
                        axis_vec = torch.tensor(axis, dtype=torch.float32)
                        axis_norm = axis_vec.norm().clamp(min=1e-8)
                        axis_vec = axis_vec / axis_norm
                    elif jtype == "fixed":
                        j_idx = -1
                        axis_vec = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
                    else:
                        raise ValueError(f"Unsupported URDF joint type {jtype!r} for {jname!r}")
                    steps.append((origin_mat, j_idx, axis_vec))
                    cur = parent
                steps.reverse()
                chains.append(steps)

        max_steps = max(len(c) for c in chains)
        chain_origins = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(NUM_FINGERS, max_steps, 1, 1)
        chain_axes = torch.zeros((NUM_FINGERS, max_steps, 3), dtype=torch.float32)
        chain_axes[..., 0] = 1.0
        chain_joint_idx = torch.full((NUM_FINGERS, max_steps), -1, dtype=torch.long)

        for f_idx, steps in enumerate(chains):
            for s_idx, (origin_mat, j_idx, axis_vec) in enumerate(steps):
                chain_origins[f_idx, s_idx] = origin_mat
                chain_joint_idx[f_idx, s_idx] = j_idx
                chain_axes[f_idx, s_idx] = axis_vec

        self.max_steps = max_steps
        self.register_buffer("chain_origins", chain_origins)
        self.register_buffer("chain_axes", chain_axes)
        self.register_buffer("chain_joint_idx", chain_joint_idx)

    def _apply(self, fn, recurse=True):
        """Move kinematic buffers across devices while keeping SE(3) constants in float32."""
        orig_origins = self.chain_origins
        orig_axes = self.chain_axes
        module = super()._apply(fn, recurse=recurse)
        if self.chain_origins.dtype != torch.float32:
            self.chain_origins = orig_origins.to(device=self.chain_origins.device, dtype=torch.float32)
        if self.chain_axes.dtype != torch.float32:
            self.chain_axes = orig_axes.to(device=self.chain_axes.device, dtype=torch.float32)
        return module

    def forward(self, hand_joints: Tensor) -> Tensor:
        """Compute wrist-relative fingertip poses ``(B, 10, 9)`` from ``(B, 44)`` radians."""
        if hand_joints.ndim == 1:
            hand_joints = hand_joints.unsqueeze(0)
        if hand_joints.ndim != 2 or hand_joints.shape[1] != NUM_HAND_JOINTS_TOTAL:
            raise ValueError(
                f"Expected hand_joints shape (B, {NUM_HAND_JOINTS_TOTAL}), got {tuple(hand_joints.shape)}"
            )
        B = hand_joints.shape[0]
        device = self.chain_origins.device
        q = hand_joints.to(device=device, dtype=torch.float32)
        # Pad index 44 with 0.0 so fixed joints (clamped index) rotate by 0 rad.
        q_padded = torch.cat([q, torch.zeros((B, 1), device=device, dtype=torch.float32)], dim=1)

        T = torch.eye(4, device=device, dtype=torch.float32).view(1, 1, 4, 4).expand(B, NUM_FINGERS, 4, 4).clone()
        for step in range(self.max_steps):
            origin = self.chain_origins[:, step].unsqueeze(0)  # (1, 10, 4, 4)
            T = torch.matmul(T, origin)
            idx = self.chain_joint_idx[:, step]  # (10,)
            safe_idx = torch.where(idx >= 0, idx, torch.full_like(idx, NUM_HAND_JOINTS_TOTAL))
            angles = q_padded[:, safe_idx]  # (B, 10)
            axes = self.chain_axes[:, step].unsqueeze(0).expand(B, -1, -1)  # (B, 10, 3)
            rot = _rodrigues_se3(axes, angles)  # (B, 10, 4, 4)
            T = torch.matmul(T, rot)

        xyz = T[..., :3, 3]  # (B, 10, 3)
        rot_col0 = T[..., :3, 0]  # (B, 10, 3)
        rot_col1 = T[..., :3, 1]  # (B, 10, 3)
        return torch.cat([xyz, rot_col0, rot_col1], dim=-1)


class FourierPoseEncoder(nn.Module):
    """Multi-frequency sin/cos Fourier encoding for wrist-relative fingertip poses."""

    def __init__(self, in_dim: int = SharpaHandFK.POSE_DIM, num_bands: int = 6):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_bands = int(num_bands)
        freqs = (2.0 ** torch.arange(self.num_bands, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        return self.in_dim * (1 + 2 * self.num_bands)

    def forward(self, poses: Tensor) -> Tensor:
        """Encode ``(B, 10, in_dim)`` poses into ``(B, 10, out_dim)`` features."""
        x = poses.float()
        scaled = x.unsqueeze(-1) * self.freqs.to(device=x.device, dtype=torch.float32)  # (B, 10, D, K)
        sin_feat = torch.sin(scaled).flatten(-2)
        cos_feat = torch.cos(scaled).flatten(-2)
        return torch.cat([x, sin_feat, cos_feat], dim=-1).to(dtype=poses.dtype)

"""Shared 1D-CNN temporal encoder for 10-finger 6-axis force/torque histories."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ForceHistoryEncoder(nn.Module):
    """Encode ``(B, H, 10, 12)`` force + delta-force history into ``(B, 10, out_dim)`` features."""

    def __init__(
        self,
        *,
        in_channels: int = 12,
        num_fingers: int = 10,
        hidden_dim: int = 256,
        out_dim: int = 512,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_fingers = int(num_fingers)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)

        c1 = max(64, self.hidden_dim // 4)
        c2 = max(128, self.hidden_dim // 2)
        self.temporal_net = nn.Sequential(
            nn.Conv1d(self.in_channels, c1, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(c2, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(self.hidden_dim * 2, self.out_dim)
        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(
        self,
        tactile_force: Tensor,
        tactile_force_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(features, valid_mask)`` with shapes ``(B, F, out_dim)`` and ``(B, F)``."""
        if tactile_force.ndim != 4 or tactile_force.shape[2:] != (self.num_fingers, self.in_channels):
            raise ValueError(
                f"Expected tactile_force shape (B, H, {self.num_fingers}, {self.in_channels}), "
                f"got {tuple(tactile_force.shape)}"
            )
        B, H, F_cnt, C = tactile_force.shape
        param_dtype = self.out_proj.weight.dtype
        device = self.out_proj.weight.device

        if tactile_force_mask is None:
            valid = torch.ones((B, F_cnt), dtype=torch.bool, device=device)
        else:
            valid = tactile_force_mask.to(device=device, dtype=torch.bool)
            if valid.shape != (B, F_cnt):
                raise ValueError(f"Expected tactile_force_mask shape {(B, F_cnt)}, got {tuple(valid.shape)}")

        x = tactile_force.to(device=device, dtype=param_dtype)
        # Zero masked inputs before Conv1d so masked samples contribute zero weight gradient.
        x = x * valid[:, None, :, None].to(dtype=param_dtype)
        x_flat = x.permute(0, 2, 3, 1).contiguous().view(B * F_cnt, C, H)
        feat_seq = self.temporal_net(x_flat)  # (B*F, hidden_dim, H)
        pooled = feat_seq.mean(dim=-1)
        latest = feat_seq[:, :, -1]
        combined = torch.cat([pooled, latest], dim=-1)  # (B*F, 2 * hidden_dim)
        feats = self.out_norm(self.out_proj(combined)).view(B, F_cnt, self.out_dim)
        feats = feats * valid.unsqueeze(-1).to(dtype=param_dtype)
        return feats, valid

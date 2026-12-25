"""Official SharpaWave DeformEncoder wrapper for 10-finger 240x240 tactile deformation tiles."""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from safetensors import safe_open
from torch import Tensor, nn

DEFORM_INPUT_SIZE = 240
DEFORM_FEATURE_DIM = 512
_ENCODER_PREFIX = "deform_encoder."
_ENCODER_TENSOR_COUNT = 139


class SharpaWaveDeformEncoder(nn.Module):
    """Encode ``(B, 10, 1, 240, 240)`` scalar deformation tiles into ``(B, 10, 512)`` features.

    Matches the official ``sharpa-robotics/sharpawave-deform-encoder`` architecture
    (2x stride-2 Conv2d stem + ``convnextv2_pico``) and expects raw ``[0, 255]`` float
    pixel scale matching the published SafeTensors checkpoint.
    """

    INPUT_SIZE = DEFORM_INPUT_SIZE
    OUT_DIM = DEFORM_FEATURE_DIM

    def __init__(
        self,
        *,
        num_fingers: int = 10,
        pretrained_weights_path: str | None = None,
        freeze: bool = False,
        bn_eval: bool = True,
        sparse_nonempty_tiles: bool = True,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.num_fingers = int(num_fingers)
        self.freeze = bool(freeze)
        self.bn_eval = bool(bn_eval)
        self.sparse_nonempty_tiles = bool(sparse_nonempty_tiles)

        self.downsample_layer = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        backbone = timm.create_model("convnextv2_pico", pretrained=False)
        stem = backbone.stem
        old_conv = stem[0]
        stem[0] = nn.Conv2d(
            64,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        self.convnext_encoder = nn.Sequential(stem, *backbone.stages)

        if load_pretrained and pretrained_weights_path:
            self._load_official_weights(pretrained_weights_path)

        if self.freeze:
            self.requires_grad_(False)
            self.eval()
        elif self.bn_eval:
            self._set_bn_eval()

    def _load_official_weights(self, checkpoint_path: str | Path) -> None:
        path = Path(checkpoint_path).expanduser()
        if path.is_dir():
            path = path / "sharpawave_deform_autoencoder.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"SharpaWaveDeformEncoder checkpoint not found: {path}")
        if path.suffix != ".safetensors":
            raise ValueError(f"Expected .safetensors checkpoint, got: {path}")

        with safe_open(path, framework="pt", device="cpu") as ckpt:
            keys = [k for k in ckpt.keys() if k.startswith(_ENCODER_PREFIX)]
            if len(keys) != _ENCODER_TENSOR_COUNT:
                raise RuntimeError(
                    f"Expected {_ENCODER_TENSOR_COUNT} '{_ENCODER_PREFIX}*' tensors in {path}, found {len(keys)}"
                )
            state_dict = {k.removeprefix(_ENCODER_PREFIX): ckpt.get_tensor(k) for k in keys}

        self.load_state_dict(state_dict, strict=True)

    def _set_bn_eval(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def train(self, mode: bool = True):
        super().train(False if self.freeze else mode)
        if not self.freeze and self.bn_eval:
            self._set_bn_eval()
        return self

    def _encode_batch(self, x: Tensor) -> Tensor:
        feat = self.convnext_encoder(self.downsample_layer(x))  # (K, 512, 1, 1)
        return feat.flatten(1)  # (K, 512)

    def forward(
        self,
        tactile_deform: Tensor,
        tactile_deform_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(features, active_mask)`` with shapes ``(B, F, 512)`` and ``(B, F)``."""
        if tactile_deform.ndim != 5 or tactile_deform.shape[1:3] != (self.num_fingers, 1):
            raise ValueError(
                f"Expected tactile_deform shape (B, {self.num_fingers}, 1, H, W), got {tuple(tactile_deform.shape)}"
            )
        B, F_cnt, _, H, W = tactile_deform.shape
        if (H, W) != (self.INPUT_SIZE, self.INPUT_SIZE):
            raise ValueError(
                f"SharpaWaveDeformEncoder requires {self.INPUT_SIZE}x{self.INPUT_SIZE} tiles, got {(H, W)}"
            )

        param = next(self.parameters())
        param_dtype = param.dtype
        device = param.device

        if tactile_deform_mask is None:
            valid = torch.ones((B, F_cnt), dtype=torch.bool, device=device)
        else:
            valid = tactile_deform_mask.to(device=device, dtype=torch.bool)
            if valid.shape != (B, F_cnt):
                raise ValueError(f"Expected tactile_deform_mask shape {(B, F_cnt)}, got {tuple(valid.shape)}")

        raw = tactile_deform.to(device=device)
        if raw.dtype == torch.uint8:
            nonempty = (raw.amax(dim=(2, 3, 4)) > 0) & valid
        else:
            nonempty = (raw.abs().amax(dim=(2, 3, 4)) > 0) & valid

        # Preserve official [0, 255] float scale matching sharpawave-deform-encoder.
        x = raw.to(dtype=param_dtype) * nonempty[:, :, None, None, None].to(dtype=param_dtype)
        N = B * F_cnt
        x_flat = x.view(N, 1, H, W)
        nonempty_flat = nonempty.view(N)

        if self.freeze:
            with torch.no_grad():
                if self.sparse_nonempty_tiles:
                    idx = torch.nonzero(nonempty_flat, as_tuple=False).squeeze(-1)
                    feat_flat = torch.zeros((N, self.OUT_DIM), device=device, dtype=param_dtype)
                    if idx.numel() > 0:
                        feat_flat.index_copy_(0, idx, self._encode_batch(x_flat.index_select(0, idx)))
                else:
                    feat_flat = self._encode_batch(x_flat)
        elif self.sparse_nonempty_tiles:
            run_mask = nonempty_flat.clone()
            # Keep index 0 in the forward/backward graph so DDP/ZeRO-2 sees every parameter.
            run_mask[0] = True
            idx = torch.nonzero(run_mask, as_tuple=False).squeeze(-1)
            feat_sub = self._encode_batch(x_flat.index_select(0, idx))
            feat_flat = feat_sub.new_zeros((N, self.OUT_DIM))
            feat_flat.index_copy_(0, idx, feat_sub)
        else:
            feat_flat = self._encode_batch(x_flat)

        # Gate pure-black non-contact tiles to exact 0.
        feat_flat = feat_flat * nonempty_flat.unsqueeze(-1).to(dtype=feat_flat.dtype)
        return feat_flat.view(B, F_cnt, self.OUT_DIM), valid

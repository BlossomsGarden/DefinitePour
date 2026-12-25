"""Read-only DINOv3 S/16 liquid inference for the unrectified S2 left wrist.

Run this file on one unrotated image to check the camera convention and the
two local weight files. It never opens a robot connection or issues actions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .liquid_image import prepare_left
    from .liquid_weights import DECODER_SHA256, ENCODER_SHA256
else:
    from liquid_image import prepare_left
    from liquid_weights import DECODER_SHA256, ENCODER_SHA256

POINT_NAMES = ("top_left", "top_right", "top_front", "bottom_left", "bottom_right", "bottom_front", "fluid_level")


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, inputs, 3, padding=1, groups=inputs, bias=False),
        nn.Conv2d(inputs, outputs, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class _Decoder(nn.Module):
    """Match the trained four-tap U-Net, including its independent visibility head."""

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.ModuleList(
            nn.Sequential(nn.Conv2d(384, width, 1, bias=False), nn.BatchNorm2d(width), nn.SiLU())
            for width in (32, 48, 96, 128)
        )
        self.up = nn.ModuleList(
            nn.Sequential(_block(deep + skip, skip), _block(skip, skip))
            for deep, skip in ((128, 96), (96, 48), (48, 32))
        )
        self.heat = nn.Conv2d(32, 7, 1)
        self.visible = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 7)
        )

    def forward(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Return N x 7 x 128 x 128 heatmaps and N x 7 visibility logits."""
        pyramid = [
            F.interpolate(project(feature), size=128 >> index, mode="bilinear", align_corners=False)
            for index, (project, feature) in enumerate(zip(self.project, features, strict=True))
        ]
        current = pyramid.pop()
        visibility = self.visible(current)
        for layer in self.up:
            skip = pyramid.pop()
            expanded = F.interpolate(current, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            current = layer(torch.cat((expanded, skip), dim=1))
        return self.heat(current), visibility


def _load(path: Path, expected: str) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected liquid checkpoint: {path}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


class LiquidDetector:
    """Load the frozen encoder and distorted-domain S2 decoder once per process.

    Args:
        weights: Directory containing the DINOv3 encoder and stage-two prediction head.
        device: PyTorch inference device. No weights are fetched from the network.
    """

    def __init__(self, weights: Path, device: str) -> None:
        checkpoint = _load(weights / "dinos_stage2.pt", DECODER_SHA256)
        if checkpoint["model"] != "dinos" or checkpoint["stage"] != 2 or checkpoint["encoder_sha256"] != ENCODER_SHA256:
            raise ValueError("Expected DINOv3 S/16 distorted-domain decoder")
        import timm

        self.decoder = _Decoder()
        self.decoder.load_state_dict(checkpoint["decoder"], strict=True)
        self.encoder = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m", pretrained=False, img_size=512, num_classes=0
        )
        self.encoder.load_state_dict(_load(weights / "dinov3_vits16_lvd1689m.bin", ENCODER_SHA256), strict=True)
        self.encoder.to(device).eval().requires_grad_(False)
        self.decoder.to(device).eval().requires_grad_(False)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(self, frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
        """Predict seven rows of (x, y, visibility probability) in 512-square ROI pixels.

        Frame and ROI follow prepare_left. Rows follow POINT_NAMES. Coordinates
        are heatmap peaks, not confirmed observations, even when probability is high.
        """
        return self.predict_rgb(prepare_left(frame, roi))

    @torch.inference_mode()
    def predict_rgb(self, image: np.ndarray) -> np.ndarray:
        """Return 7 x (x, y, probability) for one upright 512 x 512 RGB uint8 crop."""
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected one 512 x 512 RGB uint8 image")
        rgb = torch.from_numpy(image if image.flags.writeable else image.copy()).to(self.mean.device)
        inputs = rgb.permute(2, 0, 1).unsqueeze(0).float() / 255
        features = self.encoder.forward_intermediates(
            (inputs - self.mean) / self.std,
            indices=(2, 5, 8, 11),
            norm=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        heat, logits = self.decoder([feature.half().float() for feature in features])
        if not torch.isfinite(heat).all() or not torch.isfinite(logits).all():
            raise ValueError("Nonfinite liquid detector output")
        peak = heat.flatten(2).argmax(dim=2)
        points = torch.stack(((peak % 128) * (511 / 127), (peak // 128) * (511 / 127), logits.sigmoid()), dim=-1)
        return points[0].cpu().numpy()


def main() -> None:
    """Print one frame's seven predictions without a robot client or control output."""
    import cv2

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--roi", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None:
        parser.error(f"Cannot decode {args.image}")
    points = LiquidDetector(args.weights, args.device).predict(frame, tuple(args.roi))
    print(json.dumps(dict(zip(POINT_NAMES, points.tolist(), strict=True)), allow_nan=False))


if __name__ == "__main__":
    main()

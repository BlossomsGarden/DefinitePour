"""Frozen DINOv3 wrist-camera visual patch encoder for WiTac pre-fusion."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_DEFAULT_DINOV3_VITB16_CONFIG: dict = {
    "model_type": "dinov3_vit",
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "num_register_tokens": 4,
    "patch_size": 16,
    "image_size": 224,
    "num_channels": 3,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-5,
    "key_bias": False,
    "mlp_bias": True,
    "proj_bias": True,
    "query_bias": True,
    "value_bias": True,
    "layerscale_value": 1.0,
    "rope_theta": 100.0,
    "pos_embed_rescale": 2.0,
    "apply_layernorm": True,
    "reshape_hidden_states": True,
    "use_gated_mlp": False,
}


def _build_skeleton_config(
    *,
    model_path: str | Path | None,
    vision_config: dict | None,
    image_size: int,
):
    from transformers import AutoConfig

    if isinstance(vision_config, dict) and vision_config:
        cfg_dict = dict(vision_config)
        model_type = str(cfg_dict.pop("model_type", "dinov3_vit"))
        for drop_key in ("transformers_version", "_name_or_path", "architectures", "torch_dtype", "dtype"):
            cfg_dict.pop(drop_key, None)
        return AutoConfig.for_model(model_type, **cfg_dict)

    if model_path:
        resolved = Path(model_path).expanduser()
        if (resolved / "config.json").is_file() or resolved.is_file():
            return AutoConfig.from_pretrained(str(resolved), local_files_only=True)

    fallback = dict(_DEFAULT_DINOV3_VITB16_CONFIG)
    fallback["image_size"] = int(image_size)
    model_type = str(fallback.pop("model_type"))
    return AutoConfig.for_model(model_type, **fallback)


class FrozenDINOv3WristEncoder(nn.Module):
    """Extract spatial patch tokens ``(B, 2, N_patch, hidden_size)`` from dual wrist RGB images.

    Loads a local HuggingFace/ModelScope DINOv3 checkpoint offline (``local_files_only=True``),
    or builds an uninitialized skeleton from ``vision_config`` when ``load_pretrained=False``
    (self-contained checkpoint deployment where unified safetensors supply all weights),
    freezes all parameters, strips the leading CLS + register tokens, and returns dense
    spatial patches for per-hand tactile cross-attention.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        image_size: int = 224,
        backbone_override: nn.Module | None = None,
        load_pretrained: bool = True,
        vision_config: dict | None = None,
    ):
        super().__init__()
        self.image_size = int(image_size)

        if backbone_override is not None:
            self.backbone = backbone_override
            cfg = getattr(backbone_override, "config", None)
            self.hidden_size = int(getattr(cfg, "hidden_size", 768))
            self.patch_size = int(getattr(cfg, "patch_size", 16))
            self.num_prefix_tokens = 1 + int(getattr(cfg, "num_register_tokens", 0))
        elif not load_pretrained:
            from transformers import AutoModel

            cfg = _build_skeleton_config(
                model_path=model_path,
                vision_config=vision_config,
                image_size=self.image_size,
            )
            self.backbone = AutoModel.from_config(cfg)
            self.hidden_size = int(cfg.hidden_size)
            self.patch_size = int(cfg.patch_size)
            self.num_prefix_tokens = 1 + int(getattr(cfg, "num_register_tokens", 0))
        else:
            if not model_path:
                raise ValueError("FrozenDINOv3WristEncoder requires wrist_vision_model_path")
            resolved = Path(model_path).expanduser()
            if not resolved.exists():
                raise FileNotFoundError(f"Wrist vision model path does not exist: {resolved}")
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(str(resolved), local_files_only=True)
            cfg = self.backbone.config
            self.hidden_size = int(cfg.hidden_size)
            self.patch_size = int(cfg.patch_size)
            self.num_prefix_tokens = 1 + int(getattr(cfg, "num_register_tokens", 0))

        self.grid_size = self.image_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _preprocess(self, images: Tensor, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Convert ``(N, 3, H, W)`` uint8 ``[0, 255]`` or float ``[0, 1]`` to normalized tensors."""
        x = images.to(device=device)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
            if x.numel() > 0 and x.max() > 1.5:
                x = x / 255.0
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        mean = self.img_mean.to(device=device, dtype=torch.float32)
        std = self.img_std.to(device=device, dtype=torch.float32)
        return ((x - mean) / std).to(dtype=dtype)

    @torch.no_grad()
    def forward(self, wrist_images: Tensor) -> Tensor:
        """Encode ``(B, 2, 3, H, W)`` dual wrist RGB images into ``(B, 2, N_patch, D)`` patches."""
        if wrist_images.ndim == 4:
            wrist_images = wrist_images.unsqueeze(0)
        if wrist_images.ndim != 5 or wrist_images.shape[1:3] != (2, 3):
            raise ValueError(f"Expected wrist_images shape (B, 2, 3, H, W), got {tuple(wrist_images.shape)}")
        B = wrist_images.shape[0]
        param = next(self.backbone.parameters(), None)
        device = param.device if param is not None else wrist_images.device
        dtype = param.dtype if param is not None else torch.float32

        pixel_values = self._preprocess(wrist_images.reshape(B * 2, 3, *wrist_images.shape[3:]), device=device, dtype=dtype)
        out = self.backbone(pixel_values=pixel_values)
        tokens = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        patches = tokens[:, self.num_prefix_tokens :, :]
        return patches.view(B, 2, patches.shape[1], patches.shape[2]).detach()

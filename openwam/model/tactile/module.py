"""Single-frame WiTac wrist-informed tactile & force prompt encoder (10 grounded contact tokens)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from openwam.model.tactile.deform_encoder import SharpaWaveDeformEncoder
from openwam.model.tactile.force_encoder import ForceHistoryEncoder
from openwam.model.tactile.kinematics import (
    DEFAULT_URDF_PATH,
    NUM_HAND_JOINTS_PER_HAND,
    NUM_HAND_JOINTS_TOTAL,
    FourierPoseEncoder,
    SharpaHandFK,
)
from openwam.model.tactile.wrist_encoder import FrozenDINOv3WristEncoder

logger = logging.getLogger(__name__)

SHARPA_FINGER_NAMES: tuple[str, ...] = (
    "left thumb",
    "left index finger",
    "left middle finger",
    "left ring finger",
    "left little finger",
    "right thumb",
    "right index finger",
    "right middle finger",
    "right ring finger",
    "right little finger",
)


def _cfg_val(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class _CrossAttnBlock(nn.Module):
    """Pre-LN block: finger cross-attends own wrist visual patches -> intra-hand self-attn -> FFN."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        hidden = int(dim * mlp_ratio)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, fingers: Tensor, wrist_kv: Tensor) -> Tensor:
        q = self.norm_q(fingers)
        kv = self.norm_kv(wrist_kv)
        cross_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        x = fingers + cross_out

        s = self.norm_self(x)
        self_out, _ = self.self_attn(s, s, s, need_weights=False)
        x = x + self_out

        x = x + self.ffn(self.norm_ffn(x))
        return x


class _MaskedVisualRecoveryHead(nn.Module):
    """Lightweight decoder reconstructing masked frozen DINOv3 wrist patches from contact tokens."""

    def __init__(self, fusion_dim: int, target_dim: int, num_heads: int = 8):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, fusion_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.norm_q = nn.LayerNorm(fusion_dim)
        self.norm_kv = nn.LayerNorm(fusion_dim)
        self.cross_attn = nn.MultiheadAttention(fusion_dim, num_heads, batch_first=True)
        self.out_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, target_dim),
        )

    def forward(self, contact_tokens: Tensor, masked_pos_embed: Tensor) -> Tensor:
        """Predict masked patch features ``(B*2, K_mask, target_dim)`` from ``(B*2, 5, fusion_dim)``."""
        q = self.norm_q(self.mask_token.to(dtype=masked_pos_embed.dtype) + masked_pos_embed)
        kv = self.norm_kv(contact_tokens)
        decoded, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return self.out_head(q + decoded)


class TactilePromptEncoder(nn.Module):
    """WiTac wrist-informed tactile & force encoder emitting 10 grounded ActionDiT tokens.

    Flow:
      1. Single-frame 240x240 ``SharpaWaveDeformEncoder`` (512-D/finger) + 16-frame
         ``ForceHistoryEncoder`` (512-D/finger) fuse into ``h_tac`` ``(B, 10, D)``.
      2. Pure-PyTorch URDF FK computes wrist-relative 9-D fingertip poses ``(B, 10, 9)``
         from raw hand radians; Fourier pose + hand joints modulate ``h_tac`` via FiLM -> ``Q_tac``.
      3. Frozen DINOv3 ViT-B/16 encodes current dual wrist RGB frames into ``(B, 2, 196, D_vis)``.
      4. Per-hand cross-attention lets each hand's 5 fingers attend its own wrist visual patches
         -> 10 grounded contact tokens ``C_tac`` ``(B, 10, D)``.
      5. Training-only Masked Visual Recovery (MVR) masks wrist patches before cross-attention
         and supervises ``C_tac`` to recover masked DINOv3 patch features.
      6. ``C_tac`` projects to ``context_dim`` with UMT5 finger anchors and zero-init gate.
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        context_dim: int = 4096,
        wrist_backbone_override: nn.Module | None = None,
    ):
        super().__init__()
        self.context_dim = int(context_dim)
        self.num_fingers = int(_cfg_val(cfg, "num_fingers", len(SHARPA_FINGER_NAMES)))
        if self.num_fingers != 10:
            raise ValueError(f"WiTac TactilePromptEncoder expects 10 fingers (5 left + 5 right), got {self.num_fingers}")
        self.enable_force = bool(_cfg_val(cfg, "enable_force", True))
        self.enable_deform = bool(_cfg_val(cfg, "enable_deform", True))
        if not self.enable_force and not self.enable_deform:
            raise ValueError("TactilePromptEncoder requires at least one of enable_force or enable_deform")

        self.fusion_dim = int(_cfg_val(cfg, "fusion_dim", 768))
        self.num_heads = int(_cfg_val(cfg, "num_heads", 12))
        self.num_cross_attn_layers = int(_cfg_val(cfg, "num_cross_attn_layers", 2))
        self.force_dropout_prob = float(_cfg_val(cfg, "force_dropout_prob", 0.2))
        self.deform_dropout_prob = float(_cfg_val(cfg, "deform_dropout_prob", 0.2))
        self.mvr_enabled = bool(_cfg_val(cfg, "mvr_enabled", True))
        self.mvr_mask_ratio = float(_cfg_val(cfg, "mvr_mask_ratio", 0.5))
        norm_scale = float(_cfg_val(cfg, "norm_scale", 0.09))
        gate_init = float(_cfg_val(cfg, "gate_init", 0.0))

        self.force_encoder: ForceHistoryEncoder | None = None
        self.force_proj: nn.Module | None = None
        if self.enable_force:
            force_out_dim = int(_cfg_val(cfg, "force_out_dim", 512))
            self.force_encoder = ForceHistoryEncoder(
                in_channels=int(_cfg_val(cfg, "force_in_channels", 12)),
                num_fingers=self.num_fingers,
                hidden_dim=int(_cfg_val(cfg, "force_hidden_dim", 256)),
                out_dim=force_out_dim,
            )
            self.force_proj = nn.Sequential(
                nn.Linear(force_out_dim, self.fusion_dim),
                nn.LayerNorm(self.fusion_dim),
            )

        load_pretrained_submodules = bool(_cfg_val(cfg, "_load_pretrained_submodules", True))
        raw_vision_cfg = _cfg_val(cfg, "wrist_vision_config", None)
        if raw_vision_cfg is not None and not isinstance(raw_vision_cfg, dict):
            from omegaconf import OmegaConf

            if OmegaConf.is_config(raw_vision_cfg):
                raw_vision_cfg = OmegaConf.to_container(raw_vision_cfg, resolve=True)

        self.deform_encoder: SharpaWaveDeformEncoder | None = None
        self.deform_proj: nn.Module | None = None
        if self.enable_deform:
            self.deform_encoder = SharpaWaveDeformEncoder(
                num_fingers=self.num_fingers,
                pretrained_weights_path=_cfg_val(cfg, "deform_pretrained_weights_path", None),
                freeze=bool(_cfg_val(cfg, "deform_freeze", False)),
                bn_eval=bool(_cfg_val(cfg, "deform_bn_eval", True)),
                sparse_nonempty_tiles=bool(_cfg_val(cfg, "sparse_nonempty_tiles", True)),
                load_pretrained=load_pretrained_submodules,
            )
            self.deform_proj = nn.Sequential(
                nn.Linear(SharpaWaveDeformEncoder.OUT_DIM, self.fusion_dim),
                nn.LayerNorm(self.fusion_dim),
            )

        self.finger_embed = nn.Parameter(torch.empty(1, self.num_fingers, self.fusion_dim))
        nn.init.trunc_normal_(self.finger_embed, std=0.02)

        # URDF FK + Fourier pose + hand joints -> FiLM (zero-init identity at step 0).
        urdf_path = _cfg_val(cfg, "urdf_path", DEFAULT_URDF_PATH)
        self.urdf_path = str(urdf_path)
        self.hand_fk = SharpaHandFK(urdf_path)
        self.pose_encoder = FourierPoseEncoder(
            in_dim=SharpaHandFK.POSE_DIM,
            num_bands=int(_cfg_val(cfg, "pose_fourier_bands", 6)),
        )
        kin_in_dim = self.pose_encoder.out_dim + NUM_HAND_JOINTS_PER_HAND
        self.film_net = nn.Sequential(
            nn.LayerNorm(kin_in_dim),
            nn.Linear(kin_in_dim, self.fusion_dim),
            nn.GELU(),
            nn.Linear(self.fusion_dim, 2 * self.fusion_dim),
        )
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)

        # Frozen DINOv3 wrist visual backbone + per-hand cross-attention stack.
        self.wrist_encoder = FrozenDINOv3WristEncoder(
            model_path=_cfg_val(cfg, "wrist_vision_model_path", None),
            image_size=int(_cfg_val(cfg, "wrist_image_size", 224)),
            backbone_override=wrist_backbone_override,
            load_pretrained=load_pretrained_submodules,
            vision_config=raw_vision_cfg if isinstance(raw_vision_cfg, dict) else None,
        )
        vis_dim = self.wrist_encoder.hidden_size
        self.wrist_proj = (
            nn.LayerNorm(self.fusion_dim)
            if vis_dim == self.fusion_dim
            else nn.Sequential(nn.Linear(vis_dim, self.fusion_dim), nn.LayerNorm(self.fusion_dim))
        )
        self.wrist_pos_embed = nn.Parameter(
            torch.empty(1, 1, self.wrist_encoder.num_patches, self.fusion_dim)
        )
        nn.init.trunc_normal_(self.wrist_pos_embed, std=0.02)

        self.fusion_blocks = nn.ModuleList(
            [_CrossAttnBlock(self.fusion_dim, self.num_heads) for _ in range(self.num_cross_attn_layers)]
        )
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)

        self.mvr_head: _MaskedVisualRecoveryHead | None = None
        if self.mvr_enabled:
            self.mvr_head = _MaskedVisualRecoveryHead(
                fusion_dim=self.fusion_dim,
                target_dim=vis_dim,
                num_heads=min(8, self.num_heads),
            )
        self._last_mvr_loss: Tensor | None = None

        # Output projection to ActionDiT context space with zero-init residual gate.
        self.out_proj = nn.Linear(self.fusion_dim, self.context_dim)
        self.out_norm = nn.LayerNorm(self.context_dim)
        nn.init.constant_(self.out_norm.weight, float(norm_scale))
        nn.init.zeros_(self.out_norm.bias)
        self.alpha = nn.Parameter(torch.full((1,), float(gate_init)))

        # Persistent semantic finger anchors saved into safetensors so deploy needs no UMT5 re-encode.
        gen = torch.Generator().manual_seed(20261202)
        default_anchors = torch.randn((self.num_fingers, self.context_dim), generator=gen) * norm_scale
        self.register_buffer("finger_anchors", default_anchors)
        self.register_buffer("anchors_initialized", torch.tensor(False, dtype=torch.bool))

    def pop_mvr_loss(self) -> Tensor | None:
        """Consume and clear the latest Masked Visual Recovery auxiliary loss."""
        loss = self._last_mvr_loss
        self._last_mvr_loss = None
        return loss

    def save_deploy_assets(self, output_dir: str, cfg: Any = None) -> None:
        """Persist wrist vision skeleton config into ``output_dir`` and ``cfg`` for self-contained deploy."""
        import json
        import os
        import shutil

        from openwam.model.tactile.kinematics import _resolve_urdf_path

        os.makedirs(output_dir, exist_ok=True)
        urdf_src = _resolve_urdf_path(self.urdf_path)
        urdf_dst = Path(output_dir) / Path(DEFAULT_URDF_PATH).name
        if urdf_src.resolve() != urdf_dst.resolve():
            shutil.copy2(urdf_src, urdf_dst)

        backbone_cfg = getattr(getattr(self.wrist_encoder, "backbone", None), "config", None)
        if backbone_cfg is None or not hasattr(backbone_cfg, "to_dict"):
            return
        cfg_dict = backbone_cfg.to_dict()
        os.makedirs(output_dir, exist_ok=True)
        dst = os.path.join(output_dir, "wrist_vision_config.json")
        if not os.path.exists(dst):
            with open(dst, "w", encoding="utf-8") as handle:
                json.dump(cfg_dict, handle, indent=2, sort_keys=True)
            logger.info("[tactile] Saved wrist_vision_config.json to %s", dst)
        if cfg is not None:
            try:
                from omegaconf import OmegaConf, open_dict

                if OmegaConf.is_config(cfg) and OmegaConf.select(cfg, "model.architecture.tactile") is not None:
                    with open_dict(cfg):
                        OmegaConf.update(cfg, "model.architecture.tactile.wrist_vision_config", cfg_dict, merge=False)
            except Exception as exc:
                logger.debug("Skipping wrist_vision_config embed in cfg: %s", exc)

    @torch.no_grad()
    def maybe_init_semantic_anchors(self, video_backbone: Any) -> bool:
        """Populate 10 finger anchors from the frozen UMT5 text encoder once when available."""
        if bool(self.anchors_initialized.item()) or video_backbone is None:
            return False
        tokenizer = getattr(video_backbone, "tokenizer", None)
        text_encoder = getattr(video_backbone, "text_encoder", None)
        if tokenizer is None or text_encoder is None:
            return False
        try:
            from openwam.model.video_backbone.wan.encode import encode_text

            enc_param = next(text_encoder.parameters(), None)
            enc_device = enc_param.device if enc_param is not None else self.finger_anchors.device
            names = list(SHARPA_FINGER_NAMES[: self.num_fingers])
            phrases = [f"{n} tactile contact" for n in names]
            ctx, seq_lens = encode_text(
                phrases,
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                device=enc_device,
            )
            pooled = []
            for i in range(len(phrases)):
                n_tok = max(int(seq_lens[i].item()), 1)
                pooled.append(ctx[i, :n_tok].float().mean(dim=0))
            stacked = torch.stack(pooled, dim=0)
            self.finger_anchors.copy_(stacked.to(self.finger_anchors.device, self.finger_anchors.dtype))
            self.anchors_initialized.fill_(True)
            logger.info("Initialized UMT5 semantic finger anchors for %d fingers", self.num_fingers)
            return True
        except Exception as exc:
            logger.warning("Falling back to random finger anchors (UMT5 init skipped: %s)", exc)
            return False

    def _apply_modality_dropout(self, mask: Tensor, drop_prob: float) -> Tensor:
        if not self.training or drop_prob <= 0.0:
            return mask
        keep = torch.rand((mask.shape[0], 1), device=mask.device) >= float(drop_prob)
        return mask & keep

    def _get_wrist_pos_embed(self, num_patches: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        pos = self.wrist_pos_embed.to(device=device, dtype=dtype)
        if pos.shape[2] == num_patches:
            return pos
        g0 = int(math.isqrt(pos.shape[2]))
        g1 = int(math.isqrt(num_patches))
        if g0 * g0 != pos.shape[2] or g1 * g1 != num_patches:
            raise ValueError(f"Cannot resize wrist_pos_embed from {pos.shape[2]} to {num_patches} patches")
        pos_2d = pos.view(1, g0, g0, self.fusion_dim).permute(0, 3, 1, 2)
        pos_interp = F.interpolate(pos_2d.float(), size=(g1, g1), mode="bilinear", align_corners=False)
        return pos_interp.to(dtype=dtype).permute(0, 2, 3, 1).reshape(1, 1, num_patches, self.fusion_dim)

    def _compute_mvr_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        """Scale-invariant normalized feature reconstruction loss (SmoothL1 + Cosine)."""
        pred_f = pred.float()
        target_f = F.layer_norm(target.detach().float(), (target.shape[-1],))
        pred_norm = F.layer_norm(pred_f, (pred_f.shape[-1],))
        l1 = F.smooth_l1_loss(pred_norm, target_f, beta=0.2)
        cos = (1.0 - F.cosine_similarity(pred_norm, target_f, dim=-1)).mean()
        return 0.5 * l1 + 0.5 * cos

    def forward(
        self,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        tactile_force: Tensor | None = None,
        tactile_force_mask: Tensor | None = None,
        tactile_deform: Tensor | None = None,
        tactile_deform_mask: Tensor | None = None,
        tactile_wrist_images: Tensor | None = None,
        tactile_hand_joints: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor | None]:
        self._last_mvr_loss = None
        param_dtype = self.out_proj.weight.dtype
        param_device = self.out_proj.weight.device

        has_force = self.force_encoder is not None and tactile_force is not None
        has_deform = self.deform_encoder is not None and tactile_deform is not None
        if not has_force and not has_deform:
            return None, None

        # Step 1: Per-finger local force + deform features fused at fusion_dim.
        h_tac = self.finger_embed.to(device=param_device, dtype=param_dtype).expand(batch_size, -1, -1).clone()
        valid_any = torch.zeros((batch_size, self.num_fingers), dtype=torch.bool, device=param_device)

        if has_force:
            if tactile_force.ndim == 3:
                tactile_force = tactile_force.unsqueeze(0)
            if tactile_force_mask is None:
                f_mask = torch.ones((batch_size, self.num_fingers), dtype=torch.bool, device=param_device)
            else:
                f_mask = tactile_force_mask.to(device=param_device, dtype=torch.bool)
                if f_mask.ndim == 1:
                    f_mask = f_mask.unsqueeze(0).expand(batch_size, -1)
            f_mask = self._apply_modality_dropout(f_mask, self.force_dropout_prob)
            f_feat, f_valid = self.force_encoder(tactile_force, f_mask)
            f_proj = self.force_proj(f_feat) * f_valid.unsqueeze(-1).to(dtype=param_dtype)
            h_tac = h_tac + f_proj
            valid_any = valid_any | f_valid

        if has_deform:
            if tactile_deform.ndim == 4:
                tactile_deform = tactile_deform.unsqueeze(0)
            if tactile_deform_mask is None:
                d_mask = torch.ones((batch_size, self.num_fingers), dtype=torch.bool, device=param_device)
            else:
                d_mask = tactile_deform_mask.to(device=param_device, dtype=torch.bool)
                if d_mask.ndim == 1:
                    d_mask = d_mask.unsqueeze(0).expand(batch_size, -1)
            d_mask = self._apply_modality_dropout(d_mask, self.deform_dropout_prob)
            d_feat, d_valid = self.deform_encoder(tactile_deform, d_mask)
            d_proj = self.deform_proj(d_feat) * d_valid.unsqueeze(-1).to(dtype=param_dtype)
            h_tac = h_tac + d_proj
            valid_any = valid_any | d_valid

        # Step 2: Wrist-relative URDF FK + hand joint FiLM modulation.
        if tactile_hand_joints is None:
            hand_q = torch.zeros((batch_size, NUM_HAND_JOINTS_TOTAL), device=param_device, dtype=torch.float32)
        else:
            hand_q = tactile_hand_joints.to(device=param_device, dtype=torch.float32)
            if hand_q.ndim == 1:
                hand_q = hand_q.unsqueeze(0).expand(batch_size, -1)
        poses = self.hand_fk(hand_q)  # (B, 10, 9)
        pose_feat = self.pose_encoder(poses).to(dtype=param_dtype)  # (B, 10, P)
        left_q = hand_q[:, :NUM_HAND_JOINTS_PER_HAND].unsqueeze(1).expand(-1, 5, -1)
        right_q = hand_q[:, NUM_HAND_JOINTS_PER_HAND:].unsqueeze(1).expand(-1, 5, -1)
        per_finger_q = torch.cat([left_q, right_q], dim=1).to(dtype=param_dtype)  # (B, 10, 22)
        kin_cond = torch.cat([pose_feat, per_finger_q], dim=-1)
        gamma, beta = self.film_net(kin_cond).chunk(2, dim=-1)
        q_tac = (1.0 + gamma) * h_tac + beta  # (B, 10, D)

        # Step 3 & 4: Frozen DINOv3 wrist patches + per-hand cross-attention (+ training MVR).
        if tactile_wrist_images is None:
            wrist_imgs = torch.zeros(
                (batch_size, 2, 3, self.wrist_encoder.image_size, self.wrist_encoder.image_size),
                device=param_device,
                dtype=torch.float32,
            )
            has_wrist = False
        else:
            wrist_imgs = tactile_wrist_images
            if wrist_imgs.ndim == 4:
                wrist_imgs = wrist_imgs.unsqueeze(0)
            has_wrist = True

        raw_wrist_patches = self.wrist_encoder(wrist_imgs).to(device=param_device, dtype=param_dtype)  # (B, 2, N, D_vis)
        n_patches = raw_wrist_patches.shape[2]
        pos_embed = self._get_wrist_pos_embed(n_patches, param_dtype, param_device).expand(batch_size, 2, -1, -1)
        wrist_tokens = self.wrist_proj(raw_wrist_patches) + pos_embed  # (B, 2, N, D)

        use_mvr = self.training and self.mvr_head is not None and has_wrist and self.mvr_mask_ratio > 0.0
        n_mask = int(round(n_patches * self.mvr_mask_ratio)) if use_mvr else 0
        n_mask = min(max(n_mask, 0), n_patches - 1)

        if n_mask > 0:
            # Sample per-sample, per-hand random patch permutation so visible & masked shapes stay uniform.
            noise = torch.rand((batch_size * 2, n_patches), device=param_device)
            perm = noise.argsort(dim=-1)
            vis_idx = perm[:, n_mask:]  # (B*2, N_vis)
            mask_idx = perm[:, :n_mask]  # (B*2, N_mask)

            wt_flat = wrist_tokens.reshape(batch_size * 2, n_patches, self.fusion_dim)
            pos_flat = pos_embed.reshape(batch_size * 2, n_patches, self.fusion_dim)
            raw_flat = raw_wrist_patches.reshape(batch_size * 2, n_patches, raw_wrist_patches.shape[-1])

            kv_vis = torch.gather(wt_flat, 1, vis_idx.unsqueeze(-1).expand(-1, -1, self.fusion_dim))
            masked_pos = torch.gather(pos_flat, 1, mask_idx.unsqueeze(-1).expand(-1, -1, self.fusion_dim))
            masked_targets = torch.gather(raw_flat, 1, mask_idx.unsqueeze(-1).expand(-1, -1, raw_flat.shape[-1]))
        else:
            kv_vis = wrist_tokens.reshape(batch_size * 2, n_patches, self.fusion_dim)
            masked_pos = None
            masked_targets = None

        # Per-hand cross-attention: left 5 fingers attend left wrist, right 5 fingers attend right wrist.
        c_hand = q_tac.view(batch_size * 2, 5, self.fusion_dim)
        for block in self.fusion_blocks:
            c_hand = block(c_hand, kv_vis)
        c_hand = self.fusion_norm(c_hand)

        if n_mask > 0 and masked_pos is not None and masked_targets is not None and self.mvr_head is not None:
            mvr_pred = self.mvr_head(c_hand, masked_pos)
            self._last_mvr_loss = self._compute_mvr_loss(mvr_pred, masked_targets)

        c_tac = c_hand.view(batch_size, self.num_fingers, self.fusion_dim)

        # Step 5: Project 10 grounded contact tokens into ActionDiT context space with zero-init gate.
        projected = self.out_norm(self.out_proj(c_tac))
        anchors = self.finger_anchors.to(device=param_device, dtype=param_dtype).unsqueeze(0)
        gate = torch.tanh(self.alpha.to(dtype=param_dtype))
        tokens = (anchors + gate * projected) * valid_any.unsqueeze(-1).to(dtype=param_dtype)
        return tokens.to(device=device, dtype=dtype), valid_any.to(device=device, dtype=torch.bool)

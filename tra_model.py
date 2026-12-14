"""Teacher-Routed Adapter (TRA), the adaptation module used by FOREMAN.

The adapter is pre-trained on synthetic corruption/clean pairs and then
exported to an image folder before YOLO training. A frozen target-domain
detector provides feature and supervised detection losses on training images.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        a = self.mlp(F.adaptive_avg_pool2d(x, 1))
        m = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(a + m)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        a = x.mean(dim=1, keepdim=True)
        m = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([a, m], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.ca, self.sa = ChannelAttention(channels), SpatialAttention()

    def forward(self, x: Tensor) -> Tensor:
        return x * self.ca(x) * self.sa(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.SiLU(inplace=True),
            CBAM(out_ch),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class TRAAdapter(nn.Module):
    """Region-routed image adapter with keep/enhance/inpaint branches.

    ``masks`` has three channels: object, degradation, and synthetic hole.  The
    adapter does not invent target pixels: the inpainting output is multiplied
    by the hole mask and the target keep mask is explicitly retained.
    """

    def __init__(self, base: int = 32, bypass_threshold: float = 0.10):
        super().__init__()
        if not 0.0 <= bypass_threshold < 1.0:
            raise ValueError("bypass_threshold must be in [0, 1)")
        self.bypass_threshold = float(bypass_threshold)
        # A lightweight student mask head. During pre-training it is supervised
        # by the synthetic/teacher masks; at inference it predicts masks from
        # the image alone, so validation/test labels are never required.
        self.mask_head = nn.Sequential(
            nn.Conv2d(3, base, 3, padding=1, bias=False),
            nn.InstanceNorm2d(base, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, 3, 1),
        )
        self.enc1 = ConvBlock(6, base, 1)
        self.enc2 = ConvBlock(base, base * 2, 2)
        self.enc3 = ConvBlock(base * 2, base * 4, 2)
        self.fuse = ConvBlock(base * 4, base * 2, 1)
        feat = base * 2
        self.keep = nn.Sequential(nn.Conv2d(feat, feat, 3, padding=1), nn.SiLU(), nn.Conv2d(feat, 3, 3, padding=1))
        self.enhance = nn.Sequential(nn.Conv2d(feat, feat, 3, padding=1), nn.SiLU(), nn.Conv2d(feat, 3, 3, padding=1))
        self.inpaint = nn.Sequential(nn.Conv2d(feat, feat, 3, padding=1), nn.SiLU(), nn.Conv2d(feat, 3, 3, padding=1))
        self.router = nn.Sequential(nn.Conv2d(feat, feat // 2, 3, padding=1), nn.SiLU(), nn.Conv2d(feat // 2, 4, 1))
        # Shot-agnostic, input-adaptive residual gate.  The gate suppresses
        # unnecessary edits on clean content and allows correction only where
        # degradation/hole evidence is present.
        self.gate = nn.Sequential(
            nn.Conv2d(feat, feat // 2, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat // 2, 1, 1),
        )

    def forward(
        self,
        image: Tensor,
        masks: Optional[Tensor] = None,
        teacher_ratio: float = 1.0,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        _, _, h, w = image.shape
        mask_pred = torch.sigmoid(self.mask_head(image))
        if masks is None:
            used_masks = mask_pred
        else:
            if masks.shape[-2:] != (h, w):
                masks = F.interpolate(masks, size=(h, w), mode="bilinear", align_corners=False)
            ratio = float(max(0.0, min(1.0, teacher_ratio)))
            used_masks = ratio * masks + (1.0 - ratio) * mask_pred
        used_masks = used_masks.clamp(0, 1)
        x = torch.cat([image, used_masks], dim=1)
        f = self.fuse(self.enc3(self.enc2(self.enc1(x))))
        # Branch outputs are upsampled to input resolution.
        keep = torch.tanh(F.interpolate(self.keep(f), size=(h, w), mode="bilinear", align_corners=False))
        enh = torch.tanh(F.interpolate(self.enhance(f), size=(h, w), mode="bilinear", align_corners=False))
        inp = torch.sigmoid(F.interpolate(self.inpaint(f), size=(h, w), mode="bilinear", align_corners=False))
        logits = F.interpolate(self.router(f), size=(h, w), mode="bilinear", align_corners=False)
        weights = torch.softmax(logits, dim=1)
        obj, deg, hole = used_masks[:, 0:1], used_masks[:, 1:2], used_masks[:, 2:3]
        obj_keep = torch.clamp(F.max_pool2d(obj, 2 * 4 + 1, stride=1, padding=4), 0, 1)
        prior_inp = (1 - obj_keep) * hole
        available = 1 - prior_inp
        # Degraded target pixels may be enhanced, but target pixels are never
        # inpainted. Non-degraded target pixels retain the conservative branch.
        prior_enh = available * deg * (1 - hole)
        remaining = torch.clamp(available - prior_enh, 0, 1)
        prior_keep = remaining * obj_keep
        prior_id = torch.clamp(remaining - prior_keep, 0, 1)
        prior = torch.cat([prior_keep, prior_enh, prior_inp, prior_id], dim=1)
        prior = prior / (prior.sum(dim=1, keepdim=True) + 1e-6)
        route = weights * prior
        route = route / (route.sum(dim=1, keepdim=True) + 1e-6)
        candidates = torch.stack(
            [
                image + 0.05 * keep,
                torch.clamp(image + 0.35 * enh, 0, 1),
                inp,
                image,
            ],
            dim=1,
        )
        routed = (route.unsqueeze(2) * candidates).sum(dim=1)
        gate_evidence = torch.clamp(0.70 * deg + 0.90 * hole, 0, 1)
        gate_evidence = gate_evidence * (1.0 - 0.35 * obj)
        gate_target = torch.clamp(
            (gate_evidence - self.bypass_threshold) / (1.0 - self.bypass_threshold),
            0,
            1,
        )
        gate_raw = torch.sigmoid(F.interpolate(self.gate(f), size=(h, w), mode="bilinear", align_corners=False))
        gate = gate_raw * gate_target.detach()
        out = image + gate * (routed - image)
        return torch.clamp(out, 0, 1), {
            "keep": keep,
            "enhance": enh,
            "inpaint": inp,
            "weights": weights,
            "mask_pred": mask_pred,
            "used_masks": used_masks,
            "prior": prior,
            "route": route,
            "gate": gate,
            "gate_raw": gate_raw,
            "gate_evidence": gate_evidence,
            "gate_target": gate_target,
        }


class PatchDiscriminator(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.InstanceNorm2d(base * 4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, 1, 3, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def tra_losses(
    adapted: Tensor,
    clean: Tensor,
    image: Tensor,
    masks: Tensor,
    aux: Dict[str, Tensor],
    discriminator: Optional[PatchDiscriminator] = None,
    identity_adapted: Optional[Tensor] = None,
    identity_target: Optional[Tensor] = None,
    identity_aux: Optional[Dict[str, Tensor]] = None,
    identity_masks: Optional[Tensor] = None,
    detector_feature_loss: Optional[Tensor] = None,
    detector_detection_loss: Optional[Tensor] = None,
    identity_weight: float = 0.35,
    gate_weight: float = 0.05,
    feature_weight: float = 0.20,
    detection_weight: float = 0.05,
) -> Dict[str, Tensor]:
    # PyTorch deliberately rejects probability-space BCE inside CUDA autocast.
    # Keep the mask head in probability space for routing, but evaluate its
    # Supervision stays in FP32 while AMP remains enabled for the rest of TRA training.
    def bce_fp32(pred: Tensor, target: Tensor) -> Tensor:
        with torch.autocast(device_type=pred.device.type, enabled=False):
            return F.binary_cross_entropy(pred.float(), target.float())

    obj = masks[:, 0:1]
    route_prior = aux["prior"].detach()
    losses: Dict[str, Tensor] = {}
    losses["rec"] = F.l1_loss(adapted, clean)
    object_error = (adapted - clean).abs() * obj
    losses["object"] = object_error.sum() / (obj.sum() * adapted.shape[1] + 1e-6)
    dx_out, dx_clean = adapted[..., 1:] - adapted[..., :-1], clean[..., 1:] - clean[..., :-1]
    dy_out, dy_clean = adapted[..., 1:, :] - adapted[..., :-1, :], clean[..., 1:, :] - clean[..., :-1, :]
    losses["edge"] = F.l1_loss(dx_out, dx_clean) + F.l1_loss(dy_out, dy_clean)
    route_kl = F.kl_div(
        (aux["route"] + 1e-6).log(),
        route_prior + 1e-6,
        reduction="none",
    )
    losses["route"] = route_kl.sum(dim=1).mean()
    target_masks = masks.detach().clamp(0, 1)
    losses["mask"] = bce_fp32(aux["mask_pred"], target_masks)
    losses["gate"] = F.smooth_l1_loss(aux["gate"], aux["gate_target"].detach())
    losses["identity"] = (
        F.l1_loss(identity_adapted, identity_target if identity_target is not None else clean)
        if identity_adapted is not None
        else adapted.new_zeros(())
    )
    if identity_aux is None:
        losses["identity_mask"] = adapted.new_zeros(())
        losses["identity_gate"] = adapted.new_zeros(())
    else:
        clean_masks = (
            identity_masks.detach().clamp(0, 1)
            if identity_masks is not None
            else torch.zeros_like(identity_aux["mask_pred"])
        )
        losses["identity_mask"] = bce_fp32(identity_aux["mask_pred"], clean_masks)
        losses["identity_gate"] = identity_aux["gate"].mean()
    losses["detector_feature"] = (
        detector_feature_loss
        if detector_feature_loss is not None
        else adapted.new_zeros(())
    )
    losses["detector_detection"] = (
        detector_detection_loss
        if detector_detection_loss is not None
        else adapted.new_zeros(())
    )
    if discriminator is not None:
        losses["adv"] = -discriminator(adapted).mean()
    else:
        losses["adv"] = adapted.new_zeros(())
    losses["total"] = (
        losses["rec"]
        + 0.75 * losses["object"]
        + 0.10 * losses["edge"]
        + 0.10 * losses["route"]
        + 0.20 * losses["mask"]
        + float(gate_weight) * losses["gate"]
        + float(identity_weight)
        * (losses["identity"] + 0.10 * losses["identity_mask"] + 0.10 * losses["identity_gate"])
        + float(feature_weight) * losses["detector_feature"]
        + float(detection_weight) * losses["detector_detection"]
        + 0.005 * losses["adv"]
    )
    return losses

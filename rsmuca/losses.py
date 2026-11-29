"""Supervised, pseudo-label, consistency (RS-MUCA) and distillation losses."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def up(logits: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def sigmoid_rampup(current: float, length: float) -> float:
    """RS-MUCA / Laine & Aila exponential ramp-up in [0, 1]."""
    if length <= 0:
        return 1.0
    phase = 1.0 - float(np.clip(current, 0.0, length)) / length
    return float(np.exp(-5.0 * phase * phase))


class DiceLoss(nn.Module):
    """Soft multi-class Dice over the classes present in the batch (thin-structure friendly:
    it is insensitive to the 98% background share). Ignored pixels are excluded."""

    def __init__(self, num_classes: int, ignore_index: int = 255, include_background: bool = False,
                 smooth: float = 1.0):
        super().__init__()
        self.k, self.ignore, self.bg, self.smooth = num_classes, ignore_index, include_background, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = logits.float().softmax(1)
        valid = (target != self.ignore).unsqueeze(1).float()
        t = target.clone()
        t[target == self.ignore] = 0
        onehot = F.one_hot(t, self.k).permute(0, 3, 1, 2).float() * valid
        probs = probs * valid
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = 1 - (2 * inter + self.smooth) / (denom + self.smooth)
        classes = torch.arange(self.k, device=logits.device)
        keep = onehot.sum(dims) > 0                        # classes present in GT
        if not self.bg:
            keep &= classes > 0
        if keep.sum() == 0:
            return logits.sum() * 0.0
        return dice[keep].mean()


class SupervisedLoss(nn.Module):
    def __init__(self, num_classes: int, class_weights=None, ignore_index: int = 255,
                 ce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        w = torch.as_tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        self.register_buffer("w", w if w is not None else torch.ones(num_classes))
        self.ignore, self.ce_w, self.dice_w = ignore_index, ce_weight, dice_weight
        self.dice = DiceLoss(num_classes, ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> dict:
        logits = up(logits, target.shape[-2:]).float()
        ce = F.cross_entropy(logits, target, weight=self.w, ignore_index=self.ignore)
        dice = self.dice(logits, target) if self.dice_w > 0 else logits.sum() * 0
        return {"ce": ce, "dice": dice, "total": self.ce_w * ce + self.dice_w * dice}


def masked_pseudo_ce(logits: torch.Tensor, pseudo: torch.Tensor, mask: torch.Tensor,
                     weight: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy against hard pseudo-labels, averaged over confident pixels only."""
    logits = up(logits, pseudo.shape[-2:]).float()
    ce = F.cross_entropy(logits, pseudo, weight=weight, reduction="none")
    return (ce * mask).sum() / mask.sum().clamp_min(1.0)


def kd_kl(student_logits: torch.Tensor, teacher_probs_T: torch.Tensor, T: float,
          pixel_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Pixel-wise KL(teacher_T || student_T) * T^2 (Hinton KD). Both at the same size.

    ``teacher_probs_T`` must already be softmax(teacher_logits / T)."""
    s = F.log_softmax(student_logits.float() / T, dim=1)
    kl = (teacher_probs_T * (torch.log(teacher_probs_T.clamp_min(1e-8)) - s)).sum(1)
    if pixel_weight is not None:
        kl = kl * pixel_weight
        return kl.sum() / pixel_weight.sum().clamp_min(1.0) * T * T
    return kl.mean() * T * T


def feature_align_loss(s_proj: list[torch.Tensor], t_feats: list[torch.Tensor]) -> torch.Tensor:
    """Cross-architecture feature distillation: MSE between channel-normalised projected
    Student features and Teacher features (stage-wise, spatial sizes match for MiT)."""
    loss = 0.0
    for s, t in zip(s_proj, t_feats):
        if s.shape[-2:] != t.shape[-2:]:
            s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)
        loss = loss + F.mse_loss(F.normalize(s.float(), dim=1), F.normalize(t.float(), dim=1)) * s.shape[1]
    return loss / len(s_proj)


def entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * torch.log(probs + 1e-6)).sum(1, keepdim=True)


def uncertainty_threshold(step: float, rampup: float, scale: float = 1.0) -> float:
    """RS-MUCA entropy threshold (0.5 + 0.5 * ramp) * ln 2 (times an optional ``scale``):
    strict early, relaxed as training progresses."""
    return (0.5 + 0.5 * sigmoid_rampup(step, rampup)) * float(np.log(2)) * scale


def masked_huber(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """RS-MUCA uncertainty-masked Huber consistency: sum(mask * huber) / (2 * sum(mask))."""
    if mask.shape[-2:] != a.shape[-2:]:
        mask = F.interpolate(mask, size=a.shape[-2:], mode="nearest")
    d = F.huber_loss(a.float(), b.float(), delta=delta, reduction="none")
    m = mask.expand_as(d)
    return (m * d).sum() / (2 * m.sum() + 1e-6)

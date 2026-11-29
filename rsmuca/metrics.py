"""Confusion-matrix based segmentation metrics.

Absent-class convention (used everywhere, incl. the HERE tables):
  A class whose ground-truth pixel count is 0 in the evaluated set has IoU = N/A
  (NaN), even if it was predicted (those false positives are still reported in the
  ``pred_pixels`` field and still lower the IoU of the true classes of those pixels).
  mIoU values are means over classes with IoU != N/A.
"""
from __future__ import annotations

import numpy as np
import torch


def update_confusion(conf: torch.Tensor, pred: torch.Tensor, target: torch.Tensor,
                     num_classes: int, ignore_index: int = 255) -> torch.Tensor:
    """conf[gt, pred] += counts. ``conf`` is (K, K) int64 on any device."""
    valid = target != ignore_index
    t = target[valid].long()
    p = pred[valid].long()
    if t.numel() and (t.max() >= num_classes or t.min() < 0):
        raise ValueError(f"Target contains class IDs outside 0..{num_classes - 1}")
    idx = t * num_classes + p
    conf += torch.bincount(idx, minlength=num_classes ** 2).view(num_classes, num_classes).to(conf)
    return conf


def iou_from_confusion(conf: np.ndarray) -> np.ndarray:
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.diag(conf)
    gt = conf.sum(1)
    pred = conf.sum(0)
    union = gt + pred - tp
    iou = np.full(len(conf), np.nan)
    present = gt > 0
    iou[present] = tp[present] / union[present]
    return iou


def summarize(conf: np.ndarray, class_names: dict[int, str]) -> dict:
    conf = np.asarray(conf, dtype=np.int64)
    iou = iou_from_confusion(conf)
    total = conf.sum()
    fg = iou[1:]
    return {
        "miou": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else None,
        "fg_miou": float(np.nanmean(fg)) if np.any(~np.isnan(fg)) else None,
        "pixel_acc": float(np.diag(conf).sum() / total) if total else None,
        "per_class_iou": {class_names[k]: (None if np.isnan(v) else float(v)) for k, v in enumerate(iou)},
        "gt_pixels": {class_names[k]: int(v) for k, v in enumerate(conf.sum(1))},
        "pred_pixels": {class_names[k]: int(v) for k, v in enumerate(conf.sum(0))},
    }


class SegEvaluator:
    """Accumulates one confusion matrix per country plus the overall one."""

    def __init__(self, num_classes: int, ignore_index: int = 255, device="cpu"):
        self.k, self.ignore, self.device = num_classes, ignore_index, device
        self.per_country: dict[str, torch.Tensor] = {}
        self.loss_sum, self.loss_n = 0.0, 0

    def update(self, pred: torch.Tensor, target: torch.Tensor, country: str, loss: float | None = None):
        if country not in self.per_country:
            self.per_country[country] = torch.zeros(self.k, self.k, dtype=torch.int64, device=self.device)
        update_confusion(self.per_country[country], pred.to(self.device), target.to(self.device),
                         self.k, self.ignore)
        if loss is not None:
            self.loss_sum += float(loss)
            self.loss_n += 1

    def overall(self) -> np.ndarray:
        if not self.per_country:
            return np.zeros((self.k, self.k), np.int64)
        return sum(c.cpu().numpy() for c in self.per_country.values())

    def results(self, class_names: dict[int, str]) -> dict:
        out = {"overall": summarize(self.overall(), class_names),
               "per_country": {c: summarize(m.cpu().numpy(), class_names)
                               for c, m in sorted(self.per_country.items())},
               "confusion": {"overall": self.overall().tolist(),
                             **{c: m.cpu().numpy().tolist() for c, m in self.per_country.items()}},
               "loss": self.loss_sum / self.loss_n if self.loss_n else None,
               "absent_class_convention": "IoU is N/A (null) for classes with zero ground-truth "
                                          "pixels in the evaluated set; mIoU averages the rest."}
        return out

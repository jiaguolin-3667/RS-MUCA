"""Qualitative visualisation helpers: overlays, error maps, legends and per-tile metrics."""
from __future__ import annotations

import numpy as np

from .palette import Palette

# error-map colours (chosen to be distinct from the mask palette)
ERR_COLORS = {"correct barrier": (255, 255, 255), "wrong barrier class": (255, 140, 0),
              "missed barrier (FN)": (255, 0, 0), "false positive (FP)": (255, 0, 255)}
IGNORE_RGB = (128, 128, 128)


def overlay(img: np.ndarray, color: np.ndarray, cls: np.ndarray, alpha: float = 0.6,
            ignore_index: int = 255) -> np.ndarray:
    """Blend the class colours onto the image on barrier pixels only."""
    fg = ((cls > 0) & (cls != ignore_index))[..., None]
    return np.where(fg, (1 - alpha) * img + alpha * color, img).astype(np.uint8)


def error_map(img: np.ndarray, pred: np.ndarray, gt: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    """Dimmed grey image with TP / wrong-class / FN / FP barrier pixels coloured."""
    base = (img.mean(-1, keepdims=True).repeat(3, -1) * 0.45).astype(np.uint8)
    out = base.copy()
    valid = gt != ignore_index
    gfg, pfg = (gt > 0) & valid, (pred > 0) & valid
    out[gfg & pfg & (pred == gt)] = ERR_COLORS["correct barrier"]
    out[gfg & pfg & (pred != gt)] = ERR_COLORS["wrong barrier class"]
    out[gfg & ~pfg] = ERR_COLORS["missed barrier (FN)"]
    out[~gfg & pfg] = ERR_COLORS["false positive (FP)"]
    out[~valid] = IGNORE_RGB
    return out


def fg_pool(cls: np.ndarray, f: int) -> np.ndarray:
    """Downsample a class mask by ``f`` keeping thin barriers visible (block max, i.e. any
    non-background class wins over background). For display only."""
    h, w = cls.shape[0] // f * f, cls.shape[1] // f * f
    c = cls[:h, :w].astype(np.int16)
    c = np.where(c == 255, -1, c)           # ignore never wins over a class
    c = c.reshape(h // f, f, w // f, f).max(axis=(1, 3))
    return np.where(c < 0, 255, c).astype(np.uint8)


def tile_metrics(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore_index: int = 255) -> dict:
    """Tile-level scores. ``tile_fg_miou`` averages the IoU of the barrier classes present in this tile's
    ground truth (false positives of absent classes are reported by ``barrier_f1`` / ``fp_px``); it is not
    comparable to dataset-level FG mIoU, which pools pixels over all tiles. ``per_class_iou`` lists every
    class in GT or prediction. ``barrier_f1`` is binary barrier-vs-background F1."""
    v = gt != ignore_index
    p, g = pred[v].astype(np.int64), gt[v].astype(np.int64)
    cm = np.bincount(g * num_classes + p, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(float)
    gt_n, pr_n = cm.sum(1).astype(float), cm.sum(0).astype(float)
    per = {}
    for k in range(1, num_classes):
        union = gt_n[k] + pr_n[k] - tp[k]
        if gt_n[k] > 0 or pr_n[k] > 0:
            per[k] = tp[k] / union
    gfg, pfg = g > 0, p > 0
    tpb = float((gfg & pfg).sum())
    denom = float(gfg.sum() + pfg.sum())
    return {"per_class_iou": per,
            "tile_fg_miou": (float(np.mean([per[k] for k in per if gt_n[k] > 0]))
                             if (gt_n[1:] > 0).any() else None),
            "barrier_f1": (2 * tpb / denom) if denom > 0 else None,
            "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
            "gt_fg_px": int(gfg.sum()), "pred_fg_px": int(pfg.sum()),
            "fp_px": int((~gfg & pfg).sum())}


def legend_handles(palette: Palette, include_errors: bool = True):
    from matplotlib.patches import Patch
    hs = []
    for k in sorted(palette.class_names):
        rgb = palette.colors[list(palette.color_to_class).index(k)] / 255.0
        hs.append(Patch(facecolor=rgb, edgecolor="0.4", label=f"{k} {palette.class_names[k]}"))
    hs.append(Patch(facecolor=np.array(IGNORE_RGB) / 255.0, edgecolor="0.4", label="ignore (ambiguous GT)"))
    if include_errors:
        for name, rgb in ERR_COLORS.items():
            hs.append(Patch(facecolor=np.array(rgb) / 255.0, edgecolor="0.4", label=f"error map: {name}"))
    return hs

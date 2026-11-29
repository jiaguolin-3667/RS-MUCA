"""Full-resolution sliding-window inference with overlap and weighted stitching."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _starts(size: int, window: int, stride: int) -> list[int]:
    if size <= window:
        return [0]
    n = math.ceil((size - window) / stride) + 1
    starts = [min(i * stride, size - window) for i in range(n)]
    return sorted(set(starts))


def _weight_map(window: int, device, dtype) -> torch.Tensor:
    """Smooth (Hann-like, floored) weights so window borders contribute less."""
    w = torch.hann_window(window, periodic=False, device=device, dtype=dtype) * 0.9 + 0.1
    return (w[:, None] * w[None, :])[None, None]


@torch.no_grad()
def sliding_window_logits(model, image: torch.Tensor, num_classes: int, window: int = 512,
                          overlap: float = 0.25, batch_windows: int = 4, amp: bool = True) -> torch.Tensor:
    """image (1|B, 3, H, W) normalised -> averaged softmax probabilities (B, K, H, W), float32.

    The model is applied to native-resolution windows; window logits (H/4) are
    bilinearly upsampled to window size, softmaxed, weighted and accumulated.
    Evaluation resolution is always the input resolution (no global resize).
    """
    b, _, h, w = image.shape
    stride = max(1, int(window * (1 - overlap)))
    wy, wx = min(window, h), min(window, w)
    ys, xs = _starts(h, wy, stride), _starts(w, wx, stride)
    probs = torch.zeros(b, num_classes, h, w, device=image.device)
    norm = torch.zeros(b, 1, h, w, device=image.device)
    weight = _weight_map(window, image.device, torch.float32)[..., :wy, :wx]
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_windows):
        chunk = coords[i:i + batch_windows]
        crops = torch.cat([image[:, :, y:y + wy, x:x + wx] for y, x in chunk])
        with torch.autocast("cuda", enabled=amp and image.is_cuda, dtype=torch.float16):
            logits = model(crops)
        logits = F.interpolate(logits.float(), size=(wy, wx), mode="bilinear", align_corners=False)
        p = logits.softmax(1)
        for j, (y, x) in enumerate(chunk):
            pj = p[j * b:(j + 1) * b]
            probs[:, :, y:y + wy, x:x + wx] += pj * weight
            norm[:, :, y:y + wy, x:x + wx] += weight
    return probs / norm

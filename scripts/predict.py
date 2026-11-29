"""Sliding-window inference on images (no ground truth needed).

    python scripts/predict.py --stage student --inputs path/to/img.png [more ...] --out outputs/predictions

Writes, per image, ``<stem>_pred.png`` (class IDs), ``<stem>_color.png`` (mask palette)
and ``<stem>_overlay.jpg``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca import engine  # noqa: E402
from rsmuca.data import read_rgb, to_tensor  # noqa: E402
from rsmuca.inference import sliding_window_logits  # noqa: E402
from rsmuca.utils import load_config, resolve_path, stage_dir  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_trained  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["teacher", "student"], required=True)
    ap.add_argument("--config", default=None, help="defaults to configs/<stage>.yaml "
                    "(e.g. configs/student_b2.yaml for the B2 Student)")
    ap.add_argument("--checkpoint", default=None, help="defaults to <stage dir>/best.pt")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/predictions")
    ap.add_argument("--alpha", type=float, default=0.6)
    args = ap.parse_args()

    cfg = load_config(args.config or f"configs/{args.stage}.yaml")
    palette = engine.load_palette(cfg)
    ckpt = Path(args.checkpoint) if args.checkpoint else stage_dir(cfg) / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_trained(args.stage, cfg, ckpt, palette.num_classes, device)
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not palette.verified:
        print("WARNING: colour->class mapping is UNVERIFIED; class names may be wrong.")
    for p in args.inputs:
        img = read_rgb(p)
        probs = sliding_window_logits(model, to_tensor(img)[None].to(device), palette.num_classes,
                                      cfg["eval"]["window"], cfg["eval"]["overlap"], cfg["eval"]["batch_windows"])
        pred = probs.argmax(1)[0].byte().cpu().numpy()
        color = palette.colorize(pred)
        stem = Path(p).stem
        Image.fromarray(pred).save(out / f"{stem}_pred.png")
        Image.fromarray(color).save(out / f"{stem}_color.png")
        fg = (pred > 0)[..., None]
        overlay = np.where(fg, (1 - args.alpha) * img + args.alpha * color, img).astype(np.uint8)
        Image.fromarray(overlay).save(out / f"{stem}_overlay.jpg", quality=92)
        print(f"{p} -> {out / stem}_*.png  (foreground pixels: {int(fg.sum())})")


if __name__ == "__main__":
    main()

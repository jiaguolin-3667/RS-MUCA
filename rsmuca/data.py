"""Datasets, manifests and augmentations.

Unlabeled samples are represented by image paths only: ``UnlabeledDataset`` never
receives, opens or returns a mask path.
"""
from __future__ import annotations

import csv
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .palette import Palette

COUNTRIES = ["DEU", "AUT", "BEL", "FRA", "NLD"]   # HERE table order
TILE_RE = re.compile(r"^(\d+)-(\d+)-(\d+)_(\d+)\.(png|jpe?g)$", re.IGNORECASE)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
Image.MAX_IMAGE_PIXELS = None


# --------------------------------------------------------------------------- manifests
def parse_tile_name(name: str) -> dict:
    m = TILE_RE.match(name)
    if not m:
        raise ValueError(f"Unexpected tile filename (want x-y-z_quadkey.ext): {name}")
    return {"x": int(m[1]), "y": int(m[2]), "z": int(m[3]), "quadkey": m[4]}


def scan_split(data_root: Path, country: str, split: str) -> list[dict]:
    img_dir = data_root / country / split / "images"
    msk_dir = data_root / country / split / "masks"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing directory: {img_dir}")
    recs = []
    for f in sorted(img_dir.iterdir()):
        if f.name.startswith("."):
            continue
        rec = {"country": country, "split": split, "name": f.name, "image": str(f),
               "mask": str(msk_dir / f.name), **parse_tile_name(f.name)}
        if not Path(rec["mask"]).is_file():
            raise FileNotFoundError(f"No mask for {f}")
        recs.append(rec)
    return recs


def write_manifest(path: Path, recs: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)


def read_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}. Run scripts/prepare_splits.py first.")
    with open(path, newline="") as fh:
        recs = list(csv.DictReader(fh))
    # finalcode export: manifests store image/mask paths relative to the data root
    # ($RSMUCA_DATA_ROOT, default: the project root); absolute paths are used unchanged.
    base = Path(os.environ.get("RSMUCA_DATA_ROOT") or Path(__file__).resolve().parents[1])
    for r in recs:
        for k in ("image", "mask"):
            if r.get(k) and not Path(r[k]).is_absolute():
                r[k] = str(base / r[k])
    return recs


# --------------------------------------------------------------------------- io
def read_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HWC -> float CHW, ImageNet-normalised."""
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def denormalize(t: torch.Tensor) -> torch.Tensor:
    return (t * IMAGENET_STD.to(t.device) + IMAGENET_MEAN.to(t.device)).clamp(0, 1)


# --------------------------------------------------------------------------- crops / geometry
def random_crop_box(h: int, w: int, size: int, center: tuple[int, int] | None = None):
    size_h, size_w = min(size, h), min(size, w)
    if center is None:
        y0 = random.randint(0, h - size_h)
        x0 = random.randint(0, w - size_w)
    else:
        cy, cx = center
        y0 = int(np.clip(cy - size_h // 2 + random.randint(-size_h // 4, size_h // 4), 0, h - size_h))
        x0 = int(np.clip(cx - size_w // 2 + random.randint(-size_w // 4, size_w // 4), 0, w - size_w))
    return y0, x0, size_h, size_w


def random_dihedral(*arrays: np.ndarray):
    """Same random flip / 90-degree rotation for all arrays (safe for nadir imagery)."""
    k = random.randint(0, 3)
    flip = random.random() < 0.5
    out = []
    for a in arrays:
        a = np.rot90(a, k, axes=(0, 1))
        if flip:
            a = a[:, ::-1]
        out.append(np.ascontiguousarray(a))
    return out


def foreground_center(mask_rgb: np.ndarray, black_tol: int = 30):
    """Random non-background pixel of the raw RGB mask (colour-name agnostic)."""
    fg = mask_rgb.max(axis=2) > black_tol
    ys, xs = np.nonzero(fg[::4, ::4])           # subsample for speed
    if len(ys) == 0:
        return None
    i = random.randrange(len(ys))
    return int(ys[i]) * 4, int(xs[i]) * 4


def worker_init_fn(worker_id: int) -> None:
    """Derive python/numpy seeds from torch's per-worker seed (reproducible loaders)."""
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- datasets
class LabeledDataset(Dataset):
    """Random native-resolution crops with decoded class-ID masks (training)."""

    def __init__(self, records: list[dict], palette: Palette, crop_size: int = 512,
                 fg_crop_prob: float = 0.5, augment: bool = True, samples_per_epoch: int | None = None):
        if not records:
            raise ValueError("LabeledDataset received no records")
        self.records, self.palette = records, palette
        self.crop_size, self.fg_crop_prob, self.augment = crop_size, fg_crop_prob, augment
        self.length = samples_per_epoch or len(records)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rec = self.records[i % len(self.records)]
        img, mrgb = read_rgb(rec["image"]), read_rgb(rec["mask"])
        if img.shape[:2] != mrgb.shape[:2]:
            raise ValueError(f"Image/mask size mismatch for {rec['image']}")
        center = foreground_center(mrgb) if random.random() < self.fg_crop_prob else None
        y0, x0, ch, cw = random_crop_box(*img.shape[:2], self.crop_size, center)
        img = img[y0:y0 + ch, x0:x0 + cw]
        mask = self.palette.decode(mrgb[y0:y0 + ch, x0:x0 + cw])
        if self.augment:
            img, mask = random_dihedral(img, mask)
        return {"image": to_tensor(img), "mask": torch.from_numpy(mask.astype(np.int64)),
                "country": rec["country"]}


class UnlabeledDataset(Dataset):
    """Image-only random crops (weak view = crop + dihedral). Masks are never read."""

    def __init__(self, image_paths: list[str], crop_size: int = 512, samples_per_epoch: int | None = None):
        if not image_paths:
            raise ValueError("UnlabeledDataset received no images")
        self.paths, self.crop_size = list(image_paths), crop_size
        self.length = samples_per_epoch or len(self.paths)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        img = read_rgb(self.paths[i % len(self.paths)])
        y0, x0, ch, cw = random_crop_box(*img.shape[:2], self.crop_size)
        (img,) = random_dihedral(img[y0:y0 + ch, x0:x0 + cw])
        return {"image": to_tensor(img)}


class FullImageDataset(Dataset):
    """Full-resolution images (+ decoded masks when ``palette`` is given) for evaluation."""

    def __init__(self, records: list[dict], palette: Palette | None = None):
        self.records, self.palette = records, palette

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        out = {"image": to_tensor(read_rgb(rec["image"])), "country": rec["country"], "name": rec["name"]}
        if self.palette is not None:
            out["mask"] = torch.from_numpy(self.palette.decode(read_rgb(rec["mask"])).astype(np.int64))
        return out


class SyntheticSegDataset(Dataset):
    """SYNTHETIC images with thin line-like class-index masks. For smoke tests ONLY."""

    def __init__(self, n: int, size: int, num_classes: int, labeled: bool = True, seed: int = 0,
                 countries=COUNTRIES):
        self.n, self.size, self.k, self.labeled, self.seed = n, size, num_classes, labeled, seed
        self.countries = list(countries)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = np.random.default_rng(self.seed * 100003 + i)
        img = g.integers(60, 120, (self.size, self.size, 3), dtype=np.uint8)
        mask = np.zeros((self.size, self.size), np.uint8)
        for _ in range(4):
            c = int(g.integers(1, self.k))
            r = int(g.integers(0, self.size - 4))
            thick = int(g.integers(2, 6))
            if g.random() < 0.5:
                mask[r:r + thick] = c
            else:
                mask[:, r:r + thick] = c
        img[mask > 0] = (np.array([30, 25, 20]) * mask[mask > 0, None] % 255).astype(np.uint8) + 100
        out = {"image": to_tensor(img), "country": self.countries[i % len(self.countries)],
               "name": f"synthetic_{i}"}
        if self.labeled:
            out["mask"] = torch.from_numpy(mask.astype(np.int64))
        return out


# --------------------------------------------------------------------------- strong augmentation (GPU)
def strong_photometric(x: torch.Tensor, p_jitter: float = 0.8, p_gray: float = 0.2,
                       p_blur: float = 0.5) -> torch.Tensor:
    """Per-sample colour jitter / grayscale / blur on a normalised batch (no geometry,
    so the strong view stays pixel-aligned with the weak view)."""
    mean, std = IMAGENET_MEAN.to(x.device), IMAGENET_STD.to(x.device)
    img = (x * std + mean).clamp(0, 1)
    out = []
    for im in img:
        if random.random() < p_jitter:
            b = 1 + random.uniform(-0.4, 0.4)
            c = 1 + random.uniform(-0.4, 0.4)
            s = 1 + random.uniform(-0.4, 0.4)
            im = im * b
            m = im.mean()
            im = (im - m) * c + m
            g = im.mean(0, keepdim=True)
            im = (im - g) * s + g
        if random.random() < p_gray:
            im = im.mean(0, keepdim=True).expand(3, -1, -1)
        if random.random() < p_blur:
            sigma = random.uniform(0.1, 2.0)
            k = 7
            ax = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
            ker = torch.exp(-ax ** 2 / (2 * sigma ** 2))
            ker = ker / ker.sum()
            im = F.conv2d(im[None].transpose(0, 1), ker.view(1, 1, 1, k), padding=(0, k // 2))
            im = F.conv2d(im, ker.view(1, 1, k, 1), padding=(k // 2, 0)).transpose(0, 1)[0]
        out.append(im.clamp(0, 1))
    return (torch.stack(out) - mean) / std


def cutmix_or_cutout_mask(b: int, h: int, w: int, device, p_cutmix: float = 0.5,
                          cutout_scale=(0.01, 0.05)):
    """RS-MUCA ``SA``: randomly CutMix (with another unlabeled image) or Cutout.

    Returns (box mask (B,1,H,W) in {0,1}, permutation or None). For CutMix the boxed
    region is taken from image ``perm[i]``; for Cutout it is filled with grey."""
    m = torch.zeros(b, 1, h, w, device=device)
    if random.random() < p_cutmix and b > 1:
        lam = np.random.beta(1.0, 1.0)
        rh, rw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
        perm = torch.roll(torch.arange(b, device=device), 1)
    else:
        area = np.random.uniform(*cutout_scale)
        rh = rw = int(np.sqrt(area * h * w))
        perm = None
    for i in range(b):
        cy, cx = np.random.randint(h), np.random.randint(w)
        m[i, :, max(cy - rh // 2, 0):min(cy + rh // 2, h), max(cx - rw // 2, 0):min(cx + rw // 2, w)] = 1
    return m, perm


def apply_mix(t: torch.Tensor, box: torch.Tensor, perm: torch.Tensor | None, fill: float = 0.0):
    """Mix a (B, C, H, W) tensor (image, logits, probs or features) with a box mask."""
    if box.shape[-2:] != t.shape[-2:]:
        box = F.interpolate(box, size=t.shape[-2:], mode="nearest")
    other = t[perm] if perm is not None else torch.full_like(t, fill)
    return t * (1 - box) + other * box

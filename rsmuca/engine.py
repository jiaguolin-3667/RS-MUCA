"""Shared training / evaluation plumbing for the Teacher and Student scripts."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import (FullImageDataset, LabeledDataset, SyntheticSegDataset, UnlabeledDataset,
                   read_manifest, worker_init_fn)
from .inference import sliding_window_logits
from .metrics import SegEvaluator
from .palette import Palette
from .utils import PROJECT_ROOT, resolve_path, save_json


def load_palette(cfg: dict) -> Palette:
    return Palette.from_yaml(resolve_path(cfg["paths"]["palette"]))


def splits_dir(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["splits_dir"])


def make_loader(ds, batch_size: int, shuffle: bool, num_workers: int, seed: int, drop_last=True):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last, generator=g,
                      worker_init_fn=worker_init_fn, persistent_workers=num_workers > 0)


def labeled_records(cfg: dict) -> list[dict]:
    return read_manifest(splits_dir(cfg) / "labeled.csv")


def unlabeled_paths(cfg: dict) -> list[str]:
    """Image paths only. unlabeled.csv deliberately has no mask column."""
    recs = read_manifest(splits_dir(cfg) / "unlabeled.csv")
    if recs and "mask" in recs[0]:
        raise RuntimeError("unlabeled.csv must not contain mask paths")
    return [r["image"] for r in recs]


def eval_records(cfg: dict, which: str) -> list[dict]:
    return read_manifest(splits_dir(cfg) / f"{which}.csv")


def class_weights(cfg: dict, palette: Palette) -> np.ndarray | None:
    """'auto': sqrt inverse class frequency relative to background, from labeled-tile
    pixel statistics (training partition only), clipped to [1, class_weight_max]."""
    spec = cfg["loss"].get("class_weights", "auto")
    k = palette.num_classes
    if spec in (None, "none", False):
        return None
    if isinstance(spec, (list, tuple)):
        if len(spec) != k:
            raise ValueError(f"loss.class_weights needs {k} values")
        return np.asarray(spec, np.float32)
    stats = splits_dir(cfg) / "train_mask_stats.csv"
    labeled = {r["name"] + "|" + r["country"] for r in labeled_records(cfg)}
    counts = np.zeros(k, np.float64)
    with open(stats, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["name"] + "|" + r["country"] in labeled:
                for j in range(k):
                    counts[palette.color_to_class[j]] += float(r[f"px_{j}"])
    freq = counts / max(counts.sum(), 1.0)
    w = np.sqrt(freq[0] / np.maximum(freq, 1e-12))
    w = np.clip(w, 1.0, float(cfg["loss"].get("class_weight_max", 10.0)))
    w[counts == 0] = 1.0
    return w.astype(np.float32)


def build_eval_dataset(cfg: dict, palette: Palette, which: str, synthetic: bool, max_images=None):
    if synthetic:
        n = max_images or 2
        return SyntheticSegDataset(n, cfg["eval"].get("synthetic_size", 512), palette.num_classes,
                                   labeled=True, seed=999)
    recs = eval_records(cfg, which)
    if max_images:
        recs = recs[:int(max_images)]
    return FullImageDataset(recs, palette)


def build_labeled_dataset(cfg: dict, palette: Palette, synthetic: bool, n_samples: int):
    t = cfg["train"]
    if synthetic:
        return SyntheticSegDataset(n_samples, t["crop_size"], palette.num_classes, labeled=True, seed=1)
    return LabeledDataset(labeled_records(cfg), palette, t["crop_size"], t.get("fg_crop_prob", 0.5),
                          augment=True, samples_per_epoch=n_samples)


def build_unlabeled_dataset(cfg: dict, synthetic: bool, n_samples: int, num_classes: int):
    t = cfg["train"]
    if synthetic:
        return SyntheticSegDataset(n_samples, t["crop_size"], num_classes, labeled=False, seed=2)
    return UnlabeledDataset(unlabeled_paths(cfg), t["crop_size"], samples_per_epoch=n_samples)


@torch.no_grad()
def evaluate(model, dataset, palette: Palette, cfg: dict, device, desc: str = "eval",
             save_dir: Path | None = None, pred_dir: Path | None = None) -> dict:
    """Full-resolution sliding-window evaluation. Validation loss = mean per-pixel NLL of the
    stitched softmax (ignored pixels excluded)."""
    e = cfg["eval"]
    was_training = model.training
    model.eval()
    ev = SegEvaluator(palette.num_classes, palette.ignore_index, device=device)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=e.get("num_workers", 2))
    for i, b in enumerate(loader):
        img = b["image"].to(device, non_blocking=True)
        gt = b["mask"].to(device)
        probs = sliding_window_logits(model, img, palette.num_classes, e["window"], e["overlap"],
                                      e.get("batch_windows", 2), amp=e.get("amp", True))
        valid = gt != palette.ignore_index
        nll = F.nll_loss(torch.log(probs.clamp_min(1e-8)), gt.clamp_max(palette.num_classes - 1),
                         reduction="none")
        loss = (nll * valid).sum() / valid.sum().clamp_min(1)
        pred = probs.argmax(1)
        ev.update(pred, gt, b["country"][0], float(loss))
        if pred_dir is not None:
            from PIL import Image
            pred_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pred[0].byte().cpu().numpy()).save(
                pred_dir / f"{b['country'][0]}__{Path(b['name'][0]).stem}.png")
        if (i + 1) % 20 == 0:
            print(f"  [{desc}] {i + 1}/{len(dataset)} images", flush=True)
    res = ev.results(palette.class_names)
    if was_training:
        model.train()
    if save_dir is not None:
        save_results(res, save_dir, palette)
    return res


def save_results(res: dict, out_dir: Path, palette: Palette) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "results.json", res)
    names = [palette.class_names[k] for k in sorted(palette.class_names)]
    with open(out_dir / "metrics_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "miou", "fg_miou", "pixel_acc", *[f"iou_{n}" for n in names]])
        scopes = [("overall", res["overall"])] + list(res["per_country"].items())
        for scope, r in scopes:
            w.writerow([scope, _f(r["miou"]), _f(r["fg_miou"]), _f(r["pixel_acc"]),
                        *[_f(r["per_class_iou"][n]) for n in names]])


def _f(v):
    return "N/A" if v is None else f"{v:.4f}"


def assert_real_data_ready(cfg: dict, palette: Palette, what: str) -> None:
    palette.require_verified(what)
    sd = splits_dir(cfg)
    for f in ("val.csv", "labeled.csv", "unlabeled.csv", "test.csv", "train_mask_stats.csv"):
        if not (sd / f).is_file():
            raise FileNotFoundError(f"{sd / f} missing - run scripts/prepare_splits.py first")


def describe_root() -> str:
    return str(PROJECT_ROOT)


def common_args(desc: str, default_cfg: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=default_cfg)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="config overrides, e.g. train.batch_size=1 train.crop_size=384")
    ap.add_argument("--resume", action="store_true", help="resume from <output_dir>/latest.pt")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (smoke tests)")
    ap.add_argument("--no-val", action="store_true", help="skip validation (smoke tests)")
    ap.add_argument("--synthetic", action="store_true",
                    help="SMOKE TEST ONLY: synthetic images/class-index masks; no real labels used")
    return ap

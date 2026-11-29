"""Create leakage-aware validation / labeled / unlabeled manifests (original data untouched).

Steps (per country, original *train* partition only):
  1. Per-tile palette-index pixel counts from the training masks (cached in
     splits/train_mask_stats.csv). Needed for class-aware selection; independent of
     the unverified colour -> class-name mapping. Test masks are never read.
  2. Spatial groups: same coarse quadkey block (zoom ``block_zoom``) or 8-adjacent.
  3. Validation = whole groups (~val_frac of tiles), chosen to preserve class coverage.
  4. Remaining tiles -> labeled (label_frac, class-aware) / unlabeled (rest).
The original test partition becomes test.csv unchanged.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca.data import COUNTRIES, read_rgb, scan_split, write_manifest  # noqa: E402
from rsmuca.palette import Palette  # noqa: E402
from rsmuca.splits import count_adjacent, select_groups, select_tiles, spatial_groups  # noqa: E402
from rsmuca.utils import PROJECT_ROOT, resolve_path, save_json  # noqa: E402

BASE_FIELDS = ["country", "split", "name", "image", "x", "y", "z", "quadkey"]


def _tile_counts(args):
    path, palette = args
    idx = palette.decode_index(read_rgb(path))
    k = palette.num_classes
    counts = np.bincount(idx.ravel(), minlength=256)
    return [int(c) for c in counts[:k]] + [int(counts[palette.ignore_index])]


def mask_stats(recs, palette, cache: Path, workers: int):
    k = palette.num_classes
    cached = {}
    if cache.is_file():
        with open(cache, newline="") as fh:
            for r in csv.DictReader(fh):
                cached[(r["country"], r["name"])] = [int(r[f"px_{j}"]) for j in range(k)] + [int(r["px_ignore"])]
    todo = [r for r in recs if (r["country"], r["name"]) not in cached]
    if todo:
        print(f"Computing palette statistics for {len(todo)} training masks ({workers} workers)...")
        with Pool(workers) as pool:
            for r, c in zip(todo, pool.imap(_tile_counts, [(r["mask"], palette) for r in todo], chunksize=4)):
                cached[(r["country"], r["name"])] = c
        rows = [{"country": r["country"], "name": r["name"],
                 **{f"px_{j}": cached[(r["country"], r["name"])][j] for j in range(k)},
                 "px_ignore": cached[(r["country"], r["name"])][k]} for r in recs]
        write_manifest(cache, rows, ["country", "name"] + [f"px_{j}" for j in range(k)] + ["px_ignore"])
    return {key: np.array(v[:k]) for key, v in cached.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="subdata/subdata")
    ap.add_argument("--palette", default="configs/palette.yaml")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--label-frac", type=float, default=0.20)
    ap.add_argument("--block-zoom", type=int, default=13,
                    help="coarse grouping block (z13 block = 16x16 z17 tiles, ~4.9 km at the equator)")
    ap.add_argument("--min-class-pixels", type=int, default=200,
                    help="a tile 'contains' a class if it has at least this many pixels of it")
    ap.add_argument("--trials", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    data_root = resolve_path(args.data_root)
    out = resolve_path(args.out)
    palette = Palette.from_yaml(resolve_path(args.palette))
    rng = random.Random(args.seed)

    train, test = [], []
    for c in COUNTRIES:
        train += scan_split(data_root, c, "train")
        test += scan_split(data_root, c, "test")
    stats = mask_stats(train, palette, out / "train_mask_stats.csv", args.workers)

    summary = {"seed": args.seed, "val_frac": args.val_frac, "label_frac": args.label_frac,
               "block_zoom": args.block_zoom, "min_class_pixels": args.min_class_pixels,
               "trials": args.trials, "data_root": str(data_root),
               "grouping_rule": (f"Within a country, tiles sharing a zoom-{args.block_zoom} quadkey block "
                                 "or 8-adjacent at zoom 17 are merged (union-find). Validation is "
                                 "selected as whole groups."),
               "labeled_rule": ("Tile-level random subsets of the non-validation training tiles "
                                f"({args.label_frac:.0%} per country); the subset with the best per-class "
                                f"coverage over {args.trials} seeded trials is kept."),
               "stats_note": ("Class presence uses palette-index statistics of the original TRAINING "
                              "masks only; independent of the colour->class-name mapping."),
               "class_index_note": "presence columns are palette indices (order in configs/palette.yaml)",
               "per_country": {}}
    val, labeled, unlabeled = [], [], []
    for c in COUNTRIES:
        recs = [r for r in train if r["country"] == c]
        pres = np.stack([stats[(c, r["name"])] >= args.min_class_pixels for r in recs]).astype(np.int32)
        pres[:, 0] = 1
        groups = spatial_groups([(r["x"], r["y"]) for r in recs], 17, args.block_zoom)
        for r, g in zip(recs, groups):
            r["group"] = f"{c}_g{g:04d}"
        vgroups = select_groups(groups, pres, args.val_frac, args.trials, rng)
        v_idx = [i for i, g in enumerate(groups) if g in vgroups]
        rest = [i for i in range(len(recs)) if i not in set(v_idx)]
        l_local = select_tiles(pres[rest], args.label_frac, args.trials, rng)
        l_idx = [rest[i] for i in l_local]
        u_idx = [i for i in rest if i not in set(l_idx)]
        for i, sub, bucket in ([(i, "val", val) for i in v_idx] + [(i, "labeled", labeled) for i in l_idx]
                               + [(i, "unlabeled", unlabeled) for i in u_idx]):
            recs[i]["subset"] = sub
            bucket.append(recs[i])
        xy = lambda idx: [(recs[i]["x"], recs[i]["y"]) for i in idx]  # noqa: E731
        adj = count_adjacent(xy(v_idx), xy(rest))
        if adj:
            raise RuntimeError(f"{c}: {adj} validation tiles touch training tiles (bug)")
        summary["per_country"][c] = {
            "train_tiles": len(recs), "groups": len(set(groups)), "val": len(v_idx), "val_groups": len(vgroups),
            "labeled": len(l_idx), "unlabeled": len(u_idx),
            "val_tiles_adjacent_to_train": adj,
            "tiles_with_palette_class": {
                sub: pres[idx].sum(0).tolist() for sub, idx in
                [("all_train", list(range(len(recs)))), ("val", v_idx), ("labeled", l_idx), ("unlabeled", u_idx)]}}
        print(f"{c}: train={len(recs)} groups={len(set(groups))} -> val={len(v_idx)} "
              f"labeled={len(l_idx)} unlabeled={len(u_idx)}")

    for r in test:
        r["subset"] = "test"
    fields = BASE_FIELDS + ["group", "subset"]
    write_manifest(out / "val.csv", val, BASE_FIELDS + ["mask", "group", "subset"])
    write_manifest(out / "labeled.csv", labeled, BASE_FIELDS + ["mask", "group", "subset"])
    write_manifest(out / "unlabeled.csv", unlabeled, fields)          # no mask column, by design
    write_manifest(out / "test.csv", test, BASE_FIELDS + ["mask", "subset"])
    summary["totals"] = {"val": len(val), "labeled": len(labeled), "unlabeled": len(unlabeled),
                         "test": len(test)}
    save_json(out / "split_summary.json", summary)
    print("Totals:", summary["totals"], "->", out)


if __name__ == "__main__":
    main()

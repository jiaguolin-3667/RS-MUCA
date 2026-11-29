"""Qualitative test-set examples for Final Model V2 (Teacher and Student, best checkpoints).

    python scripts/make_v2_inference_examples.py                      # defaults: V2 configs/checkpoints
    python scripts/make_v2_inference_examples.py --teacher-ckpt finalcode/checkpoints/teacher_v2_best.pt ...

Selection protocol (deterministic, documented in <out>/README.md):
  1. Ground-truth class statistics are computed for every held-out test tile.
  2. A candidate pool is built: for each barrier class, the tiles with the most pixels of that class
     (round-robin over countries); a few random barrier tiles per country; barrier-free tiles; and
     tiles with very little barrier area.
  3. Teacher and Student are run on the pool with the evaluation protocol (sliding window 1024,
     overlap 0.25, native 2048x2048 resolution, AMP) and tile-level scores are computed.
  4. The final set covers every barrier class with a well-predicted example ("success"), the lowest-
     scoring pool tiles ("challenging"), a barrier-free tile with the most false positives, the tile
     with the largest Teacher/Student disagreement and a median ("typical") tile; every test country
     appears at least once.
Outputs per example: original image, GT mask (colour + IDs), Teacher/Student predictions (colour +
IDs), overlays, error maps and a side-by-side comparison figure with titles and class legend.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca import engine  # noqa: E402
from rsmuca.data import read_manifest, read_rgb, to_tensor  # noqa: E402
from rsmuca.inference import sliding_window_logits  # noqa: E402
from rsmuca.offline import load_for_inference  # noqa: E402
from rsmuca.utils import load_config, output_root, resolve_path, save_json  # noqa: E402
from rsmuca.visualize import (IGNORE_RGB, error_map, fg_pool, legend_handles, overlay,  # noqa: E402
                              tile_metrics)

_PAL = None


def _gt_stats(rec):
    gt = _PAL.decode(read_rgb(rec["image_mask"]))
    cnt = np.bincount(gt[gt != 255].ravel(), minlength=_PAL.num_classes)
    return rec["key"], cnt.tolist(), int((gt == 255).sum())


def gt_statistics(recs, palette, cache: Path, workers: int):
    global _PAL
    if cache.is_file():
        with open(cache) as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) == len(recs):
            return {r["key"]: [int(r[f"px_{k}"]) for k in range(palette.num_classes)] for r in rows}
    _PAL = palette
    jobs = [{"key": key(r), "image_mask": r["mask"]} for r in recs]
    with Pool(workers) as pool:
        out = pool.map(_gt_stats, jobs, chunksize=8)
    with open(cache, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", *[f"px_{k}" for k in range(palette.num_classes)], "px_ignore"])
        for k, cnt, ign in out:
            w.writerow([k, *cnt, ign])
    return {k: cnt for k, cnt, _ in out}


def key(r):
    return f"{r['country']}__{Path(r['name']).stem}"


def build_pool(recs, stats, num_classes, per_class, rng):
    by_key = {key(r): r for r in recs}
    countries = sorted({r["country"] for r in recs})
    pool, why = [], {}

    def add(k, reason):
        if k not in why:
            pool.append(k)
            why[k] = reason

    for c in range(1, num_classes):
        ranked = sorted((k for k in by_key if stats[k][c] > 0), key=lambda k: -stats[k][c])
        per_cty = {cty: [k for k in ranked if by_key[k]["country"] == cty] for cty in countries}
        taken, i = 0, 0
        while taken < per_class and any(i < len(v) for v in per_cty.values()):
            for cty in countries:
                if i < len(per_cty[cty]) and taken < per_class:
                    add(per_cty[cty][i], f"top-{c}")
                    taken += 1
            i += 1
    for cty in countries:
        fgk = [k for k in by_key if by_key[k]["country"] == cty and sum(stats[k][1:]) > 2000]
        for k in rng.sample(fgk, min(4, len(fgk))):
            add(k, "random-country")
    bg = [k for k in by_key if sum(stats[k][1:]) == 0]
    for k in rng.sample(bg, min(6, len(bg))):
        add(k, "barrier-free")
    small = sorted((k for k in by_key if 0 < sum(stats[k][1:]) < 3000), key=lambda k: sum(stats[k][1:]))
    for k in rng.sample(small, min(6, len(small))):
        add(k, "small-barrier")
    return pool, why


@torch.no_grad()
def predict_pool(stage, cfg, ckpt, pool, by_key, palette, cache_dir: Path, device):
    todo = [k for k in pool if not (cache_dir / f"{stage}__{k}.png").is_file()]
    if todo:
        model, st = load_for_inference(stage, cfg, ckpt, palette.num_classes, device)
        print(f"[{stage}] {ckpt} (step {st.get('step')}, val FG mIoU {st.get('best_metric')}) "
              f"-> {len(todo)} tiles", flush=True)
        e = cfg["eval"]
        for i, k in enumerate(todo):
            img = to_tensor(read_rgb(by_key[k]["image"]))[None].to(device)
            probs = sliding_window_logits(model, img, palette.num_classes, e["window"], e["overlap"],
                                          e.get("batch_windows", 2), amp=e.get("amp", True))
            Image.fromarray(probs.argmax(1)[0].byte().cpu().numpy()).save(cache_dir / f"{stage}__{k}.png")
            if (i + 1) % 10 == 0:
                print(f"  [{stage}] {i + 1}/{len(todo)}", flush=True)
        del model
        torch.cuda.empty_cache()
    return {k: np.asarray(Image.open(cache_dir / f"{stage}__{k}.png")) for k in pool}


def select(pool, why, by_key, stats, mt, ms, num_classes, names, n_max):
    def score(k):
        a, b = mt[k]["tile_fg_miou"], ms[k]["tile_fg_miou"]
        return np.mean([x for x in (a, b) if x is not None]) if (a is not None or b is not None) else None

    chosen, info = [], {}

    def take(k, cat, reason):
        if k and k not in info:
            chosen.append(k)
            info[k] = {"category": cat, "reason": reason}

    used_cty = {}
    # 1) success example per barrier class (country diversity preferred)
    for c in range(1, num_classes):
        thr = 2000
        cands = [k for k in pool if stats[k][c] >= thr and k not in info]
        while not cands and thr > 50:
            thr //= 4
            cands = [k for k in pool if stats[k][c] >= thr and k not in info]
        if not cands:
            print(f"  no test tile with class {names[c]} in the pool")
            continue

        def cls_iou(k):
            v = [m[k]["per_class_iou"].get(c, 0.0) for m in (mt, ms)]
            return float(np.mean(v))
        cands.sort(key=lambda k: (used_cty.get(by_key[k]["country"], 0), -cls_iou(k)))
        k = cands[0]
        take(k, "success", f"well-predicted {names[c]} (class IoU T {mt[k]['per_class_iou'].get(c, 0):.2f} / "
                           f"S {ms[k]['per_class_iou'].get(c, 0):.2f}, {stats[k][c]} GT px)")
        used_cty[by_key[k]["country"]] = used_cty.get(by_key[k]["country"], 0) + 1
    # 2) challenging: lowest tile score among tiles with substantial barrier area
    hard = sorted((k for k in pool if sum(stats[k][1:]) >= 5000 and score(k) is not None and k not in info),
                  key=score)
    picked_c = set()
    for k in hard:
        if len([x for x in info.values() if x["category"] == "challenging"]) >= 3:
            break
        if by_key[k]["country"] in picked_c:
            continue
        take(k, "challenging", f"low tile mIoU (T {mt[k]['tile_fg_miou']:.2f} / S {ms[k]['tile_fg_miou']:.2f})")
        picked_c.add(by_key[k]["country"])
    # 3) rare-class failure: worst IoU on the rarest classes present
    totals = np.sum([stats[k] for k in pool], axis=0)
    rare = [c for c in np.argsort(totals[1:]) + 1][:3]
    rare_c = [(k, c) for c in rare for k in pool if stats[k][c] >= 500 and k not in info]
    if rare_c:
        k, c = min(rare_c, key=lambda kc: ms[kc[0]]["per_class_iou"].get(kc[1], 0.0))
        take(k, "challenging", f"rare class {names[c]} (S class IoU {ms[k]['per_class_iou'].get(c, 0):.2f})")
    # 4) barrier-free tile with the most false positives
    bg = [k for k in pool if sum(stats[k][1:]) == 0 and k not in info]
    if bg:
        k = max(bg, key=lambda k: mt[k]["fp_px"] + ms[k]["fp_px"])
        take(k, "challenging" if ms[k]["fp_px"] + mt[k]["fp_px"] > 500 else "success",
             f"barrier-free scene (false-positive px T {mt[k]['fp_px']} / S {ms[k]['fp_px']})")
    # 5) largest Teacher/Student disagreement
    dis = [k for k in pool if k not in info and mt[k]["tile_fg_miou"] is not None
           and ms[k]["tile_fg_miou"] is not None and sum(stats[k][1:]) >= 2000]
    if dis:
        k = max(dis, key=lambda k: abs(mt[k]["tile_fg_miou"] - ms[k]["tile_fg_miou"]))
        take(k, "teacher-vs-student", f"largest Teacher/Student gap (T {mt[k]['tile_fg_miou']:.2f} / "
                                      f"S {ms[k]['tile_fg_miou']:.2f})")
    # 6) typical tiles: closest to the pool median score, filling missing countries first
    scored = [k for k in pool if score(k) is not None and sum(stats[k][1:]) >= 2000]
    med = float(np.median([score(k) for k in scored])) if scored else 0.0
    countries = sorted({r["country"] for r in by_key.values()})
    for cty in countries:
        if any(by_key[k]["country"] == cty for k in chosen):
            continue
        c_k = [k for k in scored if by_key[k]["country"] == cty and k not in info]
        if c_k:
            k = min(c_k, key=lambda k: abs(score(k) - med))
            take(k, "typical", f"median-score tile for {cty} (pool median {med:.2f})")
    if len(chosen) < n_max:
        rest = [k for k in scored if k not in info]
        if rest:
            k = min(rest, key=lambda k: abs(score(k) - med))
            take(k, "typical", f"median-score tile (pool median {med:.2f})")
    return chosen[:n_max], info


def render(idx, k, rec, cat, reason, img, gt, pt, ps, mt_k, ms_k, palette, ex_dir: Path, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = palette.class_names
    ex_dir.mkdir(parents=True, exist_ok=True)
    src = Path(rec["image"])
    shutil.copyfile(src, ex_dir / f"image{src.suffix}")
    col = lambda m: palette.colorize(m, ignore_rgb=IGNORE_RGB)  # noqa: E731
    gt_c, pt_c, ps_c = col(gt), col(pt), col(ps)
    Image.fromarray(gt).save(ex_dir / "gt_ids.png")
    Image.fromarray(gt_c).save(ex_dir / "gt_mask.png")
    for tag, p, pc in (("teacher", pt, pt_c), ("student", ps, ps_c)):
        Image.fromarray(p).save(ex_dir / f"{tag}_pred_ids.png")
        Image.fromarray(pc).save(ex_dir / f"{tag}_pred.png")
        Image.fromarray(overlay(img, pc, p)).save(ex_dir / f"{tag}_overlay.jpg", quality=92)
        Image.fromarray(error_map(img, p, gt)).save(ex_dir / f"{tag}_errors.png")
    Image.fromarray(overlay(img, gt_c, gt)).save(ex_dir / "gt_overlay.jpg", quality=92)

    f = args.display_factor
    small = np.asarray(Image.fromarray(img).resize((img.shape[1] // f, img.shape[0] // f), Image.LANCZOS))
    g_, t_, s_ = fg_pool(gt, f), fg_pool(pt, f), fg_pool(ps, f)
    panels = [
        (small, "Satellite image (RGB)"),
        (col(g_), "Ground truth"),
        (col(t_), f"Teacher (DINOv3 ViT-L)\ntile mIoU {_f(mt_k['tile_fg_miou'])} | barrier F1 {_f(mt_k['barrier_f1'])}"),
        (col(s_), f"Student (SegFormer-B3, RS-MUCA)\ntile mIoU {_f(ms_k['tile_fg_miou'])} | barrier F1 {_f(ms_k['barrier_f1'])}"),
        (None, None),
        (overlay(small, col(g_), g_), "Ground-truth overlay"),
        (overlay(small, col(t_), t_), "Teacher overlay"),
        (overlay(small, col(s_), s_), "Student overlay"),
        (error_map(small, t_, g_), "Teacher error map"),
        (error_map(small, s_, g_), "Student error map"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(27, 14.2), dpi=args.dpi)
    for ax, (im, title) in zip(axes.ravel(), panels):
        ax.set_axis_off()
        if im is None:
            ax.legend(handles=legend_handles(palette), loc="center", fontsize=12, frameon=False,
                      title="Classes / error colours", title_fontsize=13)
            continue
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, fontsize=13)
    present = ", ".join(names[c] for c in sorted(set(np.unique(gt).tolist()) - {0, 255})) or "none (barrier-free)"
    fig.suptitle(f"#{idx:02d} [{cat.upper()}]  {rec['country']} | {Path(rec['name']).stem} | "
                 f"GT classes: {present}\n{reason}", fontsize=15, y=0.995)
    fig.text(0.5, 0.005, "Held-out test tile, 2048x2048 px at zoom 17 (~1.2 m/px). Predictions: sliding window 1024, "
             "overlap 0.25, native resolution. Panels are 2x downsampled with barrier-preserving pooling; full-"
             "resolution masks are saved next to this figure. Tile mIoU: mean IoU over the barrier classes in this "
             "tile's ground truth; barrier F1: binary barrier-vs-background F1.", ha="center", fontsize=10,
             color="0.3", wrap=True)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.865, bottom=0.04, wspace=0.04, hspace=0.2)
    fig.savefig(ex_dir / "comparison.png")
    plt.close(fig)
    return small, g_, t_, s_


def _f(v):
    return "n/a" if v is None else f"{v:.2f}"


def contact_sheet(rows, palette, out: Path, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = lambda m: palette.colorize(m, ignore_rgb=IGNORE_RGB)  # noqa: E731
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4.1 * n + 1.2), dpi=dpi)
    for i, (label, small, g, t, s) in enumerate(rows):
        f2 = 2
        ims = [small[::f2, ::f2], col(fg_pool(g, f2)), col(fg_pool(t, f2)), col(fg_pool(s, f2))]
        for j, (ax, im) in enumerate(zip(axes[i], ims)):
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(["Image", "Ground truth", "Teacher (DINOv3 ViT-L)", "Student (SegFormer-B3)"][j],
                             fontsize=14)
        axes[i][0].set_ylabel(label, fontsize=10)
    fig.legend(handles=legend_handles(palette, include_errors=False), loc="lower center", ncol=5, fontsize=11,
               frameon=False)
    H = 4.1 * n + 1.2
    fig.suptitle("Final model - held-out test examples (Teacher vs Student)", fontsize=17, y=1 - 0.2 / H)
    fig.tight_layout(rect=(0, 1.2 / H, 1, 1 - 0.75 / H))
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-config", default="configs/final_v2_teacher.yaml")
    ap.add_argument("--student-config", default="configs/final_v2_student.yaml")
    ap.add_argument("--teacher-ckpt", default=None, help="default <outputs>/final_v2_teacher/best.pt")
    ap.add_argument("--student-ckpt", default=None, help="default <outputs>/final_v2_student/best.pt")
    ap.add_argument("--out", default=None, help="default <outputs>/final_v2_inference_examples")
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--display-factor", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--max-tiles", type=int, default=None, help="DEBUG ONLY: use a subset of the test split")
    args = ap.parse_args()

    tcfg, scfg = load_config(args.teacher_config), load_config(args.student_config)
    palette = engine.load_palette(scfg)
    palette.require_verified("qualitative evaluation on real masks")
    tck = Path(args.teacher_ckpt) if args.teacher_ckpt else output_root() / tcfg["paths"]["output_dir"] / "best.pt"
    sck = Path(args.student_ckpt) if args.student_ckpt else output_root() / scfg["paths"]["output_dir"] / "best.pt"
    out = resolve_path(args.out) if args.out else output_root() / "final_v2_inference_examples"
    cache = out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    recs = read_manifest(engine.splits_dir(scfg) / "test.csv")
    if args.max_tiles:
        recs = random.Random(args.seed).sample(recs, args.max_tiles)
    by_key = {key(r): r for r in recs}
    print(f"test tiles: {len(recs)} | countries: {sorted({r['country'] for r in recs})}", flush=True)
    stats = gt_statistics(recs, palette, out / "test_gt_class_pixels.csv", args.workers)
    pool, why = build_pool(recs, stats, palette.num_classes, args.per_class, random.Random(args.seed))
    if args.max_tiles:
        pool = pool[: max(args.n, 4)]
    print(f"candidate pool: {len(pool)} tiles", flush=True)

    pt = predict_pool("teacher", tcfg, tck, pool, by_key, palette, cache, device)
    ps = predict_pool("student", scfg, sck, pool, by_key, palette, cache, device)
    gts = {k: palette.decode(read_rgb(by_key[k]["mask"])) for k in pool}
    K = palette.num_classes
    mt = {k: tile_metrics(pt[k], gts[k], K) for k in pool}
    ms = {k: tile_metrics(ps[k], gts[k], K) for k in pool}
    with open(out / "candidate_pool_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "country", "pool_reason", "gt_barrier_px", "teacher_tile_fg_miou",
                    "student_tile_fg_miou", "teacher_barrier_f1", "student_barrier_f1"])
        for k in pool:
            w.writerow([k, by_key[k]["country"], why[k], sum(stats[k][1:]), mt[k]["tile_fg_miou"],
                        ms[k]["tile_fg_miou"], mt[k]["barrier_f1"], ms[k]["barrier_f1"]])

    chosen, info = select(pool, why, by_key, stats, mt, ms, K, palette.class_names, args.n)
    print(f"selected {len(chosen)} examples", flush=True)
    for old in out.glob("[0-9][0-9]_*"):
        shutil.rmtree(old)
    rows, table = [], []
    names = palette.class_names
    for i, k in enumerate(chosen, 1):
        rec, cat, reason = by_key[k], info[k]["category"], info[k]["reason"]
        ex_dir = out / f"{i:02d}_{cat}_{rec['country']}_{Path(rec['name']).stem}"
        img = read_rgb(rec["image"])
        small, g_, t_, s_ = render(i, k, rec, cat, reason, img, gts[k], pt[k], ps[k], mt[k], ms[k],
                                   palette, ex_dir, args)
        rows.append((f"#{i:02d} {cat}\n{rec['country']} {Path(rec['name']).stem[:15]}", small, g_, t_, s_))
        entry = {"index": i, "dir": ex_dir.name, "category": cat, "reason": reason, "country": rec["country"],
                 "tile": rec["name"], "gt_class_pixels": {names[c]: stats[k][c] for c in range(K) if stats[k][c]},
                 "teacher": {**mt[k], "per_class_iou": {names[c]: v for c, v in mt[k]["per_class_iou"].items()}},
                 "student": {**ms[k], "per_class_iou": {names[c]: v for c, v in ms[k]["per_class_iou"].items()}}}
        save_json(ex_dir / "metrics.json", entry)
        table.append(entry)
        print(f"  #{i:02d} {cat:18s} {rec['country']} {rec['name']}  T {_f(mt[k]['tile_fg_miou'])} "
              f"S {_f(ms[k]['tile_fg_miou'])}  | {reason}", flush=True)
    contact_sheet(rows, palette, out / "overview_all_examples.png", 80)
    save_json(out / "examples.json", {"teacher_checkpoint": tck.name, "student_checkpoint": sck.name,
                                      "pool_size": len(pool), "examples": table})
    with open(out / "examples.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "dir", "category", "country", "tile", "gt_classes", "teacher_tile_fg_miou",
                    "student_tile_fg_miou", "teacher_barrier_f1", "student_barrier_f1", "reason"])
        for e in table:
            w.writerow([e["index"], e["dir"], e["category"], e["country"], e["tile"],
                        ";".join(c for c in e["gt_class_pixels"] if c != "background"),
                        _f(e["teacher"]["tile_fg_miou"]), _f(e["student"]["tile_fg_miou"]),
                        _f(e["teacher"]["barrier_f1"]), _f(e["student"]["barrier_f1"]), e["reason"]])
    write_readme(out, table, len(pool), palette)
    shutil.rmtree(cache)
    print(f"wrote {out}")


def write_readme(out: Path, table, pool_n, palette):
    lines = ["# Final model - qualitative test-set examples", "",
             "Teacher = DINOv3 ViT-L/16 + ViTDet pyramid + SegFormer head (`final_v2_teacher/best.pt`); "
             "Student = SegFormer-B3 trained with RS-MUCA (`final_v2_student/best.pt`). All tiles come from "
             "the held-out **test** split (never used for training or checkpoint selection).", "",
             "## Selection protocol", "",
             f"Deterministic (seed 0), from a candidate pool of {pool_n} test tiles (top tiles per barrier class, "
             "round-robin over countries; random barrier tiles per country; barrier-free tiles; tiles with very "
             "little barrier area). From the pool: one *success* per barrier class (highest mean Teacher/Student "
             "class IoU, country diversity preferred), the three lowest-scoring tiles with >=5k barrier pixels "
             "(distinct countries) and the worst rare-class tile (*challenging*), the barrier-free tile with the "
             "most false positives, the largest Teacher/Student disagreement, and median-score (*typical*) tiles "
             "so that every test country appears. Successes are therefore best cases per class and are balanced "
             "by explicit failure cases; dataset-level accuracy is in the technical report, not here.", "",
             "## Files per example", "",
             "| file | content |", "|---|---|",
             "| `image.*` | original satellite tile (2048x2048 RGB) |",
             "| `gt_mask.png`, `gt_ids.png` | ground truth (palette colours / class IDs, 255 = ignore) |",
             "| `teacher_pred*.png`, `student_pred*.png` | predictions (colour / class IDs) |",
             "| `*_overlay.jpg` | classes blended onto the image (barrier pixels only) |",
             "| `*_errors.png` | white = correct, orange = wrong barrier class, red = missed, magenta = false positive, grey = ignore |",
             "| `comparison.png` | side-by-side figure with titles, scores and legend |",
             "| `metrics.json` | tile-level scores and GT class pixel counts |", "",
             "`overview_all_examples.png` shows all examples on one sheet; `examples.csv` lists them; "
             "`candidate_pool_scores.csv` lists every pool tile so the selection can be audited; "
             "`test_gt_class_pixels.csv` has GT class pixel counts for all test tiles.", "",
             "## Class colours", "", "| ID | class | RGB |", "|---|---|---|"]
    for k in sorted(palette.class_names):
        rgb = palette.colors[list(palette.color_to_class).index(k)]
        lines.append(f"| {k} | {palette.class_names[k]} | {tuple(int(x) for x in rgb)} |")
    lines += ["", "## Examples", "", "| # | category | country | GT barrier classes | Teacher tile mIoU | "
              "Student tile mIoU | note |", "|---|---|---|---|---|---|---|"]
    for e in table:
        cls = ", ".join(c for c in e["gt_class_pixels"] if c != "background") or "-"
        lines.append(f"| {e['index']:02d} | {e['category']} | {e['country']} | {cls} | "
                     f"{_f(e['teacher']['tile_fg_miou'])} | {_f(e['student']['tile_fg_miou'])} | {e['reason']} |")
    lines += ["", "Tile mIoU averages the IoU of the barrier classes present in this tile's ground truth; false "
              "positives show in the error maps and in barrier F1 / fp_px (metrics.json). It is not comparable "
              "with the dataset-level FG mIoU of the report."]
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

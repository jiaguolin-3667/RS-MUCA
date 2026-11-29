"""Pre-flight gate for Final Model V2 (DINOv3 ViT-L Teacher -> SegFormer-B3 Student, expanded unlabeled pool).

    .venv-final/bin/python scripts/check_final_v2_ready.py [--skip-gpu] [--skip-weights]

Exits non-zero (training must not start) unless:
  * the palette is verified and Teacher / Student use the same V2 split;
  * labeled.csv, val.csv, test.csv and train_mask_stats.csv are byte-identical to the V1 split (splits_full/);
  * every V1 unlabeled tile is still in the V2 unlabeled pool, new tiles come only from the verified
    extraction directory, and unlabeled.csv has no mask column;
  * every manifest file exists and is a 2048x2048 image (header check);
  * the five V1 countries are present in labeled, val, test and unlabeled;
  * no tile (global z17 coordinates) is in two splits, no val tile is 8-adjacent to a training tile,
    val spatial groups are disjoint from training groups, and no new tile touches a val or test tile;
  * both models start from the ORIGINAL pretrained weights (SHA-256 verified), never from a V1
    checkpoint, and every V2 output directory differs from the V1 directories;
  * a CUDA GPU is available and idle.
Writes outputs/final_v2_logs/readiness.json. (The V1 20/80 labeled-share check is intentionally dropped.)
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca.data import COUNTRIES, read_manifest  # noqa: E402
from rsmuca.palette import Palette  # noqa: E402
from rsmuca.utils import load_config, output_root, resolve_path, save_json  # noqa: E402

SIZE = 2048
V1_DIRS = {"teacher", "student", "student_b2", "final_teacher", "final_student"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-config", default="configs/final_v2_teacher.yaml")
    ap.add_argument("--student-config", default="configs/final_v2_student.yaml")
    ap.add_argument("--v1-splits", default="splits_full")
    ap.add_argument("--new-data-root", default="fulldata_v2_new")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--skip-weights", action="store_true")
    args = ap.parse_args()
    tcfg, scfg = load_config(args.teacher_config), load_config(args.student_config)
    errors, report = [], {}

    def check(ok: bool, msg: str):
        print(("  OK   " if ok else "  FAIL ") + msg, flush=True)
        if not ok:
            errors.append(msg)

    print("== palette / configs")
    pal = Palette.from_yaml(resolve_path(tcfg["paths"]["palette"]))
    check(pal.verified, f"palette verified ({pal.num_classes} classes)")
    check(tcfg["paths"]["splits_dir"] == scfg["paths"]["splits_dir"], "Teacher and Student use the same split")
    check(tcfg["paths"]["output_dir"] not in V1_DIRS and scfg["paths"]["output_dir"] not in V1_DIRS,
          f"V2 output dirs ({tcfg['paths']['output_dir']}, {scfg['paths']['output_dir']}) differ from V1 dirs")
    tck = scfg["teacher"]["checkpoint"]
    check(Path(tck).parts[0] == tcfg["paths"]["output_dir"],
          f"Student distils from the V2 Teacher ({tck})")
    for sec, cfg in (("teacher", tcfg["model"]), ("student", scfg["model"])):
        pre = str(cfg.get("pretrained") or "")
        check(pre.startswith(("pretrained_weights/", "pretrained/")) and not pre.endswith(".pt"),
              f"{sec} initialised from original pretrained weights ({pre}), not a trained checkpoint")
    es = [c["train"].get("early_stopping", {}) for c in (tcfg, scfg)]
    check(all(e.get("enabled") and e.get("patience_steps", 0) >= 4 * c["train"]["val_interval"]
              for e, c in zip(es, (tcfg, scfg))), "early stopping enabled with patience >= 4 validations")

    print("== V1 splits preserved")
    sd, v1 = resolve_path(tcfg["paths"]["splits_dir"]), resolve_path(args.v1_splits)
    for f in ("labeled.csv", "val.csv", "test.csv", "train_mask_stats.csv"):
        check((sd / f).is_file() and filecmp.cmp(sd / f, v1 / f, shallow=False), f"{f} byte-identical to {v1 / f}")
    man = {}
    for name in ("labeled", "unlabeled", "val", "test"):
        f = sd / f"{name}.csv"
        check(f.is_file(), f"{f} exists")
        man[name] = read_manifest(f) if f.is_file() else []
    check(bool(man["unlabeled"]) and "mask" not in man["unlabeled"][0], "unlabeled.csv has no mask column")
    v1_unl = {(r["country"], r["name"]) for r in read_manifest(v1 / "unlabeled.csv")}
    v2_unl = {(r["country"], r["name"]) for r in man["unlabeled"]}
    check(v1_unl <= v2_unl, f"all {len(v1_unl)} V1 unlabeled tiles kept in the V2 pool")
    new = [r for r in man["unlabeled"] if r.get("source") != "v1_unlabeled"]
    new_root = resolve_path(args.new_data_root).resolve()
    check(all(new_root in Path(r["image"]).resolve().parents for r in new),
          f"all {len(new)} new unlabeled tiles come from {new_root}")
    rep = sd / "new_data_report.json"
    if rep.is_file():
        rj = json.loads(rep.read_text())
        check(rj["accepted_new_tiles"] == len(new), f"new-data report agrees ({rj['accepted_new_tiles']} accepted)")
        report["new_data"] = {k: rj[k] for k in ("new_image_files", "accepted_new_tiles", "exclusion_reasons_first")}
    else:
        check(False, f"{rep} missing (run scripts/prepare_v2_data.py)")
    report["n_new_unlabeled"] = len(new)

    print("== files")
    root = resolve_path(tcfg["paths"]["data_root"]).resolve()
    bad_size, missing, outside = [], [], []
    for name, recs in man.items():
        for r in recs:
            for key in ("image", "mask"):
                if key not in r:
                    continue
                p = Path(r[key])
                rp = p.resolve()
                allowed = root in rp.parents or (name == "unlabeled" and key == "image" and new_root in rp.parents)
                if not allowed:
                    outside.append(str(p))
                if not p.is_file():
                    missing.append(str(p))
                    continue
                with Image.open(p) as im:
                    if im.size != (SIZE, SIZE):
                        bad_size.append(f"{p} {im.size}")
    check(not missing, f"all manifest files exist ({len(missing)} missing{': ' + missing[0] if missing else ''})")
    check(not bad_size, f"all images/masks are {SIZE}x{SIZE} ({len(bad_size)} wrong{': ' + bad_size[0] if bad_size else ''})")
    check(not outside, f"files only under {root} (+ new unlabeled under {new_root}) ({len(outside)} outside)")
    counts = {n: dict(Counter(r["country"] for r in recs)) for n, recs in man.items()}
    report["counts"] = counts
    for n, c in counts.items():
        check(all(c.get(k, 0) > 0 for k in COUNTRIES), f"{n}: all 5 V1 countries present {c}")
    nl, nu = len(man["labeled"]), len(man["unlabeled"])
    report["labeled_share"] = nl / (nl + nu)
    print(f"       labeled share of training tiles: {nl}/{nl + nu} = {nl / (nl + nu):.3f} (V1 0.200; not enforced)")

    print("== leakage (global z17 coordinates)")
    xy = lambda r: (int(r["x"]), int(r["y"]))  # noqa: E731
    sets = {n: {xy(r) for r in recs} for n, recs in man.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            check(not (sets[a] & sets[b]), f"no tile in both {a} and {b}")
    dup = sum(c - 1 for c in Counter(xy(r) for r in man["unlabeled"]).values() if c > 1)
    check(dup == 0, f"no duplicate coordinates inside the unlabeled pool ({dup})")
    train_xy = sets["labeled"] | sets["unlabeled"]
    nb = lambda p: [(p[0] + dx, p[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]  # noqa: E731
    adj = sum(1 for p in sets["val"] for q in nb(p) if q in train_xy)
    check(adj == 0, f"no val tile is 8-adjacent to a training tile ({adj} contacts)")
    groups_l = {r["group"] for n in ("labeled", "unlabeled") for r in man[n]}
    check(not (groups_l & {r["group"] for r in man["val"]}), "val spatial groups disjoint from training groups")
    new_xy = {xy(r) for r in new}
    adj_t = sum(1 for p in new_xy for q in nb(p) if q in sets["test"])
    check(adj_t == 0, f"no new tile is 8-adjacent to a test tile ({adj_t} contacts)")

    if not args.skip_weights:
        print("== pretrained weights")
        for sec, cfg in (("teacher", tcfg["model"]), ("student", scfg["model"])):
            d = resolve_path(cfg["pretrained"])
            src = d / "SOURCE.json"
            if not src.is_file():
                check(False, f"{sec}: {src} missing")
                continue
            meta = json.loads(src.read_text())
            files = [(meta["file"], meta["sha256"])]
            for extra in ("safetensors", "original"):
                if extra in meta:
                    files.append((meta[extra]["file"], meta[extra]["sha256"]))
            for fname, want in files:
                f = d / fname
                ok = f.is_file() and os.access(f, os.R_OK) and sha256(f) == want
                check(ok, f"{sec}: {meta['repo']}@{meta['revision'][:12]} {fname} sha256 verified")
            report[f"{sec}_pretrained"] = meta

    if not args.skip_gpu:
        print("== GPU")
        import torch
        check(torch.cuda.is_available(), "CUDA available")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            report["gpu"] = {"name": torch.cuda.get_device_name(0), "total_GB": total / 1e9, "free_GB": free / 1e9}
            print(f"       {report['gpu']}")
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            others = [l for l in q.splitlines() if l.strip() and l.split(",")[0].strip() != str(os.getpid())]
            check(not others, f"no other GPU process ({others})")

    report["errors"] = errors
    report["ok"] = not errors
    save_json(output_root() / "final_v2_logs" / "readiness.json", report)
    print(f"\n{'READY' if not errors else 'NOT READY'}: {len(errors)} failed check(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()

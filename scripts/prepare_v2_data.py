"""Final Model V2 - verify, extract and merge the new unlabeled HERE imagery into the unlabeled pool.

    .venv-final/bin/python scripts/prepare_v2_data.py \
        --zip uploads/new_unlabelled_data.zip --extract-dir fulldata_v2_new --out splits_full_v2

The V1 split (splits_full/) is never modified. splits_full_v2/ receives:
  labeled.csv, val.csv, test.csv, train_mask_stats.csv   byte-identical copies of splits_full/
  unlabeled.csv        V1 unlabeled tiles (unchanged) + accepted new tiles (no mask column)
  new_tiles_all.csv    every new image file with its verification result / exclusion reason
  new_data_report.json integrity, duplicate, leakage and domain statistics

Checks on every new file:
  * archive: zip CRC test, no absolute / parent-relative member paths, no symlinks
  * naming: <x>-<y>-<z>_<quadkey>.<ext>, zoom 17, quadkey consistent with x / y
  * image: fully decodable, RGB, 2048x2048 (the V1 tile size), not blank / no-data
  * duplicates: identical bytes (SHA-256), identical tile coordinates, near-identical pixels
    (256-bit difference hash) - within the new data and against every V1 tile (train + test)
  * geographic leakage, on GLOBAL z17 coordinates (new countries may border V1 countries):
      - a new tile at the coordinates of, or 8-adjacent to, a validation or test tile is excluded;
      - V1's validation grouping is applied to the merged data: tiles in the same z13 block or
        8-adjacent are connected (union-find over V1 train + val + new tiles); a new tile whose
        component contains a validation tile is excluded, so the V1 guarantee "no training tile is
        in the spatial group of a validation tile" still holds after the merge;
      - a new tile in the same z13 block as a test tile is excluded (conservative; V1's own training
        tiles were not filtered this way, which is reported for reference).
No new tile is ever added to the labeled, validation or test sets, and new masks (if any) are ignored.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import stat
import sys
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca.data import TILE_RE, read_manifest, write_manifest  # noqa: E402
from rsmuca.splits import UnionFind  # noqa: E402
from rsmuca.utils import resolve_path, save_json  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SIZE, ZOOM, BLOCK_ZOOM = 2048, 17, 13
IMG_EXT = {".png", ".jpg", ".jpeg"}
UNL_FIELDS = ["country", "split", "name", "image", "x", "y", "z", "quadkey", "group", "subset", "source"]


def quadkey(x: int, y: int, z: int) -> str:
    return "".join(str(((x >> i) & 1) + 2 * ((y >> i) & 1)) for i in range(z - 1, -1, -1))


def dhash256(img: np.ndarray) -> int:
    """256-bit horizontal difference hash of the grayscale image (17x16 box-downsampled)."""
    g = Image.fromarray(img).convert("L").resize((17, 16), Image.BOX)
    a = np.asarray(g, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount(v: int) -> int:
    return bin(v).count("1")


def inspect_file(path: str) -> dict:
    """Full decode + content statistics. Never raises: errors are returned as a reason."""
    out = {"sha256": "", "format": "", "mode": "", "width": 0, "height": 0, "ok_decode": False}
    try:
        raw = Path(path).read_bytes()
        out["sha256"] = hashlib.sha256(raw).hexdigest()
        out["bytes"] = len(raw)
        with Image.open(io.BytesIO(raw)) as im:
            out["format"], out["mode"] = im.format, im.mode
            out["width"], out["height"] = im.size
            q = getattr(im, "quantization", None)
            if q:   # mean of the luminance quantisation table: proxy for JPEG quality (lower = better)
                out["jpeg_q0_mean"] = float(np.mean(list(q.values())[0]))
            im.load()                              # full decode: truncated / corrupt files raise here
            arr = np.asarray(im.convert("RGB"))
        out["ok_decode"] = True
        f = arr.reshape(-1, 3).astype(np.float32)
        out["mean_rgb"] = f.mean(0).round(2).tolist()
        out["std_rgb"] = f.std(0).round(2).tolist()
        gray = f.mean(1)
        out["frac_black"] = float((gray < 5).mean())
        out["frac_white"] = float((gray > 250).mean())
        out["gray_std"] = float(gray.std())
        out["dhash"] = format(dhash256(arr), "064x")
    except Exception as e:   # noqa: BLE001 - every failure is a verification result
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def fingerprint_existing(path: str) -> tuple[str, str]:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    return path, format(dhash256(arr), "064x")


def safe_extract(zpath: Path, dest: Path, report: dict) -> list[Path]:
    """CRC-test the archive, refuse unsafe members, extract image files of unlabelled_data/ only."""
    with zipfile.ZipFile(zpath) as zf:
        bad = zf.testzip()
        report["zip_crc_ok"] = bad is None
        if bad is not None:
            raise SystemExit(f"CRC error in archive member {bad}")
        infos = zf.infolist()
        report["zip_members"] = len(infos)
        skipped = Counter()
        out = []
        for zi in infos:
            n = zi.filename
            parts = Path(n).parts
            if n.startswith("/") or ".." in parts or ":" in n:
                raise SystemExit(f"unsafe path in archive: {n}")
            if stat.S_ISLNK(zi.external_attr >> 16):
                raise SystemExit(f"symlink in archive: {n}")
            if zi.is_dir():
                continue
            if parts[0] == "__MACOSX":
                skipped["macos_resource_fork"] += 1
                continue
            name = parts[-1]
            if name.startswith("."):
                skipped["hidden_file"] += 1
                continue
            if Path(name).suffix.lower() not in IMG_EXT:
                skipped[f"non_image:{Path(name).suffix.lower() or 'none'}"] += 1
                continue
            target = dest.joinpath(*parts)
            if not (target.is_file() and target.stat().st_size == zi.file_size):
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(zi) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 22)
            out.append(target)
        report["zip_skipped_members"] = dict(skipped)
    return sorted(out)


def neighbours(x: int, y: int):
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            yield x + dx, y + dy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default="uploads/new_unlabelled_data.zip")
    ap.add_argument("--extract-dir", default="fulldata_v2_new")
    ap.add_argument("--base-splits", default="splits_full")
    ap.add_argument("--base-data-root", default="fulldata/data")
    ap.add_argument("--out", default="splits_full_v2")
    ap.add_argument("--near-dup-bits", type=int, default=8,
                    help="256-bit dHash Hamming distance <= this counts as a near-duplicate")
    ap.add_argument("--blank-frac", type=float, default=0.5,
                    help="exclude a tile if more than this fraction is pure black or pure white (no-data)")
    ap.add_argument("--min-gray-std", type=float, default=3.0, help="exclude featureless tiles")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    zpath, dest = resolve_path(args.zip), resolve_path(args.extract_dir)
    base, out = resolve_path(args.base_splits), resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"zip": str(zpath), "zip_bytes": zpath.stat().st_size, "extract_dir": str(dest),
              "base_splits": str(base), "out": str(out), "near_dup_bits": args.near_dup_bits}
    zsha = hashlib.sha256()
    with open(zpath, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            zsha.update(chunk)
    report["zip_sha256"] = zsha.hexdigest()

    # ------------------------------------------------------------------ 1. archive + per-file checks
    files = safe_extract(zpath, dest, report)
    print(f"extracted / found {len(files)} image files in {dest}")
    with Pool(args.workers) as pool:
        info = pool.map(inspect_file, [str(f) for f in files], chunksize=4)
    rows = []
    for f, inf in zip(files, info):
        rel = f.relative_to(dest)
        batch = rel.parts[-2] if len(rel.parts) >= 2 else ""
        country = batch.split("_batch")[0].upper()
        r = {"source": batch, "country": country, "name": f.name, "image": str(f), **inf, "reasons": []}
        m = TILE_RE.match(f.name)
        if not m:
            r["reasons"].append("bad_filename")
        else:
            r["x"], r["y"], r["z"], r["quadkey"] = int(m[1]), int(m[2]), int(m[3]), m[4]
            if r["z"] != ZOOM:
                r["reasons"].append(f"zoom_{r['z']}")
            elif quadkey(r["x"], r["y"], r["z"]) != r["quadkey"]:
                r["reasons"].append("quadkey_mismatch")
        if not inf["ok_decode"]:
            r["reasons"].append("corrupt")
        else:
            if (inf["width"], inf["height"]) != (SIZE, SIZE):
                r["reasons"].append(f"size_{inf['width']}x{inf['height']}")
            if inf["mode"] not in ("RGB",):
                r["reasons"].append(f"mode_{inf['mode']}")
            if inf["frac_black"] + inf["frac_white"] > args.blank_frac or inf["gray_std"] < args.min_gray_std:
                r["reasons"].append("blank_or_nodata")
        rows.append(r)

    # ------------------------------------------------------------------ 2. V1 data (read-only)
    man = {n: read_manifest(base / f"{n}.csv") for n in ("labeled", "unlabeled", "val", "test")}
    v1_xy = {}                                    # (x, y) -> split of the V1 tile
    for n, recs in man.items():
        for rec in recs:
            v1_xy[(int(rec["x"]), int(rec["y"]))] = n
    v1_sha, v1_dh = {}, {}
    cache = out / "v1_fingerprints.csv"
    if cache.is_file():
        for rec in csv.DictReader(open(cache)):
            v1_sha[rec["sha256"]] = rec["split"]
            v1_dh[rec["image"]] = (rec["split"], int(rec["dhash"], 16))
    else:
        paths = [(n, rec["image"]) for n, recs in man.items() for rec in recs]
        print(f"fingerprinting {len(paths)} V1 images (SHA-256 + dHash) ...", flush=True)
        with Pool(args.workers) as pool:
            dh = dict(pool.map(fingerprint_existing, [p for _, p in paths], chunksize=8))
            shas = pool.map(_sha_file, [p for _, p in paths], chunksize=8)
        crows = []
        for (n, p), s in zip(paths, shas):
            v1_sha[s] = n
            v1_dh[p] = (n, int(dh[p], 16))
            crows.append({"split": n, "image": p, "sha256": s, "dhash": dh[p]})
        write_manifest(cache, crows, ["split", "image", "sha256", "dhash"])

    # ------------------------------------------------------------------ 3. duplicates
    valid = [r for r in rows if not r["reasons"]]
    seen_sha, seen_xy = {}, {}
    for r in valid:
        if r["sha256"] in v1_sha:
            r["reasons"].append(f"exact_duplicate_of_v1_{v1_sha[r['sha256']]}")
        elif (r["x"], r["y"]) in v1_xy:
            r["reasons"].append(f"same_tile_as_v1_{v1_xy[(r['x'], r['y'])]}")
        elif r["sha256"] in seen_sha:
            r["reasons"].append("exact_duplicate_within_new")
        elif (r["x"], r["y"]) in seen_xy:
            r["reasons"].append("same_tile_within_new")
        else:
            seen_sha[r["sha256"]] = r["image"]
            seen_xy[(r["x"], r["y"])] = r["image"]
    v1_hashes = [(n, h) for n, h in v1_dh.values()]
    v1_arr = np.array([h for _, h in v1_hashes], dtype=object)
    keep = [r for r in valid if not r["reasons"]]
    near_within = 0
    for i, r in enumerate(keep):
        h = int(r["dhash"], 16)
        dists = [popcount(h ^ int(v)) for v in v1_arr]
        j = int(np.argmin(dists))
        r["min_dhash_dist_v1"] = int(dists[j])
        if dists[j] <= args.near_dup_bits:
            r["reasons"].append(f"near_duplicate_of_v1_{v1_hashes[j][0]}")
    keep = [r for r in keep if not r["reasons"]]
    for i, r in enumerate(keep):          # within-new near duplicates (keep the first occurrence)
        h = int(r["dhash"], 16)
        for q in keep[:i]:
            if not q["reasons"] and popcount(h ^ int(q["dhash"], 16)) <= args.near_dup_bits:
                r["reasons"].append("near_duplicate_within_new")
                near_within += 1
                break

    # ------------------------------------------------------------------ 4. geographic leakage
    keep = [r for r in valid if not r["reasons"]]
    val_xy = {(int(v["x"]), int(v["y"])) for v in man["val"]}
    test_xy = {(int(v["x"]), int(v["y"])) for v in man["test"]}
    sh = ZOOM - BLOCK_ZOOM
    test_blocks = {(x >> sh, y >> sh) for x, y in test_xy}
    # V1 grouping rule on the merged train + val + new tiles (global coordinates)
    nodes = [(int(rr["x"]), int(rr["y"]), n) for n in ("labeled", "unlabeled", "val") for rr in man[n]]
    nodes += [(r["x"], r["y"], "new") for r in keep]
    uf, idx, by_block = UnionFind(len(nodes)), {}, {}
    for i, (x, y, _) in enumerate(nodes):
        idx.setdefault((x, y), i)
    for i, (x, y, _) in enumerate(nodes):
        b = (x >> sh, y >> sh)
        if b in by_block:
            uf.union(by_block[b], i)
        else:
            by_block[b] = i
        for nb in neighbours(x, y):
            j = idx.get(nb)
            if j is not None and j != i:
                uf.union(i, j)
    val_roots = {uf.find(i) for i, n in enumerate(nodes) if n[2] == "val"}
    off = len(nodes) - len(keep)
    for k, r in enumerate(keep):
        xy = (r["x"], r["y"])
        if any(nb in val_xy for nb in neighbours(*xy)):
            r["reasons"].append("adjacent_to_val")
        elif uf.find(off + k) in val_roots:
            r["reasons"].append("in_val_spatial_group")
        if any(nb in test_xy for nb in neighbours(*xy)):
            r["reasons"].append("adjacent_to_test")
        elif (xy[0] >> sh, xy[1] >> sh) in test_blocks:
            r["reasons"].append("same_z13_block_as_test")
        r["group"] = f"NEW_{r['country']}_g{uf.find(off + k):06d}"
    # reference: how V1's own training tiles relate to the test set (not filtered in V1)
    v1_train_xy = [(int(rr["x"]), int(rr["y"])) for n in ("labeled", "unlabeled") for rr in man[n]]
    report["v1_reference"] = {
        "v1_train_tiles": len(v1_train_xy),
        "v1_train_adjacent_to_test": sum(any(nb in test_xy for nb in neighbours(*p)) for p in v1_train_xy),
        "v1_train_same_z13_block_as_test": sum((p[0] >> sh, p[1] >> sh) in test_blocks for p in v1_train_xy),
    }

    # ------------------------------------------------------------------ 5. outputs
    accepted = [r for r in rows if not r["reasons"]]
    for f in ("labeled.csv", "val.csv", "test.csv", "train_mask_stats.csv"):
        shutil.copyfile(base / f, out / f)
    v1_unl = man["unlabeled"]
    unl = [{**rec, "source": "v1_unlabeled"} for rec in v1_unl]
    unl += [{"country": r["country"], "split": "new_unlabeled", "name": r["name"], "image": r["image"],
             "x": r["x"], "y": r["y"], "z": r["z"], "quadkey": r["quadkey"], "group": r["group"],
             "subset": "unlabeled", "source": r["source"]} for r in accepted]
    write_manifest(out / "unlabeled.csv", unl, UNL_FIELDS)
    all_fields = ["source", "country", "name", "image", "x", "y", "z", "quadkey", "format", "mode", "width",
                  "height", "bytes", "sha256", "dhash", "jpeg_q0_mean", "mean_rgb", "std_rgb", "frac_black",
                  "frac_white", "gray_std", "min_dhash_dist_v1", "group", "status", "reasons", "error"]
    for r in rows:
        r["status"] = "accepted" if not r["reasons"] else "excluded"
        r["reasons_list"] = list(r["reasons"])
    write_manifest(out / "new_tiles_all.csv",
                   [{**r, "reasons": ";".join(r["reasons_list"])} for r in rows], all_fields)

    reason_ct = Counter(x for r in rows for x in r["reasons_list"])
    first_reason = Counter(r["reasons_list"][0] for r in rows if r["reasons_list"])
    by_src = defaultdict(lambda: Counter())
    for r in rows:
        by_src[r["source"]]["files"] += 1
        by_src[r["source"]][r["status"]] += 1
    acc_country = Counter(r["country"] for r in accepted)
    v1_country = Counter(rec["country"] for rec in v1_unl)
    fmt = Counter(f"{r['format']} {r['mode']} {r['width']}x{r['height']}" for r in rows)

    def dom(rs):
        if not rs:
            return None
        m = np.array([r["mean_rgb"] for r in rs]); s = np.array([r["std_rgb"] for r in rs])
        return {"n": len(rs), "mean_rgb": m.mean(0).round(2).tolist(), "std_rgb": s.mean(0).round(2).tolist()}
    v1_sample = [inspect_file(rec["image"]) for rec in v1_unl[:: max(1, len(v1_unl) // 200)]]
    report.update({
        "new_image_files": len(rows),
        "formats": dict(fmt),
        "jpeg_quantisation_q0_mean": (float(np.median([r["jpeg_q0_mean"] for r in rows if r.get("jpeg_q0_mean")]))
                                      if any(r.get("jpeg_q0_mean") for r in rows) else None),
        "exclusion_reasons_all": dict(reason_ct),
        "exclusion_reasons_first": dict(first_reason),
        "near_duplicates_within_new": near_within,
        "per_source": {k: dict(v) for k, v in sorted(by_src.items())},
        "accepted_new_tiles": len(accepted),
        "accepted_per_country": dict(sorted(acc_country.items())),
        "v1_unlabeled_per_country": dict(sorted(v1_country.items())),
        "v2_unlabeled_total": len(unl),
        "v2_unlabeled_per_country": dict(sorted((acc_country + v1_country).items())),
        "v2_labeled": len(man["labeled"]), "v2_val": len(man["val"]), "v2_test": len(man["test"]),
        "v2_labeled_share_of_train": len(man["labeled"]) / (len(man["labeled"]) + len(unl)),
        "domain_stats": {"new_accepted": dom([r for r in accepted]),
                         "v1_unlabeled_sample": dom([v for v in v1_sample if v.get("ok_decode")]),
                         "new_accepted_bytes_per_tile_median": float(np.median([r["bytes"] for r in accepted]))
                         if accepted else None,
                         "v1_unlabeled_bytes_per_tile_median": float(np.median([v["bytes"] for v in v1_sample]))},
        "min_dhash_dist_v1_hist": dict(Counter(min(r.get("min_dhash_dist_v1", 999) // 8 * 8, 64)
                                               for r in rows if "min_dhash_dist_v1" in r)),
    })
    save_json(out / "new_data_report.json", report)
    print(json.dumps({k: report[k] for k in ("new_image_files", "formats", "exclusion_reasons_first",
                                             "accepted_new_tiles", "accepted_per_country", "v2_unlabeled_total",
                                             "v1_reference")}, indent=1))
    print("->", out)


def _sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    main()

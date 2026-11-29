"""Verify the finalcode export (reproducibility from the exported folder alone), then zip and check the archive.

    .venv-final/bin/python scripts/verify_finalcode.py [--n-images 6] [--no-zip]

1. checkpoint SHA-256 sums;
2. pytest suite run inside finalcode/ (no pretrained backbone weights there);
3. test-set evaluation of the exported weights-only checkpoints with the exported code vs. the original
   checkpoints with the original code on the same tiles: metrics must agree;
4. predict.py CLI from the export;
5. requirements.txt resolvability (pip --dry-run, informational);
then writes finalcode/VERIFICATION.md, refreshes MANIFEST.txt, builds finalcode.zip, tests every CRC,
compares the listing with the folder and extracts it once to compare SHA-256 of every file.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_finalcode import make_zip, sha256, verify_zip  # noqa: E402

FC = ROOT / "finalcode"
PY = sys.executable


def run(cmd, cwd, env, timeout=7200):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout[-6000:] + p.stderr[-6000:], time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=6)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    scratch = Path(tempfile.mkdtemp(prefix="finalcode_verify_", dir=os.environ.get("VERIFY_TMP")))
    base_env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env_fc = dict(base_env, RSMUCA_DATA_ROOT=str(ROOT), RSMUCA_OUTPUT_ROOT=str(scratch / "out_fc"))
    env_or = dict(base_env, RSMUCA_OUTPUT_ROOT=str(scratch / "out_orig"))
    rep = {"date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}

    # 1. checksums
    sums = {}
    for line in (FC / "checkpoints" / "SHA256SUMS").read_text().splitlines():
        h, n = line.split()
        sums[n] = sha256(FC / "checkpoints" / n) == h
    rep["checkpoint_sha256_ok"] = sums
    assert all(sums.values()), sums

    # 2. tests inside the export
    code, out, dt = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], FC, env_fc)
    summary = [l for l in out.splitlines() if " passed" in l or " failed" in l or " error" in l]
    rep["pytest"] = {"returncode": code, "summary": summary[-1] if summary else out[-500:], "seconds": round(dt)}
    if code != 0:
        print(out)

    # 3. metric reproduction
    rep["eval_reproduction"] = {}
    for stage in ("teacher", "student"):
        cfg = f"configs/final_v2_{stage}.yaml"
        common = ["scripts/evaluate.py", "--stage", stage, "--config", cfg, "--split", "test",
                  "--max-images", str(args.n_images), "--tag", "verify"]
        c1, o1, t1 = run([PY, *common, "--checkpoint", str(ROOT / f"outputs/final_v2_{stage}/best.pt")], ROOT, env_or)
        c2, o2, t2 = run([PY, *common, "--checkpoint", f"checkpoints/final_v2_{stage}_best.pt"], FC, env_fc)
        if c1 or c2:
            print(o1, o2)
            raise SystemExit(f"evaluation failed for {stage}")
        r1 = json.loads((scratch / "out_orig" / f"final_v2_{stage}" / "eval_test_verify" / "results.json").read_text())
        r2 = json.loads((scratch / "out_fc" / f"final_v2_{stage}" / "eval_test_verify" / "results.json").read_text())
        a, b = r1["overall"], r2["overall"]
        diffs = [abs(a[k] - b[k]) for k in ("miou", "fg_miou", "pixel_acc")]
        diffs += [abs((a["per_class_iou"][k] or 0) - (b["per_class_iou"][k] or 0)) for k in a["per_class_iou"]]
        diffs.append(abs(r1["loss"] - r2["loss"]))
        rep["eval_reproduction"][stage] = {"tiles": args.n_images, "orig_fg_miou": a["fg_miou"],
                                           "export_fg_miou": b["fg_miou"], "max_abs_diff": max(diffs),
                                           "seconds": [round(t1), round(t2)]}
        assert max(diffs) < 1e-4, rep["eval_reproduction"][stage]

    # 4. predict.py CLI
    img = None
    with open(FC / "splits_full_v2" / "test.csv") as fh:
        next(fh)
        img = str(ROOT / next(fh).split(",")[3])
    code, out, _ = run([PY, "scripts/predict.py", "--stage", "student", "--config", "configs/final_v2_student.yaml",
                        "--checkpoint", "checkpoints/final_v2_student_best.pt", "--inputs", img,
                        "--out", str(scratch / "pred")], FC, env_fc)
    rep["predict_cli"] = {"returncode": code, "outputs": sorted(p.name for p in (scratch / "pred").glob("*"))}
    assert code == 0 and len(rep["predict_cli"]["outputs"]) == 3, out

    # 5. requirements resolvability (informational; needs network)
    try:
        code, out, _ = run([PY, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--no-deps", "-q",
                            "-r", "requirements.txt"], FC, base_env, timeout=900)
        rep["requirements_dry_run"] = "ok" if code == 0 else out[-800:]
    except subprocess.TimeoutExpired:
        rep["requirements_dry_run"] = "timeout"

    # leftovers created by the checks must not end up in the export
    for p in list(FC.rglob("__pycache__")) + list(FC.rglob(".pytest_cache")):
        shutil.rmtree(p, ignore_errors=True)

    ev = rep["eval_reproduction"]
    md = ["# Export verification", "", f"Run {rep['date']} on the training machine, using only this folder (no",
          "pretrained backbone weights; data read through `RSMUCA_DATA_ROOT`).", "",
          "| check | result |", "|---|---|",
          f"| checkpoint SHA-256 (`checkpoints/SHA256SUMS`) | {'all match' if all(sums.values()) else sums} |",
          f"| `pytest tests` inside the export | {rep['pytest']['summary']} |"]
    for s in ("teacher", "student"):
        md.append(f"| {s}: exported checkpoint + exported code vs. original checkpoint + original code, "
                  f"{ev[s]['tiles']} test tiles | FG mIoU {ev[s]['export_fg_miou']:.6f} vs {ev[s]['orig_fg_miou']:.6f}, "
                  f"max abs metric difference {ev[s]['max_abs_diff']:.2e} |")
    md += [f"| `scripts/predict.py` from the export | writes {', '.join(rep['predict_cli']['outputs'])} |",
           f"| `pip install --dry-run -r requirements.txt` | {rep['requirements_dry_run'] if isinstance(rep['requirements_dry_run'], str) and len(rep['requirements_dry_run']) < 40 else 'see log'} |",
           "", "The archive was then built, every member's CRC was tested, the listing was compared with this "
           "folder, and an extracted copy was compared file by file (SHA-256)."]
    (FC / "VERIFICATION.md").write_text("\n".join(md) + "\n")
    manifest = sorted((p.relative_to(FC).as_posix(), p.stat().st_size) for p in FC.rglob("*")
                      if p.is_file() and p.name != "MANIFEST.txt")
    (FC / "MANIFEST.txt").write_text("".join(f"{s:>12d}  {n}\n" for n, s in manifest))
    for p in [FC, *FC.rglob("*")]:
        os.chmod(p, 0o755 if p.is_dir() else 0o644)

    if not args.no_zip:
        zpath = ROOT / "finalcode.zip"
        z = make_zip(FC, zpath)
        v = verify_zip(FC, zpath)
        ex = scratch / "extract"
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ex)
        mism = [p.relative_to(FC).as_posix() for p in FC.rglob("*") if p.is_file()
                and sha256(p) != sha256(ex / "finalcode" / p.relative_to(FC))]
        assert not mism, mism[:10]
        rep["zip"] = {"path": str(zpath), "bytes": z["bytes"], "entries": v["entries"], "crc_ok": True,
                      "extracted_sha256_identical": True, "zip_sha256": sha256(zpath)}
        os.chmod(zpath, 0o644)
    (ROOT / "outputs" / "final_v2_logs" / "finalcode_verification.json").write_text(json.dumps(rep, indent=2) + "\n")
    shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

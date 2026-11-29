"""Fill the AUTO blocks of FINAL_MODEL_REPORT.md (the final-model technical report shipped as
finalcode/TECHNICAL_REPORT.md) from the result files. It only reports the final delivered models
(outputs/final_v2_teacher, outputs/final_v2_student) and the earlier SegFormer B5 / B0 / B2 baselines.

    .venv-final/bin/python scripts/render_final_report.py [--doc FINAL_MODEL_REPORT.md]

Missing inputs are rendered as "pending"; text outside the markers is never touched.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_v2_doc_results as R  # noqa: E402  (shared helpers: jload, jl, table, f4, block_training, ...)

ROOT, OUT, SPL = R.ROOT, R.OUT, R.SPL
T, S = R.T2, R.S2
CLASSES, SHORT, COUNTRIES, PENDING = R.CLASSES, R.SHORT, R.COUNTRIES, R.PENDING
table, f4, jload = R.table, R.f4, R.jload
TEACHER, STUDENT = "DINOv3 ViT-L/16 Teacher", "SegFormer-B3 Student"


def block_data():
    rep = jload(SPL / "new_data_report.json")
    if not rep:
        return PENDING
    s = [f"Archive `{Path(rep['zip']).name}`: {rep['zip_bytes'] / 1e9:.2f} GB, SHA-256 `{rep['zip_sha256'][:16]}…`, "
         f"CRC test {'passed' if rep['zip_crc_ok'] else 'FAILED'}, {rep['zip_members']} members. Image files: "
         f"**{rep['new_image_files']}**; formats: " + ", ".join(f"{k} ({v})" for k, v in rep["formats"].items())
         + (f"; median JPEG luminance quantisation-table mean {rep['jpeg_quantisation_q0_mean']:.2f} (≈ quality 90)."
            if rep.get("jpeg_quantisation_q0_mean") else "."), ""]
    s.append("**Verification outcome per source directory**\n")
    rows = [[k, v.get("files", 0), v.get("accepted", 0), v.get("excluded", 0)] for k, v in rep["per_source"].items()]
    rows.append(["**Total**", rep["new_image_files"], rep["accepted_new_tiles"],
                 rep["new_image_files"] - rep["accepted_new_tiles"]])
    s.append(table(["Source directory", "Image files", "Accepted", "Excluded"], rows))
    s.append("\n**Exclusion reasons** (first failing check per file; all reasons per file in "
             "`splits_full_v2/new_tiles_all.csv`)\n")
    allr = rep["exclusion_reasons_all"]
    s.append(table(["Reason", "Files (first reason)", "Files (any reason)"],
                   [[k.replace("v1_", "existing_"), v, allr.get(k, v)]
                    for k, v in sorted(rep["exclusion_reasons_first"].items(), key=lambda x: -x[1])] or [["none", 0, 0]]))
    s.append("\n**Unlabeled training pool per country**\n")
    v1u, acc, v2u = rep["v1_unlabeled_per_country"], rep["accepted_per_country"], rep["v2_unlabeled_per_country"]
    cs = sorted(set(v2u), key=lambda c: (c not in COUNTRIES, COUNTRIES.index(c) if c in COUNTRIES else 0, c))
    rows = [[c, v1u.get(c, 0), acc.get(c, 0), v2u.get(c, 0)] for c in cs]
    rows.append(["**Total**", sum(v1u.values()), rep["accepted_new_tiles"], rep["v2_unlabeled_total"]])
    s.append(table(["Country", "Original delivery", "New delivery (accepted)", "Unlabeled pool"], rows))
    s.append(f"\nLabeled {rep['v2_labeled']} · unlabeled {rep['v2_unlabeled_total']} · validation {rep['v2_val']} · "
             f"test {rep['v2_test']}. Labeled share of training tiles: **{rep['v2_labeled_share_of_train']:.3f}**.")
    rd = jload(OUT / "final_v2_logs" / "readiness.json")
    if rd:
        s.append(f"\nReadiness gate (`scripts/check_final_v2_ready.py`): **{'passed' if rd['ok'] else 'FAILED'}**, "
                 f"{len(rd['errors'])} failed checks.")
    return "\n".join(s)


def block_valhist():
    v = {k: {r["step"]: r for r in R._val(d)} for k, d in (("T", T), ("S", S))}
    if not v["T"]:
        return PENDING
    steps = sorted(set(v["T"]) | set(v["S"]))
    rows = [[f"{st:,}"] + [f4(v[k][st]["fg_miou"]) if st in v[k] else "—" for k in ("T", "S")] for st in steps]
    s = [table(["Step", "Teacher val FG mIoU", "Student val FG mIoU"], rows)]
    best = []
    for name, k in ((TEACHER, "T"), (STUDENT, "S")):
        if v[k]:
            b = max(v[k].values(), key=lambda r: r["fg_miou"])
            best.append([name, f"{b['step']:,}", f4(b["fg_miou"]), f4(b["miou"])] +
                        [f4(b["per_class_iou"][c]) for c in CLASSES[1:]] +
                        [f4(b["per_country_fg_miou"][c]) for c in COUNTRIES])
    s.append("\nBest checkpoint on validation (729 tiles):\n")
    s.append(table(["Model", "Step", "FG mIoU", "mIoU"] + SHORT[1:] + COUNTRIES, best))
    return "\n".join(s)


def block_test():
    t, st = R._res(T), R._res(S)
    if not (t or st):
        return PENDING
    s = ["#### Full 857-tile test set\n"]
    rows, crow = R._acc_rows([(f"**{TEACHER}**", t), (f"**{STUDENT}**", st)])
    s.append(table(["Model", "Best step", "mIoU", "FG mIoU", "Pixel acc."] + SHORT, rows))
    s.append("\nPer-country FG mIoU (full test):\n")
    s.append(table(["Model"] + COUNTRIES + ["Overall"], crow))
    if t and st:
        ot, os_ = t["overall"], st["overall"]
        s.append(f"\nStudent retention of the Teacher's test FG mIoU: **{100 * os_['fg_miou'] / ot['fg_miou']:.1f}%** "
                 f"({os_['fg_miou']:.4f} / {ot['fg_miou']:.4f}).")
    s.append("\n#### Comparison with the earlier baselines (214-tile test set; tunnel wall absent → N/A)\n")
    prev = [("SegFormer-B5 Teacher (baseline)", jload(OUT / "teacher/eval_test/results.json")),
            ("SegFormer-B0 Student (baseline)", jload(OUT / "student/eval_test/results.json")),
            ("SegFormer-B2 Student (baseline)", jload(OUT / "student_b2/eval_test/results.json")),
            (f"**{TEACHER}**", R._res(T, "prev_test")), (f"**{STUDENT}**", R._res(S, "prev_test"))]
    rows, crow = R._acc_rows(prev)
    s.append(table(["Model", "Best step", "mIoU", "FG mIoU", "Pixel acc."] + SHORT, rows))
    s.append("\nPer-country FG mIoU (214-tile test set):\n")
    s.append(table(["Model"] + COUNTRIES + ["Overall"], crow))
    return "\n".join(s)


def block_eff():
    f = OUT / "final_v2_efficiency" / "teacher_student_benchmark.csv"
    if not f.is_file():
        return PENDING
    b = pd.read_csv(f)
    b = b[b["stage"].astype(str).str.startswith("final_v2_")]
    if b.empty:
        return PENDING
    name = {"final_v2_teacher": TEACHER, "final_v2_student": STUDENT}
    rows = [[name.get(r["stage"], r["model"]), r["precision"], f"{r['params_M']:.3f} M",
             (f"{r['latency_ms_per_image']:.2f} ± {r['latency_ms_std']:.2f}" if r["status"] == "ok" else r["status"]),
             r["checkpoint_step"]] for _, r in b.iterrows()]
    s = [table(["Model", "Precision", "Params", "Latency (ms / 2048² tile)", "Ckpt step"], rows)]
    ok = b[b["status"] == "ok"]
    out = []
    for prec in ok["precision"].unique():
        p = ok[ok["precision"] == prec].set_index("stage")
        if {"final_v2_teacher", "final_v2_student"} <= set(p.index):
            tt, ss = p.loc["final_v2_teacher"], p.loc["final_v2_student"]
            out.append([prec, f"{tt['params_M'] / ss['params_M']:.1f}×",
                        f"{tt['latency_ms_per_image'] / ss['latency_ms_per_image']:.2f}×"])
    if out:
        s.append("\nStudent vs Teacher:\n")
        s.append(table(["Precision", "Parameter reduction", "Speed-up"], out))
    s.append(f"\nMeasured {b['date'].iloc[0]} – {b['date'].iloc[-1]} UTC on {b['gpu'].iloc[0]}, torch {b['torch'].iloc[0]}.")
    return "\n".join(s)


def block_timing():
    f = OUT / "final_v2_logs" / "run_final_v2.out"
    if not f.is_file():
        return PENDING
    lines = [l.rstrip() for l in f.read_text().splitlines()
             if re.match(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]", l)
             and not re.search(r"V1|v1_|final_teacher|final_student\b|final_student[^_]|PROTECT", l)]
    return "```\n" + "\n".join(lines[-60:]) + "\n```"


BLOCKS = {"DATA": block_data, "TRAINING": R.block_training, "VALHIST": block_valhist,
          "DYNAMICS": R.block_dynamics, "TEST": block_test, "EFFICIENCY": block_eff, "TIMING": block_timing}


def render(doc_path: Path) -> str:
    doc = doc_path.read_text()
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- AUTO:{name}:BEGIN -->\n)(.*?)(\n<!-- AUTO:{name}:END -->)", re.S)
        if not pat.search(doc):
            continue
        try:
            body = fn()
        except Exception as e:  # noqa: BLE001
            body = f"_Rendering failed ({type(e).__name__}: {e})._"
        doc = pat.sub(lambda m: m.group(1) + body + m.group(3), doc)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=str(ROOT / "FINAL_MODEL_REPORT.md"))
    a = ap.parse_args()
    p = Path(a.doc)
    p.write_text(render(p))
    print("updated", p)


if __name__ == "__main__":
    main()

"""Fill the auto-generated blocks of FINAL_MODEL_V2_DOCUMENTATION.md from the V2 artifacts.

    .venv-final/bin/python scripts/render_v2_doc_results.py

Every block between `<!-- AUTO:<NAME>:BEGIN -->` and `<!-- AUTO:<NAME>:END -->` is regenerated from
files on disk (split manifests, new-data report, train logs, TRAINING_COMPLETE.json, test results,
efficiency CSVs, pipeline log). Missing inputs are rendered as "pending", so the script can run at any
time; the notebook runs it as its last cell. Text outside the markers is never touched.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOC = ROOT / "FINAL_MODEL_V2_DOCUMENTATION.md"
T2, S2, T1, S1 = (OUT / d for d in ("final_v2_teacher", "final_v2_student", "final_teacher", "final_student"))
SPL = ROOT / "splits_full_v2"
CLASSES = ["background", "guardrail", "double_guardrail", "jersey_barrier", "wall_flat", "tunnel_wall",
           "overpass_fence", "unknown_barrier"]
SHORT = ["Bkg", "Guardrail", "Double gr.", "Jersey", "Flat wall", "Tunnel", "Overpass fence", "Unknown"]
COUNTRIES = ["DEU", "AUT", "BEL", "FRA", "NLD"]
PENDING = "_Pending: produced automatically when the corresponding pipeline stage finishes._"


def f4(v):
    return "N/A" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:.4f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def jl(path):
    return [json.loads(l) for l in open(path)] if path.is_file() else []


def jload(path):
    return json.loads(path.read_text()) if path.is_file() else None


# --------------------------------------------------------------------------- blocks
def block_data():
    rep = jload(SPL / "new_data_report.json")
    if not rep:
        return PENDING
    s = [f"Archive `{Path(rep['zip']).name}`: {rep['zip_bytes'] / 1e9:.2f} GB, SHA-256 `{rep['zip_sha256'][:16]}…`, "
         f"CRC test {'passed' if rep['zip_crc_ok'] else 'FAILED'}, {rep['zip_members']} members. Skipped non-image members: "
         + ", ".join(f"{k} {v}" for k, v in rep["zip_skipped_members"].items()) + ".",
         f"Image files: **{rep['new_image_files']}**; formats: "
         + ", ".join(f"{k} ({v})" for k, v in rep["formats"].items())
         + (f"; median JPEG luminance quantisation-table mean {rep['jpeg_quantisation_q0_mean']:.2f} (≈ quality 90)."
            if rep.get("jpeg_quantisation_q0_mean") else "."), ""]
    s.append("**Verification outcome per source directory**\n")
    rows = [[k, v.get("files", 0), v.get("accepted", 0), v.get("excluded", 0)] for k, v in rep["per_source"].items()]
    rows.append(["**Total**", rep["new_image_files"], rep["accepted_new_tiles"], rep["new_image_files"] - rep["accepted_new_tiles"]])
    s.append(table(["Source directory", "Image files", "Accepted", "Excluded"], rows))
    s.append("\n**Exclusion reasons** (first failing check per file; all reasons per file in `splits_full_v2/new_tiles_all.csv`)\n")
    allr = rep["exclusion_reasons_all"]
    s.append(table(["Reason", "Files (first reason)", "Files (any reason)"],
                   [[k, v, allr.get(k, v)] for k, v in sorted(rep["exclusion_reasons_first"].items(), key=lambda x: -x[1])]
                   or [["none", 0, 0]]))
    ref = rep["v1_reference"]
    s.append(f"\nFor reference, V1's own training tiles were not filtered against the test set: {ref['v1_train_adjacent_to_test']} "
             f"of {ref['v1_train_tiles']} V1 training tiles are 8-adjacent to a test tile and {ref['v1_train_same_z13_block_as_test']} "
             "share a z13 block with one. The V2 filter for new tiles is therefore stricter than the V1 split.")
    d = rep["domain_stats"]
    if d.get("new_accepted"):
        s.append(f"\nMean tile RGB: new accepted {d['new_accepted']['mean_rgb']} (per-tile std {d['new_accepted']['std_rgb']}); "
                 f"V1 unlabeled sample of {d['v1_unlabeled_sample']['n']} tiles {d['v1_unlabeled_sample']['mean_rgb']} "
                 f"(std {d['v1_unlabeled_sample']['std_rgb']}). Median file size {d['new_accepted_bytes_per_tile_median'] / 1e6:.2f} MB "
                 f"(JPEG) vs {d['v1_unlabeled_bytes_per_tile_median'] / 1e6:.2f} MB (V1 PNG).")
    s.append("\n**V2 training pool** (labeled / validation / test unchanged from V1)\n")
    v1u, acc, v2u = rep["v1_unlabeled_per_country"], rep["accepted_per_country"], rep["v2_unlabeled_per_country"]
    cs = sorted(set(v2u), key=lambda c: (c not in COUNTRIES, COUNTRIES.index(c) if c in COUNTRIES else 0, c))
    rows = [[c, v1u.get(c, 0), acc.get(c, 0), v2u.get(c, 0)] for c in cs]
    rows.append(["**Total**", sum(v1u.values()), rep["accepted_new_tiles"], rep["v2_unlabeled_total"]])
    s.append(table(["Country", "V1 unlabeled", "New accepted", "V2 unlabeled"], rows))
    s.append(f"\nLabeled {rep['v2_labeled']} · unlabeled {rep['v2_unlabeled_total']} · validation {rep['v2_val']} · test {rep['v2_test']}. "
             f"Labeled share of training tiles: **{rep['v2_labeled_share_of_train']:.3f}** (V1: 0.200; the 20/80 ratio is no longer enforced).")
    rd = jload(OUT / "final_v2_logs" / "readiness.json")
    if rd:
        s.append(f"\nReadiness gate (`scripts/check_final_v2_ready.py`, `outputs/final_v2_logs/readiness.json`): "
                 f"**{'passed' if rd['ok'] else 'FAILED'}**, {len(rd['errors'])} failed checks.")
    return "\n".join(s)


def _val(stage_dir):
    return [r for r in jl(stage_dir / "train_log.jsonl") if r["kind"] == "val"]


def block_training():
    s = []
    for name, d in (("Teacher", T2), ("Student", S2)):
        tc = jload(d / "TRAINING_COMPLETE.json")
        if not tc:
            s.append(f"**{name}:** " + PENDING)
            continue
        es = tc.get("early_stop")
        s.append(f"**{name}:** best step **{tc['best_step']:,}**, best val FG mIoU **{tc['best_val_fg_miou']:.4f}**, "
                 f"last step {tc['last_step']:,} of {tc['scheduled_steps']:,} scheduled; "
                 + (f"early-stopped at step {es['stopped_at_step']:,} (last significant gain at step "
                    f"{es['last_significant_improvement_step']:,})." if tc.get("early_stopped") else "ran the full schedule (no early stop)."))
        skips = sum(1 for r in jl(d / "train_log.jsonl") if r["kind"] == "skip")
        s.append(f"  Non-finite steps skipped: {skips}.")
    t = []
    for d in (T2, S2):
        recs = [r for r in jl(d / "train_log.jsonl") if r["kind"] == "train"]
        if recs:
            t.append((recs[0]["time"], recs[-1]["time"]))
    if t:
        s.append("")
        s.append("Training wall-clock (first → last logged step, incl. validations): " + "; ".join(
            f"{n} {a} → {b}" for n, (a, b) in zip(("Teacher", "Student"), t)))
    return "\n".join(s)


def block_valhist():
    v = {k: {r["step"]: r["fg_miou"] for r in _val(d)} for k, d in
         (("T1", T1), ("T2", T2), ("S1", S1), ("S2", S2))}
    if not v["T2"]:
        return PENDING
    steps = sorted(set().union(*[set(x) for x in v.values()]))
    rows = [[f"{st:,}"] + [f4(v[k].get(st)) if st in v[k] else "—" for k in ("T1", "T2", "S1", "S2")] for st in steps]
    s = [table(["Step", "Teacher V1", "Teacher V2", "Student V1", "Student V2"], rows)]
    best = []
    for name, d in (("Teacher V1", T1), ("Teacher V2", T2), ("Student V1", S1), ("Student V2", S2)):
        vals = _val(d)
        if vals:
            b = max(vals, key=lambda r: r["fg_miou"])
            best.append([name, f"{b['step']:,}", f4(b["fg_miou"]), f4(b["miou"])] +
                        [f4(b["per_class_iou"][c]) for c in CLASSES[1:]] +
                        [f4(b["per_country_fg_miou"][c]) for c in COUNTRIES])
    s.append("\nBest checkpoint on validation (729 tiles):\n")
    s.append(table(["Model", "Step", "FG mIoU", "mIoU"] + SHORT[1:] + COUNTRIES, best))
    return "\n".join(s)


def block_dynamics():
    s = []
    for name, d, cols in (("Teacher", T2, ["total", "ce", "dice", "grad_norm"]),
                          ("Student", S2, ["total", "sup", "pseudo", "kd", "feat", "cons", "msuc", "ctsa",
                                           "s_lambda_cons", "s_pseudo_conf_frac"])):
        recs = [r for r in jl(d / "train_log.jsonl") if r["kind"] == "train"]
        if not recs:
            s.append(f"**{name}:** {PENDING}")
            continue
        df = pd.DataFrame(recs).drop_duplicates("step", keep="last").set_index("step")
        last = int(df.index.max())
        edges = [0, 500, 2000] + list(range(4000, last + 4000, 4000))
        edges = sorted(set(e for e in edges if e < last)) + [last]
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            w = df[(df.index > a) & (df.index <= b)]
            if len(w):
                rows.append([f"{a + 1:,}–{b:,}"] + [f"{w[c].mean():.3f}" if c in w else "—" for c in cols])
        hdr = ["Steps"] + [c.replace("s_lambda_cons", "λ(t)").replace("s_pseudo_conf_frac", "conf. frac.") for c in cols]
        s.append(f"**{name}** (window means of the logged 20-step averages)\n\n" + table(hdr, rows) + "\n")
    return "\n".join(s)


def _res(d, tag=""):
    return jload(d / ("eval_test" + ("_" + tag if tag else "")) / "results.json")


def _acc_rows(models):
    rows, crow = [], []
    for name, r in models:
        if not r:
            rows.append([name] + ["pending"] * 11); crow.append([name] + ["pending"] * 6); continue
        o = r["overall"]
        rows.append([name, f"{r.get('step'):,}", f4(o["miou"]), f4(o["fg_miou"]), f4(o["pixel_acc"])] +
                    [f4(o["per_class_iou"][c]) for c in CLASSES])
        crow.append([name] + [f4(r["per_country"][c]["fg_miou"]) for c in COUNTRIES] + [f4(o["fg_miou"])])
    return rows, crow


def block_test():
    if not _res(S2):
        if not _res(T2):
            return PENDING
    s = ["#### Full 857-tile test set (V1 vs V2)\n"]
    full = [("DINOv3 Teacher V1", _res(T1)), ("**DINOv3 Teacher V2**", _res(T2)),
            ("B3 Student V1", _res(S1)), ("**B3 Student V2**", _res(S2))]
    rows, crow = _acc_rows(full)
    s.append(table(["Model", "Best step", "mIoU", "FG mIoU", "Pixel acc."] + SHORT, rows))
    s.append("\nPer-country FG mIoU (full test):\n")
    s.append(table(["Model"] + [f"{c}" for c in COUNTRIES] + ["Overall"], crow))
    dl = []
    for n, a, b in (("Teacher", _res(T2), _res(T1)), ("Student", _res(S2), _res(S1))):
        if a and b:
            oa, ob = a["overall"], b["overall"]
            dl.append([f"{n} V2 − V1", f"{oa['miou'] - ob['miou']:+.4f}", f"{oa['fg_miou'] - ob['fg_miou']:+.4f}"] +
                      [("N/A" if oa["per_class_iou"][c] is None or ob["per_class_iou"][c] is None
                        else f"{oa['per_class_iou'][c] - ob['per_class_iou'][c]:+.4f}") for c in CLASSES[1:]] +
                      [f"{a['per_country'][c]['fg_miou'] - b['per_country'][c]['fg_miou']:+.4f}" for c in COUNTRIES])
    if dl:
        s.append("\nDifference V2 − V1 (full test):\n")
        s.append(table(["", "mIoU", "FG mIoU"] + SHORT[1:] + COUNTRIES, dl))
    r = []
    for n, t, st in (("V1", _res(T1), _res(S1)), ("V2", _res(T2), _res(S2))):
        if t and st:
            r.append([n, f4(t["overall"]["fg_miou"]), f4(st["overall"]["fg_miou"]),
                      f"{100 * st['overall']['fg_miou'] / t['overall']['fg_miou']:.1f}%"])
    if r:
        s.append("\nStudent retention of Teacher FG mIoU (full test):\n")
        s.append(table(["", "Teacher FG mIoU", "Student FG mIoU", "Retention"], r))
    s.append("\n#### Previous 214-tile test set (like-for-like with B5 / B0 / B2; tunnel wall absent → N/A)\n")
    prev = [("SegFormer-B5 Teacher (prev.)", jload(OUT / "teacher/eval_test/results.json")),
            ("SegFormer-B0 Student (prev.)", jload(OUT / "student/eval_test/results.json")),
            ("SegFormer-B2 Student (prev.)", jload(OUT / "student_b2/eval_test/results.json")),
            ("DINOv3 Teacher V1", _res(T1, "prev_test")), ("B3 Student V1", _res(S1, "prev_test")),
            ("**DINOv3 Teacher V2**", _res(T2, "prev_test")), ("**B3 Student V2**", _res(S2, "prev_test"))]
    rows, crow = _acc_rows(prev)
    s.append(table(["Model", "Best step", "mIoU", "FG mIoU", "Pixel acc."] + SHORT, rows))
    s.append("\nPer-country FG mIoU (previous 214-tile test set):\n")
    s.append(table(["Model"] + COUNTRIES + ["Overall"], crow))
    return "\n".join(s)


def block_eff():
    f = OUT / "final_v2_efficiency" / "teacher_student_benchmark.csv"
    if not f.is_file():
        return PENDING
    b = pd.read_csv(f)
    rows = [[r["model"], r["precision"], f"{r['params_M']:.3f} M", (f"{r['latency_ms_per_image']:.2f} ± {r['latency_ms_std']:.2f}"
             if r["status"] == "ok" else r["status"]), r["checkpoint_step"], r["sm_clock_MHz_start"], r["temp_C_start"]]
            for _, r in b.iterrows()]
    s = [table(["Model", "Precision", "Params", "Latency (ms / 2048² tile)", "Ckpt step", "SM MHz at start", "°C at start"], rows)]
    c = OUT / "final_v2_efficiency" / "teacher_vs_student_efficiency.csv"
    if c.is_file():
        cc = pd.read_csv(c)
        s.append("\n" + table(["Teacher", "Student", "Precision", "Param reduction", "Speed-up"],
                              [[r["teacher_model"], r["student_model"], r["precision"], f"{r['param_reduction_x']}×",
                                f"{r['speedup_x']}×"] for _, r in cc.iterrows()]))
    s.append(f"\nMeasured {b['date'].iloc[0]} – {b['date'].iloc[-1]} UTC on {b['gpu'].iloc[0]}, torch {b['torch'].iloc[0]}, "
             "all four models in one session with 60 s cool-downs.")
    return "\n".join(s)


def block_timing():
    f = OUT / "final_v2_logs" / "run_final_v2.out"
    if not f.is_file():
        return PENDING
    lines = [l.rstrip() for l in f.read_text().splitlines() if re.match(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]", l)]
    return "```\n" + "\n".join(lines[-60:]) + "\n```"


BLOCKS = {"DATA": block_data, "TRAINING": block_training, "VALHIST": block_valhist, "DYNAMICS": block_dynamics,
          "TEST": block_test, "EFFICIENCY": block_eff, "TIMING": block_timing}


def main():
    doc = DOC.read_text()
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- AUTO:{name}:BEGIN -->\n)(.*?)(\n<!-- AUTO:{name}:END -->)", re.S)
        if not pat.search(doc):
            print(f"marker AUTO:{name} not found", file=sys.stderr)
            continue
        try:
            body = fn()
        except Exception as e:  # noqa: BLE001 - never break the pipeline on a rendering problem
            body = f"_Rendering failed ({type(e).__name__}: {e}); see the source files listed below._"
        doc = pat.sub(lambda m: m.group(1) + body + m.group(3), doc)
    DOC.write_text(doc)
    print("updated", DOC)


if __name__ == "__main__":
    main()

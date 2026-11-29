"""Generate train_final_v2.ipynb (Final Model V2: DINOv3 ViT-L Teacher -> SegFormer-B3 Student, expanded unlabeled pool).

    .venv-final/bin/python scripts/build_final_v2_notebook.py

Run All executes the complete V2 experiment; every stage is idempotent / resumable. For the long run use
the headless runner (survives browser disconnects, retries transient failures, writes
train_final_v2_executed.ipynb after every cell):

    nohup setsid .venv-final/bin/python scripts/run_final_v2.py > outputs/final_v2_logs/run_final_v2.out 2>&1 &
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


cells = [
    md("""
# Final Model V2: DINOv3 ViT-L/16 Teacher → SegFormer-B3 Student (RS-MUCA-adapted), expanded unlabeled pool

V2 = V1 (`train_final.ipynb`, `FINAL_MODEL_DOCUMENTATION.md`) with **(a)** the new unlabeled HERE imagery
(`uploads/new_unlabelled_data.zip`) verified and merged into the unlabeled pool, and **(b)** longer schedules
with conservative early stopping. Labeled / validation / test sets are byte-identical to V1. Both models are
re-trained **from their original pretrained weights** (DINOv3 LVD-1689M, `nvidia/mit-b3`), never from V1
checkpoints. Architectures, preprocessing, 1024×1024 crops, augmentations, losses, RS-MUCA objective,
distillation and numerical-stability fixes are unchanged. Checkpoint selection: validation FG mIoU.
All V2 outputs go to `outputs/final_v2_*`; V1 and earlier outputs are only read (and their hashes re-verified).

Headless run (recommended):
```bash
cd /path/to/finalcode
nohup setsid .venv-final/bin/python scripts/run_final_v2.py > outputs/final_v2_logs/run_final_v2.out 2>&1 &
```
"""),
    code(r'''
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
import yaml
from IPython.display import Image, display

ROOT = Path(os.environ.get("RSMUCA_ROOT", os.getcwd()))
PY = os.environ.get("RSMUCA_PYTHON", sys.executable)
OUT = ROOT / "outputs"
LOGS = OUT / "final_v2_logs"
T_DIR, S_DIR = OUT / "final_v2_teacher", OUT / "final_v2_student"
T1_DIR, S1_DIR = OUT / "final_teacher", OUT / "final_student"          # V1 (read-only)
RES = OUT / "final_v2_results"
EFF = OUT / "final_v2_efficiency"
SPLITS = ROOT / "splits_full_v2"
T_CFG, S_CFG = "configs/final_v2_teacher.yaml", "configs/final_v2_student.yaml"
for d in (LOGS, RES):
    d.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
os.umask(0o000)        # outputs stay writable for the Workbench `jupyter` user
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

LOCK = LOGS / "pipeline.lock"
def _alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True
if LOCK.is_file():
    pid = int(LOCK.read_text().split()[0])
    if pid not in (os.getpid(), os.getppid()) and _alive(pid):
        raise RuntimeError(f"Another V2 pipeline is running (PID {pid}); not starting a duplicate.")
if not LOCK.is_file() or not _alive(int(LOCK.read_text().split()[0])):
    LOCK.write_text(f"{os.getpid()} notebook\n")

def run(args, log_name, fatal=False):
    """Run a command, stream its output into this cell AND append it to outputs/final_v2_logs/<log_name>."""
    print("$", " ".join(map(str, args)), flush=True)
    with open(LOGS / log_name, "a") as log:
        log.write(f"\n===== {time.strftime('%F %T')} $ {' '.join(map(str, args))}\n")
        p = subprocess.Popen(list(map(str, args)), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in p.stdout:
            log.write(line); log.flush()
            if "Warning" not in line and "warnings.warn" not in line:
                print(line, end="", flush=True)
        rc = p.wait()
        log.write(f"===== exit {rc}\n")
    if rc != 0:
        if fatal:
            print("V2_FATAL: gate failed - not retried", flush=True)
        raise RuntimeError(f"{'V2_FATAL ' if fatal else ''}command failed (exit {rc}); full log: {LOGS / log_name}")

def done(stage_dir):
    return (stage_dir / "TRAINING_COMPLETE.json").is_file()

def mark_done(stage_dir):
    st = __import__("torch").load(stage_dir / "best.pt", map_location="cpu", weights_only=False)
    recs = [json.loads(l) for l in open(stage_dir / "train_log.jsonl")]
    es = [r for r in recs if r["kind"] == "early_stop"]
    last = max(r["step"] for r in recs if r["kind"] in ("train", "val"))
    (stage_dir / "TRAINING_COMPLETE.json").write_text(json.dumps(
        {"best_step": st["step"], "best_val_fg_miou": st["best_metric"], "last_step": last,
         "scheduled_steps": st["config"]["train"]["iterations"],
         "early_stopped": bool(es), "early_stop": es[-1] if es else None, "time": time.strftime("%F %T")}, indent=2))
print("project", ROOT, "| python", PY)
'''),
    md("## 1. Preserve V1 and earlier results\nSHA-256 of every V1 / previous checkpoint, split, config, notebook and result file is recorded once (`outputs/final_v2_logs/v1_artifacts.sha256`) and re-verified at the end of the pipeline."),
    code(r'''
PROTECT = [ROOT / p for p in ("splits", "splits_full", "configs/final_teacher.yaml", "configs/final_student.yaml",
                              "configs/teacher.yaml", "configs/student.yaml", "configs/student_b2.yaml",
                              "configs/palette.yaml", "train_final.ipynb", "train_final_executed.ipynb",
                              "train.ipynb", "FINAL_MODEL_DOCUMENTATION.md",
                              "outputs/final_teacher", "outputs/final_student", "outputs/final_results",
                              "outputs/final_efficiency", "outputs/final_logs", "outputs/teacher", "outputs/student",
                              "outputs/student_b2", "outputs/efficiency")]
def protected_files():
    for p in PROTECT:
        if p.is_file(): yield p
        elif p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.is_file() and f.name != "pipeline.lock")
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""): h.update(c)
    return h.hexdigest()
MANIFEST = LOGS / "v1_artifacts.sha256"
if not MANIFEST.is_file():
    t0 = time.time()
    lines = [f"{sha(f)}  {f.relative_to(ROOT)}" for f in protected_files()]
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"recorded {len(lines)} V1/previous files in {MANIFEST} ({time.time() - t0:.0f}s)")
else:
    print(f"{MANIFEST} already recorded ({len(MANIFEST.read_text().splitlines())} files)")
'''),
    md("## 2. New data: verification, extraction and merge into the unlabeled pool\n`scripts/prepare_v2_data.py`: zip CRC + safe extraction to `fulldata_v2_new/`; per file: name / zoom / quadkey, full decode, RGB 2048×2048, blank / no-data; duplicates (SHA-256, tile coordinates, 256-bit dHash) within the new data and against every V1 tile; geographic leakage on global z17 coordinates (no new tile at / adjacent to a val or test tile, none in a val spatial group, none in a test z13 block). Writes `splits_full_v2/` (labeled / val / test / mask stats byte-identical to V1, unlabeled = V1 + accepted new tiles)."),
    code(r'''
if not (SPLITS / "unlabeled.csv").is_file() or not (SPLITS / "new_data_report.json").is_file():
    run([PY, "scripts/prepare_v2_data.py", "--zip", "uploads/new_unlabelled_data.zip", "--extract-dir", "fulldata_v2_new",
         "--out", SPLITS], "prepare_v2_data.log", fatal=True)
rep = json.loads((SPLITS / "new_data_report.json").read_text())
if rep["accepted_new_tiles"] <= 0:
    print("V2_FATAL: no new tile passed verification"); raise RuntimeError("V2_FATAL no new data")
print(json.dumps({k: rep[k] for k in ("zip_bytes", "zip_sha256", "zip_crc_ok", "zip_skipped_members", "new_image_files",
                                      "formats", "jpeg_quantisation_q0_mean", "exclusion_reasons_first",
                                      "exclusion_reasons_all", "accepted_new_tiles", "v1_reference", "domain_stats")}, indent=1))
src = pd.DataFrame(rep["per_source"]).T.fillna(0).astype(int)
display(src)
pool = pd.DataFrame({"V1 unlabeled": rep["v1_unlabeled_per_country"], "new accepted": rep["accepted_per_country"],
                     "V2 unlabeled": rep["v2_unlabeled_per_country"]}).fillna(0).astype(int)
pool.loc["Total"] = pool.sum()
display(pool)
print(f"labeled {rep['v2_labeled']} | unlabeled {rep['v2_unlabeled_total']} | val {rep['v2_val']} | test {rep['v2_test']} "
      f"| labeled share {rep['v2_labeled_share_of_train']:.3f} (V1 0.200)")
'''),
    md("## 3. Readiness gate (stops here if anything fails)"),
    code(r'''
run([PY, "scripts/check_final_v2_ready.py"], "readiness.log", fatal=True)
print(json.dumps(json.loads((LOGS / "readiness.json").read_text())["counts"], indent=1))
'''),
    md("## 4. GPU"),
    code(r'''
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
run([PY, "-c", "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
     "'transformers', transformers.__version__); print(torch.cuda.get_device_name(0), "
     "round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"], "gpu.log")
'''),
    md("## 5. Pre-flight (before any full training)\nUnit tests (V1 suite + V2 tests for early stopping and data verification); real-data smoke runs with the V2 configs: Teacher 1 step from the original DINOv3 weights + resume; Teacher with validation on 2 tiles and a forced early stop + resume-after-stop; Student 1 step from the original MiT-B3 weights distilling from the smoke Teacher (unlabeled crops drawn from the merged pool) + resume. Outputs in `outputs/final_v2_preflight/` (never used as results). Skipped once Teacher training has finished."),
    code(r'''
if done(T_DIR):
    print("V2 Teacher already trained - pre-flight skipped.")
else:
    run([PY, "-m", "pytest", "-q", "tests/test_final_model.py", "tests/test_ctsa.py", "tests/test_benchmark.py",
         "tests/test_metrics.py", "tests/test_palette.py", "tests/test_splits.py", "tests/test_v2.py"], "preflight.log", fatal=True)
    pre = "final_v2_preflight"
    common = ["train.log_interval=1", "train.ckpt_interval=1", "train.num_workers=2"]
    run([PY, "scripts/train_teacher.py", "--config", T_CFG, "--max-steps", "1", "--no-val",
         "--set", f"paths.output_dir={pre}/teacher", *common], "preflight.log", fatal=True)
    run([PY, "scripts/train_teacher.py", "--config", T_CFG, "--max-steps", "2", "--no-val", "--resume",
         "--set", f"paths.output_dir={pre}/teacher", *common], "preflight.log", fatal=True)
    es = [f"paths.output_dir={pre}/teacher_es", "train.val_interval=1", "eval.val_max_images=2",
          "train.early_stopping.patience_steps=2", "train.early_stopping.min_delta=1.0", "train.early_stopping.min_steps=0", *common]
    run([PY, "scripts/train_teacher.py", "--config", T_CFG, "--max-steps", "4", "--set", *es], "preflight.log", fatal=True)
    assert (OUT / pre / "teacher_es" / "EARLY_STOPPED.json").is_file(), "early stopping did not trigger in the smoke run"
    run([PY, "scripts/train_teacher.py", "--config", T_CFG, "--max-steps", "4", "--resume", "--set", *es], "preflight.log", fatal=True)
    for extra in ([], ["--resume"]):
        run([PY, "scripts/train_student.py", "--config", S_CFG, "--max-steps", str(1 + len(extra)), "--no-val", *extra,
             "--set", f"paths.output_dir={pre}/student", f"teacher.checkpoint={pre}/teacher/latest.pt", *common],
            "preflight.log", fatal=True)
    print("PRE-FLIGHT PASSED")
'''),
    md("## 6. Stage 1 — DINOv3 ViT-L Teacher (labeled data only, from the original DINOv3 weights)\nResumes from `outputs/final_v2_teacher/latest.pt` if present. Log: `outputs/final_v2_logs/final_v2_teacher.log`."),
    code(r'''
if done(T_DIR):
    print("V2 Teacher training already complete:", (T_DIR / "TRAINING_COMPLETE.json").read_text())
else:
    run([PY, "scripts/train_teacher.py", "--config", T_CFG, "--resume"], "final_v2_teacher.log")
    mark_done(T_DIR)
    print((T_DIR / "TRAINING_COMPLETE.json").read_text())
'''),
    code(r'''
def load_log(stage_dir):
    recs = [json.loads(l) for l in open(stage_dir / "train_log.jsonl")]
    tr = pd.DataFrame([r for r in recs if r["kind"] == "train"]).drop_duplicates("step", keep="last")
    va = pd.DataFrame([r for r in recs if r["kind"] == "val"]).drop_duplicates("step", keep="last")
    return tr, va

def curves(stage_dir, v1_dir, title, png):
    import matplotlib.pyplot as plt
    tr, va = load_log(stage_dir)
    _, va1 = load_log(v1_dir)
    loss_cols = [c for c in ("total", "sup", "pseudo", "kd", "feat", "cons", "msuc", "ctsa", "ce", "dice") if c in tr]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    tr.set_index("step")[loss_cols].rolling(10, min_periods=1).mean().plot(ax=ax[0], logy=True, title=f"{title}: training losses (V2)")
    ax[1].plot(va["step"], va["fg_miou"], "o-", label="V2 FG mIoU"); ax[1].plot(va["step"], va["miou"], "s-", label="V2 mIoU")
    ax[1].plot(va1["step"], va1["fg_miou"], "o--", alpha=.6, label="V1 FG mIoU"); ax[1].plot(va1["step"], va1["miou"], "s--", alpha=.6, label="V1 mIoU")
    ax[1].set_title(f"{title}: validation (729 tiles, same set in V1 and V2)"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.show()
    pc = pd.DataFrame(list(va["per_country_fg_miou"]), index=va["step"])
    display(va.set_index("step")[["val_loss", "miou", "fg_miou", "pixel_acc"]].join(pc.add_prefix("fg_")).round(4))
curves(T_DIR, T1_DIR, "DINOv3 ViT-L Teacher", RES / "final_v2_teacher_curves.png")
'''),
    md("## 7. Stage 2 — SegFormer-B3 Student (RS-MUCA, frozen V2 Teacher, expanded unlabeled pool, from the original MiT-B3 weights)"),
    code(r'''
assert done(T_DIR), "V2 Teacher must finish first"
if done(S_DIR):
    print("V2 Student training already complete:", (S_DIR / "TRAINING_COMPLETE.json").read_text())
else:
    run([PY, "scripts/train_student.py", "--config", S_CFG, "--resume"], "final_v2_student.log")
    mark_done(S_DIR)
    print((S_DIR / "TRAINING_COMPLETE.json").read_text())
curves(S_DIR, S1_DIR, "SegFormer-B3 Student", RES / "final_v2_student_curves.png")
'''),
    md("## 8. Test evaluation (same test sets, metrics and sliding-window protocol as V1)\n* **full test** (`test.csv`, 857 tiles, byte-identical to V1's `splits_full/test.csv`);\n* **previous test** (`splits/test.csv`, 214 tiles) for the like-for-like comparison with B5 / B0 / B2 and V1."),
    code(r'''
EVALS = [("", []), ("prev_test", ["--tag", "prev_test", "--set", "paths.splits_dir=splits", "paths.data_root=subdata/subdata"])]
for stage, cfg, d in (("teacher", T_CFG, T_DIR), ("student", S_CFG, S_DIR)):
    best_step = json.loads((d / "TRAINING_COMPLETE.json").read_text())["best_step"]
    for tag, extra in EVALS:
        r = d / ("eval_test" + ("_" + tag if tag else "")) / "results.json"
        if r.is_file() and json.loads(r.read_text()).get("step") == best_step:
            print(f"{stage} {tag or 'full test'}: results for best.pt (step {best_step}) already exist"); continue
        run([PY, "scripts/evaluate.py", "--stage", stage, "--config", cfg, "--split", "test", *extra],
            f"final_v2_eval_{stage}{'_' + tag if tag else ''}.log")
'''),
    code(r'''
CLASSES = ["background", "guardrail", "double_guardrail", "jersey_barrier", "wall_flat", "tunnel_wall",
           "overpass_fence", "unknown_barrier"]
COUNTRIES = ["DEU", "AUT", "BEL", "FRA", "NLD"]
V2T, V2S = "Teacher DINOv3 ViT-L/16 (final V2)", "Student SegFormer-B3 (final V2)"
V1T, V1S = "Teacher DINOv3 ViT-L/16 (final V1)", "Student SegFormer-B3 (final V1)"
PREV = [("Teacher SegFormer-B5 (previous)", OUT / "teacher" / "eval_test"),
        ("Student SegFormer-B0 (previous)", OUT / "student" / "eval_test"),
        ("Student SegFormer-B2 (previous)", OUT / "student_b2" / "eval_test"),
        (V1T, T1_DIR / "eval_test_prev_test"), (V1S, S1_DIR / "eval_test_prev_test"),
        (V2T, T_DIR / "eval_test_prev_test"), (V2S, S_DIR / "eval_test_prev_test")]
FULL = [(V1T, T1_DIR / "eval_test"), (V1S, S1_DIR / "eval_test"), (V2T, T_DIR / "eval_test"), (V2S, S_DIR / "eval_test")]

def tables(models):
    rows, crow = [], []
    for name, d in models:
        r = json.loads((d / "results.json").read_text()); o = r["overall"]
        rows.append({"model": name, "mIoU": o["miou"], "FG mIoU": o["fg_miou"], "pixel acc": o["pixel_acc"],
                     **{c: o["per_class_iou"][c] for c in CLASSES}, "ckpt step": r.get("step"), "test images": r.get("n_images")})
        crow.append({"model": name, **{c: r["per_country"][c]["fg_miou"] for c in COUNTRIES}, "Overall": o["fg_miou"]})
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(crow).set_index("model")

def delta(df, a, b):
    num = df.select_dtypes("number").drop(columns=[c for c in ("ckpt step", "test images") if c in df], errors="ignore")
    return (num.loc[a] - num.loc[b]).rename(f"{a.split(' (')[0]}: V2 - V1")

acc, cty = tables(PREV); acc_full, cty_full = tables(FULL)
acc.to_csv(RES / "test_accuracy_prev214_all_models.csv"); cty.to_csv(RES / "test_per_country_fg_miou_prev214_all_models.csv")
acc_full.to_csv(RES / "test_accuracy_full857_v1_v2.csv"); cty_full.to_csv(RES / "test_per_country_fg_miou_full857_v1_v2.csv")
print("(A) PREVIOUS 214-tile test set - all models (N/A = class absent: tunnel wall):"); display(acc.round(4)); display(cty.round(4))
print("(B) FULL 857-tile test set - V1 vs V2:"); display(acc_full.round(4)); display(cty_full.round(4))
d_full = pd.concat([delta(acc_full, V2T, V1T), delta(acc_full, V2S, V1S)], axis=1).T
d_cty = pd.concat([delta(cty_full, V2T, V1T), delta(cty_full, V2S, V1S)], axis=1).T
d_prev = pd.concat([delta(acc, V2T, V1T), delta(acc, V2S, V1S)], axis=1).T
d_full.to_csv(RES / "delta_v2_minus_v1_full857.csv"); d_cty.to_csv(RES / "delta_v2_minus_v1_per_country_full857.csv")
d_prev.to_csv(RES / "delta_v2_minus_v1_prev214.csv")
print("V2 - V1 (full 857):"); display(d_full.round(4)); display(d_cty.round(4))
print("V2 - V1 (previous 214):"); display(d_prev.round(4))
ret = pd.DataFrame({"V1": [acc_full.loc[V1S, "FG mIoU"] / acc_full.loc[V1T, "FG mIoU"]],
                    "V2": [acc_full.loc[V2S, "FG mIoU"] / acc_full.loc[V2T, "FG mIoU"]]}, index=["Student / Teacher FG mIoU (full 857)"])
display(ret.round(4)); ret.to_csv(RES / "student_teacher_retention.csv")
'''),
    md("## 9. Validation histories V1 vs V2 (same 729-tile validation set)"),
    code(r'''
vh = {}
for name, d in ((V1T, T1_DIR), (V2T, T_DIR), (V1S, S1_DIR), (V2S, S_DIR)):
    _, va = load_log(d)
    vh[name] = va.set_index("step")["fg_miou"]
vh = pd.DataFrame(vh); vh.to_csv(RES / "val_fg_miou_history_v1_v2.csv"); display(vh.round(4))
best_rows = []
for name, d in ((V1T, T1_DIR), (V2T, T_DIR), (V1S, S1_DIR), (V2S, S_DIR)):
    st = __import__("torch").load(d / "best.pt", map_location="cpu", weights_only=False)
    v = st["val"]; best_rows.append({"model": name, "best step": st["step"], "val FG mIoU": v["fg_miou"], "val mIoU": v["miou"],
                                     **{c: v["per_class_iou"][c] for c in CLASSES[1:]}})
bv = pd.DataFrame(best_rows).set_index("model"); bv.to_csv(RES / "val_best_checkpoints_v1_v2.csv"); display(bv.round(4))
'''),
    md("## 10. Efficiency benchmark (V1 protocol: one full 2048×2048 RGB test tile, batch 1, single forward, 20 warm-up + 100 timed iterations, FP32 + FP16 autocast)\nAll four final models (V1 and V2) are measured **in the same session** with 60 s cool-downs, so V1 and V2 latencies are directly comparable. V1's original benchmark files are not touched."),
    code(r'''
if (EFF / "teacher_student_benchmark.csv").is_file():
    print("benchmark already done:", EFF)
else:
    run([PY, "scripts/benchmark_efficiency.py", "--stages", "final_teacher", "final_student", "final_v2_teacher", "final_v2_student",
         "--out-dir", EFF, "--warmup", "20", "--iters", "100", "--cooldown", "60"], "final_v2_benchmark.log")
bench = pd.read_csv(EFF / "teacher_student_benchmark.csv")
display(bench[["model", "precision", "params_M", "trainable_params_M", "latency_ms_per_image", "latency_ms_std", "status",
               "checkpoint_step", "sm_clock_MHz_start", "temp_C_start", "date"]])
comp = pd.read_csv(EFF / "teacher_vs_student_efficiency.csv"); display(comp)
bench.to_csv(RES / "efficiency_benchmark.csv", index=False); comp.to_csv(RES / "efficiency_teacher_vs_student.csv", index=False)
'''),
    md("## 11. Summary and integrity re-check of V1 / previous artifacts"),
    code(r'''
bad = []
for line in MANIFEST.read_text().splitlines():
    h, rel = line.split("  ", 1)
    f = ROOT / rel
    if not f.is_file() or sha(f) != h:
        bad.append(rel)
print(f"V1/previous artifacts re-verified: {len(MANIFEST.read_text().splitlines()) - len(bad)} unchanged, {len(bad)} changed/missing")
assert not bad, bad[:10]
summ = {"teacher": json.loads((T_DIR / "TRAINING_COMPLETE.json").read_text()),
        "student": json.loads((S_DIR / "TRAINING_COMPLETE.json").read_text()),
        "data": {k: rep[k] for k in ("new_image_files", "accepted_new_tiles", "exclusion_reasons_first", "v2_unlabeled_total",
                                     "v2_labeled", "v2_val", "v2_test", "v2_labeled_share_of_train")},
        "test_full_857": acc_full[["mIoU", "FG mIoU", "pixel acc"]].round(4).to_dict(orient="index"),
        "per_country_fg_miou_full_857": cty_full.round(4).to_dict(orient="index"),
        "test_previous_214": acc[["mIoU", "FG mIoU", "pixel acc"]].round(4).to_dict(orient="index"),
        "per_country_fg_miou_previous_214": cty.round(4).to_dict(orient="index"),
        "delta_v2_minus_v1_full_857": d_full[["mIoU", "FG mIoU"]].round(4).to_dict(orient="index"),
        "student_teacher_retention": ret.round(4).to_dict(orient="index"),
        "efficiency": comp.to_dict(orient="records"),
        "v1_artifacts_unchanged": not bad}
(RES / "final_v2_summary.json").write_text(json.dumps(summ, indent=2, default=str))
print(json.dumps(summ, indent=2, default=str))
run([PY, "scripts/render_v2_doc_results.py"], "render_doc.log")      # fills the AUTO blocks of FINAL_MODEL_V2_DOCUMENTATION.md
if LOCK.is_file() and LOCK.read_text().split()[0] == str(os.getpid()):
    LOCK.unlink()
'''),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "train_final_v2.ipynb"
nbf.write(nb, out)
out.chmod(0o666)
print("wrote", out)

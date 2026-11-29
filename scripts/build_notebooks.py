"""Regenerate train.ipynb and verify_masks.ipynb (kept as code so they stay reviewable)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


SETUP = r'''
import json, os, subprocess, sys
from pathlib import Path

# ---- paths (edit if the project lives elsewhere) ----------------------------------------
PROJECT_ROOT = Path(os.environ.get("RSMUCA_ROOT", os.getcwd()))
PY = str(PROJECT_ROOT / ".venv" / "bin" / "python")       # project environment used by all scripts
# Outputs default to PROJECT_ROOT/outputs. If this JupyterLab runs as a Linux user that
# cannot write there (e.g. `jupyter`), point RSMUCA_OUTPUT_ROOT to a writable directory.
OUTPUT_ROOT = Path(os.environ.get("RSMUCA_OUTPUT_ROOT", PROJECT_ROOT / "outputs"))
os.environ["RSMUCA_OUTPUT_ROOT"] = str(OUTPUT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

def run(args):
    """Run a project script with the project interpreter and stream its output live."""
    cmd = [PY, *map(str, args)]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=os.environ.copy())
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with exit code {p.returncode}")

assert Path(PY).exists(), f"Project environment not found: {PY}"
print("PROJECT_ROOT:", PROJECT_ROOT, "\nOUTPUT_ROOT :", OUTPUT_ROOT, "\nPython      :", PY)
'''

train = [
    md("""
# RS-MUCA (adapted) — SegFormer-B5 Teacher → SegFormer-B0 Student
Road-barrier semantic segmentation (HERE capstone). This notebook **orchestrates** the scripts
in `scripts/`; it contains no training logic itself.

* Nothing trains when the notebook opens. Training cells only run if you set the matching
  `RUN_*` flag to `True` **and** execute the cell (so *Run All* is safe by default).
* Training and real-data evaluation refuse to start until `configs/palette.yaml` is marked
  `verified: true` (see `verify_masks.ipynb`).
* Long runs: prefer a terminal + `tmux`/`nohup` (commands are printed below); a closed browser
  tab can kill a notebook-attached process.
"""),
    md("## 0. Setup"),
    code(SETUP),
    code('''
# Safety switches — set to True deliberately, then run the corresponding cell.
RUN_SPLITS = False            # re-create splits (they already exist after setup)
RUN_TEACHER_TRAINING = False
RUN_STUDENT_TRAINING = False
RUN_FINAL_EVALUATION = False
RUN_BENCHMARK = False         # Student efficiency benchmark (section 14; GPU must be idle)
RUN_TEACHER_STUDENT_BENCHMARK = False  # Teacher vs Student efficiency (section 15; GPU must be idle)
RESUME = True                 # continue from latest.pt if present
STUDENT_VARIANT = "b0"        # "b0" = original Student (outputs/student) | "b2" = B2 experiment (outputs/student_b2)

STUDENT_CONFIG = {"b0": "configs/student.yaml", "b2": "configs/student_b2.yaml"}[STUDENT_VARIANT]
STUDENT_DIR = {"b0": "student", "b2": "student_b2"}[STUDENT_VARIANT]      # under OUTPUT_ROOT
print(f"Student: SegFormer-{STUDENT_VARIANT.upper()} | config {STUDENT_CONFIG} | outputs {OUTPUT_ROOT / STUDENT_DIR}")
'''),
    md("## 1. Environment verification"),
    code(r'''
run(["-c", "import sys, torch, transformers, numpy, PIL; "
           "print('python', sys.version.split()[0]); print('torch', torch.__version__, '| CUDA build', torch.version.cuda); "
           "print('transformers', transformers.__version__, '| numpy', numpy.__version__, '| pillow', PIL.__version__)"])
'''),
    md("## 2. GPU / CUDA check"),
    code(r'''
run(["-c", "import torch; assert torch.cuda.is_available(), 'CUDA not available'; "
           "p = torch.cuda.get_device_properties(0); "
           "print(p.name, f'{p.total_memory/2**30:.1f} GB', 'capability', f'{p.major}.{p.minor}'); "
           "x = torch.randn(1024, 1024, device='cuda', dtype=torch.float16); print('fp16 matmul OK', (x @ x).shape)"])
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv"])
'''),
    md("## 3. Project, dataset and class-mapping status"),
    code(r'''
import yaml
pal = yaml.safe_load(open(PROJECT_ROOT / "configs/palette.yaml"))
DATA_ROOT = PROJECT_ROOT / "subdata/subdata"
for c in ["DEU", "AUT", "BEL", "FRA", "NLD"]:
    n_tr = len(list((DATA_ROOT / c / "train/images").iterdir()))
    n_te = len(list((DATA_ROOT / c / "test/images").iterdir()))
    print(f"{c}: train {n_tr:4d}  test {n_te:4d}")
print("\nClass mapping verified:", pal["verified"])
if not pal["verified"]:
    print("⚠️  configs/palette.yaml is NOT verified. Training/evaluation will refuse to run. "
          "Use verify_masks.ipynb, fix class_id entries, then set verified: true.")
'''),
    md("## 4. Training configuration overview"),
    code(r'''
for cfg_file in ["configs/teacher.yaml", STUDENT_CONFIG]:
    print(f"===== {cfg_file} =====")
    print((PROJECT_ROOT / cfg_file).read_text())
'''),
    md("## 5. Geographic split (validation / 20% labeled / 80% unlabeled)"),
    code(r'''
if RUN_SPLITS:
    run(["scripts/prepare_splits.py", "--seed", "42"])
summary = json.loads((PROJECT_ROOT / "splits/split_summary.json").read_text())
print(json.dumps(summary["totals"], indent=1))
print(summary["grouping_rule"])
import pandas as pd
pd.DataFrame({c: {k: v for k, v in d.items() if not isinstance(v, dict)} for c, d in summary["per_country"].items()}).T
'''),
    md("""
## 6. Stage 1 — Teacher (SegFormer-B5) supervised training
Equivalent terminal command (recommended for long runs):
```
cd "${RSMUCA_ROOT:-.}" && nohup .venv/bin/python scripts/train_teacher.py --config configs/teacher.yaml --resume > outputs/teacher_train.log 2>&1 &
```
"""),
    code(r'''
if RUN_TEACHER_TRAINING:
    run(["scripts/train_teacher.py", "--config", "configs/teacher.yaml"] + (["--resume"] if RESUME else []))
else:
    print("Skipped (set RUN_TEACHER_TRAINING = True to train).")
'''),
    md("## 7. Teacher validation curves and checkpoint inspection"),
    code(r'''
import matplotlib.pyplot as plt

def show_log(stage):
    f = OUTPUT_ROOT / stage / "train_log.jsonl"
    if not f.exists():
        print("no log yet:", f); return
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    tr = [r for r in recs if r["kind"] == "train"]; va = [r for r in recs if r["kind"] == "val"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
    ax[0].plot([r["step"] for r in tr], [r["total"] for r in tr]); ax[0].set_title(f"{stage}: training loss")
    if va:
        ax[1].plot([r["step"] for r in va], [r["val_loss"] for r in va], "o-"); ax[1].set_title("validation loss (NLL)")
        ax[2].plot([r["step"] for r in va], [r["fg_miou"] for r in va], "o-", label="FG mIoU")
        ax[2].plot([r["step"] for r in va], [r["miou"] for r in va], "s--", label="mIoU (incl. bg)")
        ax[2].legend(); ax[2].set_title("validation IoU")
    for a in ax: a.set_xlabel("optimizer step")
    plt.tight_layout(); plt.show()
    if va:
        print("last validation per-class IoU:", json.dumps(va[-1]["per_class_iou"], indent=1))

def show_ckpt(stage):
    for n in ["best.pt", "latest.pt"]:
        p = OUTPUT_ROOT / stage / n
        if p.exists():
            out = subprocess.run([PY, "-c", f"import torch; s = torch.load('{p}', map_location='cpu', weights_only=False); "
                                  "print(s['stage'], s['variant'], 'step', s['step'], 'best FG mIoU', round(s['best_metric'], 4), 'synthetic', s.get('synthetic'))"],
                                 capture_output=True, text=True)
            print(n, "->", out.stdout.strip() or out.stderr[-300:])
        else:
            print(n, "missing")

show_log("teacher"); show_ckpt("teacher")
'''),
    md("""
## 8. Stage 2 — Student semi-supervised RS-MUCA training (B0, or the B2 experiment)
The Student is selected by `STUDENT_VARIANT` (cell 3): `"b0"` → `configs/student.yaml`,
outputs in `outputs/student/`; `"b2"` → `configs/student_b2.yaml`, outputs in
`outputs/student_b2/`. Both use the frozen Teacher `outputs/teacher/best.pt`.
A Student starts from the ImageNet MiT encoder unless its own `latest.pt` exists and
`RESUME = True` (B2 never resumes from the B0 checkpoint). Terminal equivalents:
```
cd "${RSMUCA_ROOT:-.}" && nohup .venv/bin/python scripts/train_student.py --config configs/student.yaml --resume > outputs/student_train.log 2>&1 &
cd "${RSMUCA_ROOT:-.}" && nohup .venv/bin/python scripts/train_student.py --config configs/student_b2.yaml --resume > outputs/student_b2_train.log 2>&1 &
```
"""),
    code(r'''
if RUN_STUDENT_TRAINING:
    latest = OUTPUT_ROOT / STUDENT_DIR / "latest.pt"
    print(f"SegFormer-{STUDENT_VARIANT.upper()} Student:",
          f"resuming from {latest}" if RESUME and latest.exists() else "fresh start from the ImageNet MiT encoder")
    run(["scripts/train_student.py", "--config", STUDENT_CONFIG] + (["--resume"] if RESUME else []))
else:
    print("Skipped (set RUN_STUDENT_TRAINING = True to train).")
'''),
    md("## 9. Student validation curves and checkpoint inspection"),
    code(r'''
show_log(STUDENT_DIR); show_ckpt(STUDENT_DIR)
'''),
    md("## 10. Final evaluation on the ORIGINAL test sets (full resolution, sliding window)"),
    code(r'''
if RUN_FINAL_EVALUATION:
    if not (OUTPUT_ROOT / "teacher" / "eval_test" / "results.json").exists():
        run(["scripts/evaluate.py", "--stage", "teacher", "--split", "test"])
    else:
        print("Teacher test results already exist:", OUTPUT_ROOT / "teacher" / "eval_test")
    # also writes the Teacher-vs-Student comparison (B0: OUTPUT_ROOT, B2: OUTPUT_ROOT/student_b2)
    run(["scripts/evaluate.py", "--stage", "student", "--config", STUDENT_CONFIG, "--split", "test"])
else:
    print("Skipped (set RUN_FINAL_EVALUATION = True).")
'''),
    md("## 11. HERE-style per-country IoU tables"),
    code(r'''
from IPython.display import Image, display
import pandas as pd
for stage in dict.fromkeys(["teacher", "student", STUDENT_DIR]):
    png = OUTPUT_ROOT / stage / "per_country_iou.png"
    if png.exists():
        display(Image(filename=str(png)))
        display(pd.read_csv(OUTPUT_ROOT / stage / "per_country_iou.csv", keep_default_na=False))
    else:
        print("not generated yet:", png)
'''),
    md("## 12. Teacher vs Student comparison"),
    code(r'''
CMP_DIR = OUTPUT_ROOT if STUDENT_DIR == "student" else OUTPUT_ROOT / STUDENT_DIR
png = CMP_DIR / "teacher_vs_student_iou.png"
if png.exists():
    display(Image(filename=str(png)))
    display(pd.read_csv(CMP_DIR / "teacher_vs_student_iou.csv", keep_default_na=False))
else:
    print("Run section 10 for both stages first.")
'''),
    md("## 13. Prediction visualisation (test images)"),
    code(r'''
import numpy as np
from PIL import Image as PILImage
STAGE, N_SHOW = STUDENT_DIR, 3
test = pd.read_csv(PROJECT_ROOT / "splits/test.csv")
sample = test.groupby("country").head(1).head(N_SHOW)
pred_dir = OUTPUT_ROOT / "predictions" / "student" if STAGE == "student" else OUTPUT_ROOT / STAGE / "predictions"
if (OUTPUT_ROOT / STAGE / "best.pt").exists():
    run(["scripts/predict.py", "--stage", "student", "--config", STUDENT_CONFIG, "--out", str(pred_dir),
         "--inputs", *sample["image"]])
    for _, r in sample.iterrows():
        stem = Path(r["image"]).stem
        ims = [PILImage.open(r["image"]), PILImage.open(r["mask"]), PILImage.open(pred_dir / f"{stem}_color.png"),
               PILImage.open(pred_dir / f"{stem}_overlay.jpg")]
        fig, ax = plt.subplots(1, 4, figsize=(20, 5.5))
        for a, im, t in zip(ax, ims, ["image", "ground truth (RGB mask)", f"{STAGE} prediction", "overlay"]):
            a.imshow(im); a.set_title(f"{r['country']} {t}"); a.axis("off")
        plt.tight_layout(); plt.show()
else:
    print("No trained checkpoint for", STAGE)
'''),
    md("""
## 14. Student inference efficiency (for comparison with teammates' models)
`scripts/benchmark_student.py` on the selected Student's `best.pt` (`STUDENT_VARIANT`): **parameters (M)** and
**latency (ms/image)** for one native 2048×2048 RGB image, batch size 1, on this T4.
`eval()` + `inference_mode()`, 20 warm-up runs, mean of 100 timed runs with
`torch.cuda.synchronize()`. Timed: GPU tensor → forward → upsample to 2048×2048 → argmax
(checkpoint loading, disk I/O and the host→device copy are excluded). FP32 and FP16
(autocast) are reported separately. The script refuses to run while another process
(e.g. training) uses the GPU. Same command from a terminal:
`.venv/bin/python scripts/benchmark_student.py` (B2: add `--stage student_b2`)
"""),
    code(r'''
bench_csv = OUTPUT_ROOT / "efficiency" / f"{STUDENT_DIR}_benchmark.csv"
if RUN_BENCHMARK:
    run(["scripts/benchmark_student.py", "--stage", STUDENT_DIR, "--checkpoint", str(OUTPUT_ROOT / STUDENT_DIR / "best.pt"),
         "--out", str(bench_csv)])
if bench_csv.exists():
    b = pd.read_csv(bench_csv)
    display(b[["model", "params_M", "latency_ms_per_image", "precision", "inference_mode", "gpu"]]
            .rename(columns={"params_M": "Params (M)", "latency_ms_per_image": "Latency (ms/image)",
                             "precision": "Precision", "inference_mode": "Mode", "gpu": "GPU"}))
    print("conditions:", b.loc[0, ["input", "batch_size", "warmup_iters", "timed_iters", "torch", "cuda", "checkpoint_step", "date"]].to_dict())
else:
    print("Not measured yet: set RUN_BENCHMARK = True (after Student training, with the GPU idle) and run this cell.")
'''),
    md("""
## 15. Teacher (B5) vs Student (B0 / B2) inference efficiency
`scripts/benchmark_efficiency.py` on every trained `best.pt` (`teacher/`, `student/` = B0,
`student_b2/` = B2) with identical settings: the same 2048×2048 input tensor, batch size 1, FP32 and FP16 (autocast), 20 warm-up
runs, mean ± std of 100 timed runs with `torch.cuda.synchronize()`. One **single forward
pass on the full image** (no sliding window, no tiling, no resizing). Timed: GPU tensor →
forward → upsample to 2048×2048 → argmax. If a model runs out of GPU memory, its row is
reported as `OOM` (the resolution is never reduced). Models run one after the other with a
30 s cool-down; the SM clock / temperature at the start of each run are recorded.
The script refuses to run while another process (e.g. training) uses the GPU. Takes a few
minutes. Same command from a terminal: `.venv/bin/python scripts/benchmark_efficiency.py`
"""),
    code(r'''
eff_dir = OUTPUT_ROOT / "efficiency"
if RUN_TEACHER_STUDENT_BENCHMARK:
    run(["scripts/benchmark_efficiency.py", "--out-dir", str(eff_dir)])
rows_csv, comp_csv = eff_dir / "teacher_student_benchmark.csv", eff_dir / "teacher_vs_student_efficiency.csv"
if rows_csv.exists():
    r = pd.read_csv(rows_csv)
    display(r[["model", "precision", "params_M", "latency_ms_per_image", "latency_ms_std", "status",
               "sm_clock_MHz_start", "temp_C_start"]]
            .rename(columns={"params_M": "Params (M)", "latency_ms_per_image": "Latency mean (ms/image)",
                             "latency_ms_std": "Latency std (ms)", "precision": "Precision", "status": "Status",
                             "sm_clock_MHz_start": "SM clock (MHz)", "temp_C_start": "Temp (C)"}))
    if comp_csv.exists():
        display(pd.read_csv(comp_csv).rename(columns={
            "student_model": "Student", "precision": "Precision", "teacher_params_M": "Teacher params (M)", "student_params_M": "Student params (M)",
            "param_reduction_x": "Param reduction (x)", "teacher_latency_ms": "Teacher latency (ms)",
            "student_latency_ms": "Student latency (ms)", "speedup_x": "Speed-up (x)"}))
    print("conditions:", r.loc[0, ["input", "inference_mode", "batch_size", "warmup_iters", "timed_iters", "gpu",
                                   "gpu_shared_with", "torch", "cuda", "date"]].to_dict())
else:
    print("Not measured yet: set RUN_TEACHER_STUDENT_BENCHMARK = True (GPU idle, both best.pt present) and run this cell.")
'''),
]

VERIFY_SETUP = r'''
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(os.environ.get("RSMUCA_ROOT", os.getcwd()))
sys.path.insert(0, str(PROJECT_ROOT))
from rsmuca.palette import Palette
from rsmuca.data import read_rgb, COUNTRIES

pal = Palette.from_yaml(PROJECT_ROOT / "configs/palette.yaml")
DATA = PROJECT_ROOT / "subdata/subdata"
if not pal.verified:
    print("⚠️  WARNING: the colour -> class mapping is UNVERIFIED. Class names shown below are placeholders "
          "taken from configs/palette.yaml and may be WRONG.")
'''

verify = [
    md("""
# Verify the RGB mask palette → class mapping
The dataset ships RGB masks with eight colours but **no legend**. This notebook helps you
assign each colour to a HERE class and record that in `configs/palette.yaml`.

Steps: look at the per-colour gallery (section 3) → decide which barrier type each colour
marks → edit `class_id` for each colour in `configs/palette.yaml` → set `verified: true`
(+ `verified_by`, `verification_source`) → re-run section 6 to confirm.
Read-only: nothing here modifies the dataset.
"""),
    code(VERIFY_SETUP),
    md("## 1. Colour legend (current mapping) and frequencies in the training masks"),
    code(r'''
stats_f = PROJECT_ROOT / "splits/train_mask_stats.csv"
stats = pd.read_csv(stats_f) if stats_f.exists() else None
rows = []
for k, (rgb, cid) in enumerate(zip(pal.colors, pal.color_to_class)):
    r = {"palette_idx": k, "rgb": tuple(int(v) for v in rgb), "class_id": int(cid), "class_name (current)": pal.class_names[int(cid)]}
    if stats is not None:
        r["train_pixels"] = int(stats[f"px_{k}"].sum()); r["train_tiles_with_200px"] = int((stats[f"px_{k}"] >= 200).sum())
    rows.append(r)
legend = pd.DataFrame(rows); display(legend)
fig, ax = plt.subplots(figsize=(12, 1.6))
for k, r in legend.iterrows():
    ax.add_patch(plt.Rectangle((k, 0), 0.9, 1, color=np.array(r["rgb"]) / 255, ec="k"))
    ax.text(k + 0.45, -0.25, f"{k}: {r['rgb']}\n→ {r['class_name (current)']}", ha="center", va="top", fontsize=8)
ax.set_xlim(0, len(legend)); ax.set_ylim(-1, 1); ax.axis("off"); ax.set_title("Palette (UNVERIFIED)" if not pal.verified else "Palette (verified)")
plt.show()
'''),
    md("## 2. Image / RGB mask / decoded class-index mask / overlay (one tile per country)"),
    code(r'''
def show_tile(img_path, mask_path, crop=None):
    img, m = read_rgb(img_path), read_rgb(mask_path)
    dec = pal.decode(m)
    if crop:
        (y0, x0, s) = crop; img, m, dec = img[y0:y0+s, x0:x0+s], m[y0:y0+s, x0:x0+s], dec[y0:y0+s, x0:x0+s]
    over = img.copy(); fg = (dec > 0) & (dec != pal.ignore_index)
    over[fg] = (0.35 * img[fg] + 0.65 * pal.colorize(dec)[fg]).astype(np.uint8)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.8))
    ax[0].imshow(img); ax[0].set_title(Path(img_path).name, fontsize=9)
    ax[1].imshow(m); ax[1].set_title("original RGB mask")
    im = ax[2].imshow(np.where(dec == pal.ignore_index, -1, dec), cmap="tab10", vmin=-1, vmax=8, interpolation="nearest")
    ax[2].set_title("decoded class IDs (-1 = ignore)")
    ax[3].imshow(over); ax[3].set_title("overlay")
    for a in ax: a.axis("off")
    plt.colorbar(im, ax=ax[2], fraction=0.046); plt.tight_layout(); plt.show()

for c in COUNTRIES:
    if stats is not None:
        s = stats[stats.country == c].assign(fg=lambda d: d[[f"px_{k}" for k in range(1, 8)]].sum(1)).sort_values("fg")
        name = s.iloc[-1]["name"]
    else:
        name = sorted(os.listdir(DATA / c / "train/images"))[0]
    show_tile(DATA / c / "train/images" / name, DATA / c / "train/masks" / name)
'''),
    md("""
## 3. Per-colour gallery — **the main verification tool**
For every palette colour, the tiles with the most pixels of that colour are shown as
zoomed crops: the aerial image, the same crop with **only that colour** outlined, and the
raw mask. Decide which barrier type (guardrail, double guardrail, jersey barrier, flat wall,
tunnel wall, overpass fence, unknown barrier) the colour marks.
"""),
    code(r'''
def colour_crops(k, n_tiles=3, size=384):
    if stats is None:
        print("run scripts/prepare_splits.py first (creates splits/train_mask_stats.csv)"); return
    top = stats.sort_values(f"px_{k}", ascending=False).head(n_tiles)
    fig, ax = plt.subplots(2, n_tiles, figsize=(6 * n_tiles, 12))
    for j, (_, r) in enumerate(top.iterrows()):
        img = read_rgb(DATA / r.country / "train/images" / r["name"]); m = read_rgb(DATA / r.country / "train/masks" / r["name"])
        sel = pal.decode_index(m) == k
        ys, xs = np.nonzero(sel)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        y0, x0 = np.clip(cy - size // 2, 0, img.shape[0] - size), np.clip(cx - size // 2, 0, img.shape[1] - size)
        ci, cs = img[y0:y0+size, x0:x0+size], sel[y0:y0+size, x0:x0+size]
        ov = ci.copy(); ov[cs] = (0.3 * ci[cs] + 0.7 * np.array([255, 0, 255])).astype(np.uint8)
        ax[0, j].imshow(ci); ax[0, j].set_title(f"{r.country} {r['name'][:22]}…  ({int(r[f'px_{k}'])} px)", fontsize=9)
        ax[1, j].imshow(ov); ax[1, j].set_title("colour highlighted in magenta", fontsize=9)
        for a in ax[:, j]: a.axis("off")
    rgb = tuple(int(v) for v in pal.colors[k])
    fig.suptitle(f"palette {k}: RGB {rgb} — currently mapped to '{pal.class_names[int(pal.color_to_class[k])]}'"
                 f"{' (UNVERIFIED)' if not pal.verified else ''}", fontsize=14, color=np.array(rgb) / 255 * 0.8)
    plt.tight_layout(); plt.show()

for k in range(1, len(pal.colors)):
    colour_crops(k)
'''),
    md("## 4. JPEG compression artefacts and nearest-palette decoding"),
    code(r'''
jpeg_tiles = [(c, f) for c in ["FRA", "NLD", "BEL"] for f in sorted(os.listdir(DATA / c / "train/masks"))[:40] if f.endswith(".jpeg")]
best = None
for c, f in jpeg_tiles[:40]:
    m = read_rgb(DATA / c / "train/masks" / f)
    fg = (m.max(2) > 30).mean()
    if best is None or fg > best[2]:
        best = (c, f, fg)
c, f, _ = best
m = read_rgb(DATA / c / "train/masks" / f); idx = pal.decode_index(m)
ys, xs = np.nonzero((idx > 0) & (idx != pal.ignore_index)); cy, cx = int(np.median(ys)), int(np.median(xs))
s = 48; y0, x0 = max(cy - s // 2, 0), max(cx - s // 2, 0)
crop, dcrop = m[y0:y0+s, x0:x0+s], idx[y0:y0+s, x0:x0+s]
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(crop, interpolation="nearest"); ax[0].set_title(f"{c}/{f[:20]}… raw JPEG mask (48x48 zoom)")
ax[1].imshow(np.where(dcrop == pal.ignore_index, -1, dcrop), cmap="tab10", vmin=-1, vmax=8, interpolation="nearest")
ax[1].set_title(f"nearest-palette decode (max_distance={pal.max_distance}, min_margin={pal.min_margin})")
ax[2].imshow(dcrop == pal.ignore_index, cmap="gray", interpolation="nearest"); ax[2].set_title("ignored (ambiguous) pixels = white")
for a in ax: a.axis("off")
plt.show()
uniq = len(np.unique(m.reshape(-1, 3), axis=0))
print(f"distinct RGB triplets in this JPEG mask: {uniq} (palette has {len(pal.colors)})")
print(f"ignored pixels: {(idx == pal.ignore_index).mean():.4%} of tile; "
      f"{(idx == pal.ignore_index).sum() / max(1, ((idx > 0) & (idx != 255)).sum()):.2%} relative to foreground pixels")
'''),
    md("## 5. Ignore-rate per country (training masks)"),
    code(r'''
if stats is not None:
    tot = stats[[f"px_{k}" for k in range(8)] + ["px_ignore"]].sum(1)
    display(stats.assign(ignore_frac=stats.px_ignore / tot).groupby("country")["ignore_frac"].describe()[["mean", "max"]])
'''),
    md("""
## 6. Record and check the verified mapping
Edit `configs/palette.yaml`: set each colour's `class_id`, then `verified: true`,
`verified_by`, `verification_source`. Re-run this cell (and section 1) to confirm.
"""),
    code(r'''
pal = Palette.from_yaml(PROJECT_ROOT / "configs/palette.yaml")   # re-load after editing
print("verified:", pal.verified, pal.meta)
for k, (rgb, cid) in enumerate(zip(pal.colors, pal.color_to_class)):
    print(f"  palette {k} {tuple(int(v) for v in rgb)} -> class {int(cid)} {pal.class_names[int(cid)]}")
if not pal.verified:
    print("\n⚠️  Still unverified: training and evaluation scripts will refuse to run.")
'''),
]

for name, cells in [("train.ipynb", train), ("verify_masks.ipynb", verify)]:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "rsmuca", "display_name": "RS-MUCA (.venv)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, ROOT / name)
    print("wrote", ROOT / name)

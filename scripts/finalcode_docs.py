"""README.md and PORTABILITY.md of the finalcode export (used by scripts/export_finalcode.py)."""
from __future__ import annotations

import difflib
import re
from pathlib import Path


def _auto_block(doc: str, name: str) -> str:
    m = re.search(rf"<!-- AUTO:{name}:BEGIN -->(.*?)<!-- AUTO:{name}:END -->", doc, re.S)
    return m.group(1).strip() if m else "_(not available)_"


def _mb(n: int) -> str:
    return f"{n / 2**20:,.0f} MB"


def write_portability(fc: Path, data_old, data_new, eval_old, eval_new) -> None:
    def diff(a, b, name):
        return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), f"a/{name}", f"b/{name}"))
    txt = f"""# Portability changes in this export

The code in this folder is the code that trained and evaluated the final model. Only these changes were made
so that it runs on another machine. None of them changes training, the models or the evaluation results.

1. **Relative data paths.** The original manifests (`splits*/**.csv`) stored absolute paths on the training
   VM. In the export, every path is relative to the data root, e.g. `fulldata/data/DEU/test/images/<tile>.png`.
   `rsmuca/data.py::read_manifest` resolves relative `image` / `mask` paths against `$RSMUCA_DATA_ROOT`
   (default: this folder) and leaves absolute paths as they are:

```diff
{diff(data_old, data_new, "rsmuca/data.py")}```

2. **Checkpoint loading without the pretrained backbones.** `scripts/evaluate.py::load_trained` (also used by
   `predict.py` and `benchmark_efficiency.py`) calls `rsmuca/offline.py::build_for_inference`. If the
   pretrained weights are present, this is the original `build_model`. Otherwise it builds the same
   architecture from the bundled `config.json` and loads the trained checkpoint strictly. The pretrained
   weights are needed **only for training**:

```diff
{diff(eval_old, eval_new, "scripts/evaluate.py")}```

3. **No hard-coded machine paths.**
   - In the notebooks and notebook builders, `ROOT` is `$RSMUCA_ROOT` (default: the current directory) and the
     Python interpreter is `$RSMUCA_PYTHON` (default: the running interpreter). Originally these were a
     fixed home directory and `.venv-final/bin/python`.
   - In logs, executed-notebook outputs and result JSONs, the original project directory is shown as
     `<PROJECT_ROOT>` and the home directory as `<HOME>`.

4. **New, additive files** (not used by training):
   - `rsmuca/offline.py`: inference loading and weights-only export.
   - `rsmuca/visualize.py`: overlays, error maps and per-tile metrics.
   - `scripts/make_v2_inference_examples.py`: the qualitative examples.
   - `scripts/export_finalcode.py`, `scripts/finalcode_docs.py`: this export.
   - `tests/test_offline.py`.

5. **Checkpoints are weights only.** `checkpoints/*.pt` contain `model` (the selected weights, wrapper-free
   keys) plus metadata (`step`, `best_metric`, `val`, `config`, `class_names`, ...). The optimizer, AMP-scaler
   and RNG state, the Student's EMA copy and the training-only modules (feature projector, CTSA) were
   removed. Training cannot be *resumed* from them, but they reproduce every reported prediction and metric.
"""
    (fc / "PORTABILITY.md").write_text(txt)


def write_readme(fc: Path, ckpts: list[dict], doc_path: Path) -> None:
    doc = doc_path.read_text()
    test_block, eff_block = _auto_block(doc, "TEST"), _auto_block(doc, "EFFICIENCY")
    ck_rows = "\n".join(f"| `checkpoints/{c['file']}` | {c['stage']} | {c['params_M']} M | {c['step']} | "
                        f"{c['val_fg_miou']:.4f} | {_mb(c['bytes'])} | `{c['config']}` |" for c in ckpts)
    tree = """```
finalcode/
├── README.md                    this file
├── TECHNICAL_REPORT.md          full report (data, architectures, training, results, comparisons, limitations)
├── PORTABILITY.md               the only changes vs. the code that produced the results
├── MANIFEST.txt                 every file in this export with its size
├── requirements.txt             pinned dependencies (training environment)
├── environment/                 full pip freeze, environment.yml, system/GPU info of the training run
├── rsmuca/                      library: data, augmentation, models, losses, RS-MUCA, metrics, inference
│   ├── data.py                  manifests, datasets, 1024x1024 crops, dihedral + photometric aug., CutMix
│   ├── splits.py                geographic grouping (z13 blocks + 8-adjacency), val / labeled selection
│   ├── palette.py               RGB mask <-> class-ID decoding (verified palette, ignore index)
│   ├── models.py                DINOv3 ViT-L Teacher (ViTDet pyramid + SegFormer head), SegFormer Student
│   ├── losses.py                CE + Dice (class-weighted), KD losses
│   ├── semi.py                  RS-MUCA objective: pseudo-labels, KD, feature distillation, EMA,
│   │                            MC-dropout uncertainty, consistency, MSUC, CTSA
│   ├── engine.py / metrics.py   evaluation loop, confusion-matrix metrics (mIoU, FG mIoU, per country)
│   ├── inference.py             sliding-window (1024, overlap 0.25) native-resolution inference
│   ├── offline.py               inference loading without pretrained backbones, weights-only export
│   ├── visualize.py             overlays, error maps, per-tile metrics
│   └── utils.py, tables.py      config, LR schedule, checkpoints, early stopping, report tables
├── scripts/                     command-line entry points (see "Reproducing")
├── configs/                     final_v2_{teacher,student}.yaml (final model), palette.yaml, and the
│                                configs of earlier / intermediate experiments (kept because tests and the
│                                benchmark script reference them)
├── tests/                       pytest suite (CPU; data-dependent tests skip if the data is absent)
├── splits_full_v2/              final manifests: labeled / val / test / unlabeled (+ new-data report)
├── splits/                      manifests of the earlier sub-dataset experiments
├── train_final_v2.ipynb         pipeline notebook (source)
├── train_final_v2_executed.ipynb  notebook with all outputs of the actual run
├── verify_masks.ipynb           mask / palette inspection notebook
├── checkpoints/                 best Teacher + Student (weights only) + SHA256SUMS
├── pretrained*/                 config.json / SOURCE.json of the pretrained backbones (no weights)
├── outputs/                     logs, train_log.jsonl, validation history, test metrics, per-country
│   │                            tables and benchmarks of the final models and of the earlier baselines
│   ├── final_v2_teacher/ final_v2_student/   final runs (eval_test*/, val/, train_log.jsonl, ...)
│   ├── final_v2_results/        result tables and summary of the final models
│   ├── final_v2_efficiency/     inference benchmark of the final Teacher and Student
│   ├── final_v2_logs/           pipeline, training, readiness and data-preparation logs
│   └── teacher/ student/ student_b2/ efficiency/   earlier SegFormer B5 / B0 / B2 baselines
├── inference_examples/          qualitative test-set examples (see inference_examples/README.md)
└── docs/
    ├── ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md   why each algorithm / training choice; comparative analysis (tables + figures)
    └── figures/                 figures of that analysis
```"""
    txt = f"""# RS-MUCA Final Model: road-barrier segmentation (HERE satellite imagery)

This folder contains the complete code, configurations, split manifests, notebooks, logs, results,
qualitative examples and the best checkpoints of the **final delivered model**:

* a **DINOv3 ViT-L/16 Teacher** (ViTDet-style feature pyramid + SegFormer head, 336.6 M parameters), trained
  with supervision on the labeled tiles;
* a **SegFormer-B3 Student** (47.2 M parameters), trained with the RS-MUCA semi-supervised objective and
  knowledge distillation from the frozen Teacher on the labeled tiles plus an unlabeled pool, which was
  expanded with new HERE imagery.

Eight classes: background, guardrail, double_guardrail, jersey_barrier, wall_flat, tunnel_wall,
overpass_fence, unknown_barrier. Methods, hyperparameters, data statistics and all results are documented in
**`TECHNICAL_REPORT.md`**. A discussion of *why* each algorithm and training choice was made, together with a
comparative performance analysis (Teacher vs Student, and vs the earlier SegFormer baselines ; empirical tables and figures, plus visual test-set examples) is
**`docs/ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md`**.

## Final results (held-out test set)

{test_block}

### Inference efficiency

{eff_block}

## Folder structure

{tree}

## 1. Environment

Training used Python 3.10, PyTorch 2.5.1 (CUDA 12.1 wheels) and transformers 4.57.1 on one NVIDIA Tesla T4
(16 GB); see `environment/system_info.json`. DINOv3 support needs transformers >= 4.56.

```bash
cd finalcode
python3.10 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # exact versions of the training run (CUDA 12.1 wheels)
# other CUDA version / CPU only: first install torch==2.5.1 + torchvision==0.20.1 for your platform from
# https://pytorch.org, then: pip install -r requirements.txt --no-deps
# conda alternative: conda env create -f environment/environment.yml
python -m pytest -q tests                # CPU; data-dependent tests skip when the data is absent
```

All commands below are run from this folder. Optional environment variables:

| variable | default | meaning |
|---|---|---|
| `RSMUCA_DATA_ROOT` | this folder | base for the relative image/mask paths in the manifests |
| `RSMUCA_OUTPUT_ROOT` | `./outputs` | where training/evaluation write their results |
| `RSMUCA_ROOT`, `RSMUCA_PYTHON` | cwd, current interpreter | used by the notebooks |

Inference and evaluation run on a GPU with >= 8 GB (CPU also works, slowly). Training needs about 13 GB of
GPU memory: peak 11.9 GB (Teacher) and 12.6 GB (Student) at crop 1024 with gradient checkpointing.

## 2. Data (not included)

The raw datasets are not part of this export. Place them, or symlink them, under this folder (or under
`$RSMUCA_DATA_ROOT`) with this layout:

```
fulldata/data/<CTY>/{{train,test}}/{{images,masks}}/<x>-<y>-<z>_<quadkey>.png   # labeled HERE dataset
                                                                              # CTY in AUT BEL DEU FRA NLD
fulldata_v2_new/unlabelled_data/<CTY>_batch_<n>/<x>-<y>-<z>_<quadkey>.jpeg   # newly delivered unlabeled imagery
subdata/subdata/...                                                           # earlier sub-dataset (only
                                                                              # for the 214-tile "previous test")
```

Tiles are 2048x2048 RGB at zoom 17. Masks are RGB palette images; `configs/palette.yaml` holds the verified
colour-to-class mapping. The manifests in `splits_full_v2/` list exactly which tiles were used:

| file | tiles | role |
|---|---:|---|
| `labeled.csv` | 809 | supervised training (Teacher and Student) |
| `val.csv` | 729 | checkpoint selection and early stopping (geographic hold-out) |
| `test.csv` | 857 | final evaluation only |
| `unlabeled.csv` | 5,465 | Student unlabeled pool: 3,237 tiles of the original delivery + 2,228 new verified tiles |

`new_tiles_all.csv` and `new_data_report.json` record the verification of every new file: integrity,
duplicates and geographic leakage.

To regenerate the splits from the raw data (the results used the committed manifests):

```bash
python scripts/prepare_splits.py --data-root fulldata/data --out splits_full          # base split, seed 42
python scripts/prepare_v2_data.py --zip uploads/new_unlabelled_data.zip \\
        --extract-dir fulldata_v2_new --out splits_full_v2                              # verify + merge new data
python scripts/check_final_v2_ready.py                                                # pre-training gate
```

## 3. Pretrained backbones (needed for training only)

Both models are initialised from the original pretrained weights, never from earlier checkpoints:

* **SegFormer MiT-B3** (`nvidia/mit-b3`, ImageNet-1k):
  `python scripts/download_pretrained.py --models nvidia/mit-b3 --safetensors` writes `pretrained/mit-b3/`.
* **DINOv3 ViT-L/16 LVD-1689M** (Meta; gated, accept the DINOv3 licence and `huggingface-cli login`): either
  `python scripts/download_pretrained.py --models facebook/dinov3-vitl16-pretrain-lvd1689m --out pretrained_weights`
  (writes `pretrained_weights/dinov3-vitl16-pretrain-lvd1689m/`, the path used by the configs), or convert
  the original Meta checkpoint:
  `python scripts/convert_dinov3_checkpoint.py --pth pretrained_weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --out pretrained_weights/dinov3-vitl16-pretrain-lvd1689m`.
  The SHA-256 of the file used is in `pretrained_weights/*.sha256`, and conversion details are in
  `.../SOURCE.json`.

The weights are not redistributed here because of licence and size. Their `config.json` files are included,
so the trained checkpoints load without them.

## 4. Reproducing training and evaluation

Option A runs the whole pipeline headless, with checkpoint recovery:

```bash
nohup setsid python scripts/run_final_v2.py > outputs/final_v2_logs/run_final_v2.out 2>&1 &
```

It executes `train_final_v2.ipynb`. The steps are: new-data verification, readiness gate, pre-flight tests,
Teacher, Student, test evaluation, comparison tables, efficiency benchmark, and the report's results. Each
stage resumes from `latest.pt` and finished stages are skipped. On the T4, the Teacher took about 43.5 h
(16,000 updates); the run times of all stages are listed in `TECHNICAL_REPORT.md`.

Option B runs the individual steps:

```bash
python scripts/train_teacher.py --config configs/final_v2_teacher.yaml [--resume]   # -> outputs/final_v2_teacher/
python scripts/train_student.py --config configs/final_v2_student.yaml [--resume]   # uses final_v2_teacher/best.pt
python scripts/evaluate.py --stage teacher --config configs/final_v2_teacher.yaml --split test
python scripts/evaluate.py --stage student --config configs/final_v2_student.yaml --split test
python scripts/evaluate.py --stage student --config configs/final_v2_student.yaml --split test \\
       --tag prev_test --set paths.splits_dir=splits paths.data_root=subdata/subdata      # 214-tile previous test
python scripts/benchmark_efficiency.py --stages final_v2_teacher final_v2_student
```

To evaluate the shipped checkpoints instead of retraining, add
`--checkpoint checkpoints/final_v2_teacher_best.pt` (or `..._student_best.pt`) to `evaluate.py`. The outputs
then go to `outputs/final_v2_*/eval_test/`.

The key settings are in `configs/final_v2_*.yaml`:
* Teacher: 16,000 updates, AdamW, lr 2e-5, warm-up 500, validation every 1,000.
* Student: 16,000 updates, validation every 500.
* Both: early stopping with patience 5,000 updates, min_delta 0.002 FG mIoU, never before update 10,000.
* Crops 1024x1024, sliding-window evaluation (1024, overlap 0.25).
* Checkpoint selection by validation FG mIoU.

## 5. Checkpoints

| file | model | params | step | val FG mIoU | size | config |
|---|---|---:|---:|---:|---:|---|
{ck_rows}

`checkpoints/SHA256SUMS` lets you verify the files: `cd checkpoints && sha256sum -c SHA256SUMS`.

```python
import torch
from rsmuca.utils import load_config
from rsmuca.engine import load_palette
from rsmuca.offline import load_for_inference
from rsmuca.data import read_rgb, to_tensor
from rsmuca.inference import sliding_window_logits

cfg = load_config("configs/final_v2_student.yaml")              # or final_v2_teacher.yaml
pal = load_palette(cfg)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, meta = load_for_inference("student", cfg, "checkpoints/final_v2_student_best.pt", pal.num_classes, dev)
img = to_tensor(read_rgb("path/to/tile.png"))[None].to(dev)      # normalised (ImageNet mean/std)
probs = sliding_window_logits(model, img, pal.num_classes, window=1024, overlap=0.25, batch_windows=2)
pred = probs.argmax(1)[0].cpu().numpy()                          # class IDs (0 = background)
color = pal.colorize(pred)                                       # RGB in the dataset palette
```

## 6. Inference commands

```bash
# any images -> <stem>_pred.png (class IDs), <stem>_color.png (palette), <stem>_overlay.jpg
python scripts/predict.py --stage student --config configs/final_v2_student.yaml \\
       --checkpoint checkpoints/final_v2_student_best.pt --inputs path/to/*.png --out predictions/student
python scripts/predict.py --stage teacher --config configs/final_v2_teacher.yaml \\
       --checkpoint checkpoints/final_v2_teacher_best.pt --inputs path/to/*.png --out predictions/teacher

# regenerate the qualitative test-set examples (needs the test data)
python scripts/make_v2_inference_examples.py --teacher-ckpt checkpoints/final_v2_teacher_best.pt \\
       --student-ckpt checkpoints/final_v2_student_best.pt --out inference_examples_regenerated
```

## 7. Qualitative examples

`inference_examples/` holds 10–15 held-out test tiles. They cover every barrier class, all five test
countries, successes, failures, a barrier-free scene and the largest Teacher/Student disagreement.

For each tile it contains:
* the original image;
* the ground-truth mask;
* the Teacher and Student predictions (colour and class IDs);
* overlays and error maps;
* a side-by-side `comparison.png` with titles and the class legend.

`overview_all_examples.png` shows them all on one sheet. The selection protocol is in
`inference_examples/README.md`.

## 8. Notes

* Validation (729 tiles) was used only for checkpoint selection and early stopping. The test set (857 tiles)
  was used only once, for the final evaluation of the selected checkpoints.
* `outputs/` includes the earlier SegFormer baselines (B5 Teacher, B0 / B2 Students) so the comparisons in
  the reports can be traced to their source files.
* Limitations and caveats: see `TECHNICAL_REPORT.md`.
"""
    (fc / "README.md").write_text(txt)

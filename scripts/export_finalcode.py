"""Build the self-contained ``finalcode/`` folder and ``finalcode.zip`` for Final Model V2.

    .venv-final/bin/python scripts/export_finalcode.py            # -> finalcode/ + finalcode.zip
    .venv-final/bin/python scripts/export_finalcode.py --no-zip

Contents: source code (rsmuca/, scripts/, tests/), configs, split manifests (paths made relative),
notebooks (source + executed), weights-only best Teacher/Student checkpoints, the technical report,
logs / curves / metrics / benchmarks (no checkpoints), the qualitative inference examples, pinned
dependencies and environment information. Raw datasets, virtual environments, caches, pretrained
backbone weights, intermediate checkpoints and credentials are never copied.

Original project files are only read. Absolute machine paths are rewritten (see PORTABILITY.md in
the export), and the export fails if any remain or if anything looks like a credential.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

R = str(ROOT)
HOME = str(Path.home())
USER = Path.home().name
JUPYTER_HOME = str(Path("/home") / "jupyter")     # JupyterLab user's home on the training VM
TEXT_EXT = {".py", ".ipynb", ".md", ".json", ".jsonl", ".csv", ".log", ".out", ".yaml", ".yml", ".txt",
            ".sha256", ".cfg", ".toml", ".ini", ".sh"}
RESULT_EXT = {".json", ".jsonl", ".csv", ".png", ".jpg", ".md", ".txt", ".log", ".out", ".yaml", ".sha256"}
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "pred", "_synthetic_smoke", "_cache", ".pytest_cache"}
SECRET_PATTERNS = [r"hf_[A-Za-z0-9]{30,}", r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
                   r"ghp_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9]{32,}", r"ya29\.[A-Za-z0-9_-]{20,}",
                   r"\"(?:token|password|api_key|secret)\"\s*:\s*\"[^\"]{8,}\""]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?!anthropic\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
FORBIDDEN = [R, HOME, USER, JUPYTER_HOME]

OUTPUT_DIRS_V2 = ["final_v2_teacher", "final_v2_student", "final_v2_results", "final_v2_efficiency",
                  "final_v2_logs"]
# earlier SegFormer baselines (B5 Teacher, B0 / B2 Students) kept for comparison; the superseded V1 final
# model (outputs/final_*, train_final*.ipynb, splits_full/, its report) is deliberately NOT exported
OUTPUT_DIRS_PREV = ["teacher", "student", "student_b2", "efficiency"]
NOTEBOOKS = ["train_final_v2.ipynb", "train_final_v2_executed.ipynb", "verify_masks.ipynb"]
V1_FILES = {"scripts/build_final_notebook.py", "scripts/check_final_ready.py"}   # V1-only pipeline scripts
V1_OUTPUT_SKIP = ("v1_artifacts.sha256", "_curves.png")   # V1 hash record; curves that overlay V1
PRETRAINED_META = ["pretrained/mit-b3/config.json", "pretrained/mit-b3/preprocessor_config.json",
                   "pretrained/mit-b3/SOURCE.json",
                   "pretrained_weights/dinov3-vitl16-pretrain-lvd1689m/config.json",
                   "pretrained_weights/dinov3-vitl16-pretrain-lvd1689m/SOURCE.json",
                   "pretrained_weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth.sha256"]
for v in ("b0", "b2", "b5"):
    PRETRAINED_META += [f"pretrained/mit-{v}/config.json", f"pretrained/mit-{v}/SOURCE.json"]
# third-party distributions the code imports (pinned from the training environment)
REQ_DISTS = ["torch", "torchvision", "transformers", "huggingface-hub", "safetensors", "tokenizers", "numpy",
             "pandas", "pillow", "matplotlib", "PyYAML", "tqdm", "nbformat", "nbclient", "ipykernel",
             "pytest"]


# --------------------------------------------------------------------------- sanitising
def sanitize_text(s: str, csv_like: bool = False) -> str:
    s = s.replace(f'Path("{R}")', 'Path(os.environ.get("RSMUCA_ROOT", os.getcwd()))')
    s = s.replace(f'os.environ.get("RSMUCA_ROOT", "{R}")', 'os.environ.get("RSMUCA_ROOT", os.getcwd())')
    s = s.replace('os.environ.get("RSMUCA_PYTHON", sys.executable)', 'os.environ.get("RSMUCA_PYTHON", sys.executable)')
    s = s.replace(f"cd {R} &&", 'cd "${RSMUCA_ROOT:-.}" &&')
    s = s.replace(f"cd {R}", "cd /path/to/finalcode")
    s = s.replace(f"--notebook-dir {R}", "--notebook-dir /path/to/finalcode")
    if csv_like:
        s = s.replace(R + "/", "")
    s = s.replace(R, "<PROJECT_ROOT>")
    s = s.replace(JUPYTER_HOME, "<JUPYTER_HOME>")
    s = s.replace(HOME, "<HOME>")
    s = s.replace(USER, "<user>")
    return s


def sanitize_obj(o):
    if isinstance(o, str):
        return sanitize_text(o)
    if isinstance(o, list):
        return [sanitize_obj(x) for x in o]
    if isinstance(o, dict):
        return {sanitize_text(k) if isinstance(k, str) else k: sanitize_obj(v) for k, v in o.items()}
    return o


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in TEXT_EXT:
        txt = src.read_text(encoding="utf-8", errors="strict")
        if src.suffix == ".ipynb":
            nb = json.loads(txt)
            nb = sanitize_obj(nb)
            for cell in nb.get("cells", []):          # executed notebooks: drop Jupyter widget/session ids
                cell.get("metadata", {}).pop("execution", None)
            dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            dst.write_text(sanitize_text(txt, csv_like=src.suffix == ".csv"), encoding="utf-8")
    else:
        shutil.copyfile(src, dst)


def copy_tree(src: Path, dst: Path, exts=None, max_mb: float = 25.0, skip_names=()) -> list[str]:
    skipped = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if any(part in SKIP_DIRS for part in rel.parts) or p.is_dir():
            continue
        if p.suffix in (".pt", ".pth", ".bin", ".safetensors", ".lock", ".pyc") or p.name in skip_names \
                or ".attempt" in p.name:
            skipped.append(str(rel))
            continue
        if exts is not None and p.suffix.lower() not in exts:
            skipped.append(str(rel))
            continue
        if p.stat().st_size > max_mb * 2 ** 20:
            skipped.append(f"{rel} (>{max_mb} MB)")
            continue
        copy_file(p, dst / rel)
    return skipped


# --------------------------------------------------------------------------- portability patches
DATA_OLD = '''    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
'''
DATA_NEW = '''    with open(path, newline="") as fh:
        recs = list(csv.DictReader(fh))
    # finalcode export: manifests store image/mask paths relative to the data root
    # ($RSMUCA_DATA_ROOT, default: the project root); absolute paths are used unchanged.
    base = Path(os.environ.get("RSMUCA_DATA_ROOT") or Path(__file__).resolve().parents[1])
    for r in recs:
        for k in ("image", "mask"):
            if r.get(k) and not Path(r[k]).is_absolute():
                r[k] = str(base / r[k])
    return recs
'''
EVAL_OLD = '    model = build_model({**cfg["model"], "grad_checkpointing": False}, num_classes, PROJECT_ROOT)\n'
EVAL_NEW = ('    # finalcode export: identical to build_model when the pretrained backbone is present; otherwise\n'
            '    # the same architecture is built from the bundled config.json (weights come from the checkpoint)\n'
            '    model = build_for_inference(cfg["model"], num_classes, PROJECT_ROOT)\n')
EVAL_IMP_OLD = "from rsmuca.models import build_model, strip_checkpoint_wrappers  # noqa: E402\n"
EVAL_IMP_NEW = EVAL_IMP_OLD + "from rsmuca.offline import build_for_inference  # noqa: E402\n"


def patch(path: Path, old: str, new: str) -> None:
    s = path.read_text()
    if s.count(old) != 1:
        raise RuntimeError(f"portability patch failed for {path}: anchor found {s.count(old)} times")
    path.write_text(s.replace(old, new))


CFG_HEADERS = {
    "final_v2_teacher.yaml": "# Final model, Stage 1: supervised DINOv3 ViT-L/16 Teacher (labeled tiles only), trained from the\n"
                             "# original pretrained DINOv3 weights. Outputs: outputs/final_v2_teacher/.\n",
    "final_v2_student.yaml": "# Final model, Stage 2: SegFormer-B3 Student trained from the original nvidia/mit-b3 weights with the\n"
                             "# RS-MUCA semi-supervised objective + distillation from the frozen final Teacher, on the labeled tiles\n"
                             "# and the 5,465-tile unlabeled pool. Outputs: outputs/final_v2_student/.\n",
}


def clean_final_config_comments(fc: Path) -> None:
    """Comment-only edit of the exported final configs: drop comments that refer to the superseded V1 model.
    The parsed YAML is asserted to be unchanged."""
    import yaml
    for name, header in CFG_HEADERS.items():
        p = fc / "configs" / name
        src = p.read_text()
        lines = src.splitlines(True)
        while lines and lines[0].lstrip().startswith("#"):
            lines.pop(0)                                   # old header block
        out = []
        for l in lines:
            if "#" in l and re.search(r"V1|v1", l.split("#", 1)[1]):
                code = l.split("#", 1)[0].rstrip()
                if code:
                    out.append(code + "\n")
                continue
            out.append(l)
        new = header + "".join(out)
        if yaml.safe_load(new) != yaml.safe_load(src):
            raise RuntimeError(f"comment cleaning changed the content of {name}")
        p.write_text(new)


def apply_patches(fc: Path) -> None:
    clean_final_config_comments(fc)
    d = fc / "rsmuca" / "data.py"
    patch(d, DATA_OLD, DATA_NEW)
    s = d.read_text()
    if "\nimport os\n" not in s:
        d.write_text(s.replace("import csv\n", "import csv\nimport os\n", 1))
    e = fc / "scripts" / "evaluate.py"
    patch(e, EVAL_IMP_OLD, EVAL_IMP_NEW)
    patch(e, EVAL_OLD, EVAL_NEW)
    t = fc / "tests" / "test_v2.py"
    patch(t, 'open(ROOT / "splits_full" / "labeled.csv")', 'open(ROOT / "splits_full_v2" / "labeled.csv")')
    # The ImageNet MiT-B3 init weights are not shipped (fetched by scripts/download_pretrained.py); the one
    # test that builds a Student from them is skipped until they are downloaded.
    tf = fc / "tests" / "test_final_model.py"
    patch(tf, "@needs_cuda\ndef test_student_objective_all_losses_finite_grads_and_frozen_teacher(",
          "@needs_cuda\n" + "@pytest.mark.skipif(not any((PROJECT_ROOT / 'pretrained' / 'mit-b3' / f).is_file()\n"
          "                                  for f in ('model.safetensors', 'pytorch_model.bin')),\n"
          "                   reason='MiT-B3 ImageNet weights not downloaded (python scripts/download_pretrained.py)')\n"
          "def test_student_objective_all_losses_finite_grads_and_frozen_teacher(")


def _is_v1(v) -> bool:
    v = str(v)
    return (" V1" in v or v.startswith("V1") or "(final)" in v or v in ("final_teacher", "final_student")
            or "outputs/final_teacher" in v or "outputs/final_student" in v)


def strip_v1_outputs(fc: Path) -> None:
    """Remove the superseded V1 model from the exported V2 result files (rows / keys / columns naming it)."""
    import pandas as pd
    for d in ("final_v2_results", "final_v2_efficiency", "final_v2_logs"):
        base = fc / "outputs" / d
        if not base.is_dir():
            continue
        for p in list(base.rglob("*")):
            if not p.is_file():
                continue
            if p.name.endswith(V1_OUTPUT_SKIP):
                p.unlink(); continue
            if p.suffix == ".csv":
                df = pd.read_csv(p)
                keep = ~df.apply(lambda r: any(_is_v1(x) for x in r.values), axis=1)
                df = df.loc[keep, [c for c in df.columns if not _is_v1(c)]]
                if df.empty:
                    p.unlink()
                else:
                    df.to_csv(p, index=False)
            elif p.suffix == ".json":
                def walk(o):
                    if isinstance(o, dict):
                        return {k: walk(v) for k, v in o.items() if not _is_v1(k)}
                    if isinstance(o, list):
                        return [walk(x) for x in o if not (isinstance(x, dict) and any(_is_v1(v) for v in x.values()
                                                                                       if isinstance(v, str)))]
                    return o
                try:
                    p.write_text(json.dumps(walk(json.loads(p.read_text())), indent=1))
                except json.JSONDecodeError:
                    pass


# --------------------------------------------------------------------------- checkpoints
def export_checkpoints(fc: Path) -> list[dict]:
    import torch
    from rsmuca.offline import export_weights_only
    out = fc / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for stage, src_dir, name in (("teacher", "final_v2_teacher", "final_v2_teacher_best.pt"),
                                 ("student", "final_v2_student", "final_v2_student_best.pt")):
        src = ROOT / "outputs" / src_dir / "best.pt"
        dst = out / name
        meta = export_weights_only(src, dst)
        st = torch.load(dst, map_location="cpu", weights_only=False)
        st = sanitize_obj_ckpt(st)
        torch.save(st, dst)
        n = sum(v.numel() for v in st["model"].values() if v.is_floating_point())
        info.append({"file": name, "stage": stage, "step": meta.get("step"),
                     "val_fg_miou": meta.get("best_metric"), "params_M": round(n / 1e6, 2),
                     "bytes": dst.stat().st_size, "sha256": sha256(dst),
                     "config": f"configs/{src_dir}.yaml", "source": f"outputs/{src_dir}/best.pt"})
        del st, meta
    with open(out / "SHA256SUMS", "w") as fh:
        for i in info:
            fh.write(f"{i['sha256']}  {i['file']}\n")
    (out / "checkpoints.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def sanitize_obj_ckpt(st: dict) -> dict:
    for k in ("config", "val", "class_names", "exported_from", "note"):
        if k in st:
            st[k] = sanitize_obj(st[k])
    return st


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- environment
def write_environment(fc: Path) -> None:
    env = fc / "environment"
    env.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                            check=True).stdout
    freeze = "\n".join(l for l in freeze.splitlines() if not l.startswith("-e ") and " @ file:" not in l)
    (env / "pip_freeze_training_env.txt").write_text(freeze + "\n")
    vers = {}
    for line in freeze.splitlines():
        if "==" in line:
            n, v = line.split("==", 1)
            vers[n.lower().replace("_", "-")] = (n, v)
    req = ["# Final Model V2 - pinned from the training environment (Python %s, CUDA 12.1 wheels)"
           % platform.python_version(),
           "# CPU-only / other CUDA: install torch/torchvision for your platform first, then the rest.",
           "--extra-index-url https://download.pytorch.org/whl/cu121"]
    missing = []
    for d in REQ_DISTS:
        k = d.lower().replace("_", "-")
        if k in vers:
            req.append(f"{vers[k][0]}=={vers[k][1]}")
        else:
            missing.append(d)
    (fc / "requirements.txt").write_text("\n".join(req) + "\n")
    import torch
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "not_installed_optional": missing}
    try:
        info["nvidia_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                               capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        pass
    import transformers
    info["transformers"] = transformers.__version__
    (env / "system_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (env / "environment.yml").write_text(
        "name: rsmuca-v2\nchannels: [conda-forge]\ndependencies:\n"
        f"  - python={'.'.join(platform.python_version_tuple()[:2])}\n  - pip\n  - pip:\n"
        "      - -r ../requirements.txt\n")


# --------------------------------------------------------------------------- verification
def scan(fc: Path) -> list[str]:
    problems = []
    for p in fc.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in TEXT_EXT or p.suffix == "":
            try:
                t = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for f in FORBIDDEN:
                if f and f in t:
                    problems.append(f"{p.relative_to(fc)}: contains machine-specific string {f!r}")
            for pat in SECRET_PATTERNS:
                if re.search(pat, t):
                    problems.append(f"{p.relative_to(fc)}: matches credential pattern {pat}")
            m = EMAIL.search(t)
            if m and not m.group(0).endswith(("@example.com", "@users.noreply.github.com")):
                problems.append(f"{p.relative_to(fc)}: contains e-mail-like string {m.group(0)!r}")
        if p.suffix in (".pt",) and p.parent.name != "checkpoints":
            problems.append(f"{p.relative_to(fc)}: unexpected checkpoint")
        if p.name in (".env", "credentials.json") or p.suffix in (".pem", ".key"):
            problems.append(f"{p.relative_to(fc)}: credential-like file")
    return problems


def compile_notebooks(fc: Path) -> list[str]:
    errs = []
    for nbp in fc.glob("*.ipynb"):
        nb = json.loads(nbp.read_text())
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
            try:
                compile(src, f"{nbp.name}[{i}]", "exec")
            except SyntaxError as e:
                errs.append(f"{nbp.name} cell {i}: {e}")
    return errs


def make_zip(fc: Path, zpath: Path) -> dict:
    tmp = zpath.with_suffix(".zip.partial")
    stored = {".pt", ".png", ".jpg", ".jpeg", ".zip"}
    n = 0
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for p in sorted(fc.rglob("*")):
            if p.is_file():
                arc = Path(fc.name) / p.relative_to(fc)
                ct = zipfile.ZIP_STORED if p.suffix.lower() in stored else zipfile.ZIP_DEFLATED
                z.write(p, arc.as_posix(), compress_type=ct, compresslevel=6 if ct == zipfile.ZIP_DEFLATED else None)
                n += 1
    os.replace(tmp, zpath)
    os.chmod(zpath, 0o644)
    return {"files": n, "bytes": zpath.stat().st_size}


def verify_zip(fc: Path, zpath: Path) -> dict:
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC error in {bad}")
        names = {i.filename: i.file_size for i in z.infolist()}
    local = {(Path(fc.name) / p.relative_to(fc)).as_posix(): p.stat().st_size for p in fc.rglob("*") if p.is_file()}
    if names != local:
        diff = set(names.items()) ^ set(local.items())
        raise RuntimeError(f"zip listing differs from folder: {sorted(diff)[:10]}")
    return {"entries": len(names), "crc_ok": True}


REQUIRED = ["README.md", "TECHNICAL_REPORT.md", "PORTABILITY.md", "requirements.txt",
            "environment/pip_freeze_training_env.txt", "environment/system_info.json",
            "rsmuca/models.py", "rsmuca/semi.py", "rsmuca/losses.py", "rsmuca/data.py", "rsmuca/engine.py",
            "rsmuca/inference.py", "rsmuca/metrics.py", "rsmuca/offline.py", "rsmuca/visualize.py",
            "scripts/prepare_splits.py", "scripts/prepare_v2_data.py", "scripts/train_teacher.py",
            "scripts/train_student.py", "scripts/evaluate.py", "scripts/predict.py",
            "scripts/benchmark_efficiency.py", "scripts/make_v2_inference_examples.py", "scripts/run_final_v2.py",
            "configs/final_v2_teacher.yaml", "configs/final_v2_student.yaml", "configs/palette.yaml",
            "splits_full_v2/labeled.csv", "splits_full_v2/unlabeled.csv", "splits_full_v2/val.csv",
            "splits_full_v2/test.csv", "splits_full_v2/new_data_report.json",
            "train_final_v2.ipynb", "train_final_v2_executed.ipynb", "scripts/render_final_report.py",
            "checkpoints/final_v2_teacher_best.pt", "checkpoints/final_v2_student_best.pt",
            "checkpoints/SHA256SUMS",
            "outputs/final_v2_teacher/train_log.jsonl", "outputs/final_v2_student/train_log.jsonl",
            "outputs/final_v2_teacher/eval_test/results.json", "outputs/final_v2_student/eval_test/results.json",
            "outputs/final_v2_results", "outputs/final_v2_efficiency", "outputs/final_v2_logs",
            "inference_examples/README.md", "inference_examples/overview_all_examples.png",
            "docs/ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md", "docs/figures/fig4_validation_curves.png",
            "docs/figures/fig2_per_class_iou_full_test.png", "docs/figures/fig7_confusion_matrices.png",
            "scripts/make_analysis_doc.py",
            "pretrained/mit-b3/config.json", "pretrained_weights/dinov3-vitl16-pretrain-lvd1689m/config.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(ROOT / "finalcode"))
    ap.add_argument("--examples", default=str(ROOT / "outputs" / "final_v2_inference_examples"))
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="DEBUG: tolerate missing results")
    args = ap.parse_args()
    fc = Path(args.dest)
    if fc.exists():
        # in progress (marker) or a finished export (marker removed at the end; MANIFEST + TECHNICAL_REPORT written)
        ours = (fc / ".finalcode_export").is_file() or all(
            (fc / f).is_file() for f in ("MANIFEST.txt", "TECHNICAL_REPORT.md", "PORTABILITY.md"))
        if not ours:
            sys.exit(f"{fc} exists and was not created by this script; refusing to overwrite it")
        shutil.rmtree(fc)
    fc.mkdir(parents=True)
    (fc / ".finalcode_export").write_text("created by scripts/export_finalcode.py\n")

    log = {"skipped": {}}
    for d in ("rsmuca", "scripts", "tests", "configs"):
        log["skipped"][d] = copy_tree(ROOT / d, fc / d, exts={".py", ".yaml", ".yml"})
    for d in ("splits_full_v2", "splits"):
        if (ROOT / d).is_dir():
            log["skipped"][d] = copy_tree(ROOT / d, fc / d, exts={".csv", ".json", ".txt", ".md"})
    for nb in NOTEBOOKS:
        if (ROOT / nb).is_file():
            copy_file(ROOT / nb, fc / nb)
    for rel in PRETRAINED_META:
        if (ROOT / rel).is_file():
            copy_file(ROOT / rel, fc / rel)
    for d in OUTPUT_DIRS_V2 + OUTPUT_DIRS_PREV:
        if (ROOT / "outputs" / d).is_dir():
            log["skipped"][f"outputs/{d}"] = copy_tree(ROOT / "outputs" / d, fc / "outputs" / d, exts=RESULT_EXT,
                                                       skip_names=("pipeline.lock",))
    strip_v1_outputs(fc)
    for rel in V1_FILES:
        (fc / rel).unlink(missing_ok=True)
    for f in ("teacher_vs_student_iou.csv", "teacher_vs_student_iou.json", "teacher_vs_student_iou.png"):
        if (ROOT / "outputs" / f).is_file():
            copy_file(ROOT / "outputs" / f, fc / "outputs" / f)
    ex = Path(args.examples)
    if ex.is_dir():
        log["skipped"]["inference_examples"] = copy_tree(ex, fc / "inference_examples", max_mb=60)
    (fc / "docs").mkdir()
    # algorithms / training discussion + comparative (empirical + visual) analysis, with its figures
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_analysis_doc.py"), "--out", str(fc / "docs"),
                    "--examples", str(ex if ex.is_dir() else fc / "inference_examples"),
                    "--examples-rel", "../inference_examples"], check=True)
    ad = fc / "docs" / "ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md"
    ad.write_text(sanitize_text(ad.read_text()))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "render_final_report.py"),
                    "--doc", str(ROOT / "FINAL_MODEL_REPORT.md")], check=True)
    report = sanitize_text((ROOT / "FINAL_MODEL_REPORT.md").read_text())
    (fc / "TECHNICAL_REPORT.md").write_text(
        "> Paths are relative to this folder: `outputs/...` holds the logs, metrics and benchmarks of the training "
        "run (no checkpoints), the best checkpoints are in `checkpoints/`, the qualitative examples in "
        "`inference_examples/`, and the design rationale with the comparative performance analysis in "
        "`docs/ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md`.\n\n" + report)

    apply_patches(fc)
    write_environment(fc)
    log["checkpoints"] = export_checkpoints(fc)
    from finalcode_docs import write_portability, write_readme   # scripts/finalcode_docs.py
    write_portability(fc, DATA_OLD, DATA_NEW, EVAL_OLD, EVAL_NEW)
    write_readme(fc, log["checkpoints"], ROOT / "FINAL_MODEL_REPORT.md")

    missing = [r for r in REQUIRED if not (fc / r).exists()]
    problems = scan(fc) + compile_notebooks(fc)
    (fc / ".finalcode_export").unlink()
    manifest = sorted((p.relative_to(fc).as_posix(), p.stat().st_size) for p in fc.rglob("*") if p.is_file())
    (fc / "MANIFEST.txt").write_text("".join(f"{s:>12d}  {n}\n" for n, s in manifest))
    if missing and not args.allow_missing:
        sys.exit(f"missing required files: {missing}")
    if problems:
        sys.exit("export check failed:\n  " + "\n  ".join(problems[:50]))
    for p in [fc, *fc.rglob("*")]:
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    total = sum(s for _, s in manifest)
    print(f"finalcode: {len(manifest)} files, {total / 2**30:.2f} GiB; missing {missing}")
    if not args.no_zip:
        zpath = fc.parent / "finalcode.zip"
        z = make_zip(fc, zpath)
        v = verify_zip(fc, zpath)
        print(f"zip: {zpath} {z['bytes'] / 2**30:.2f} GiB, {v['entries']} entries, CRC ok")
    json.dump(log, open(ROOT / "outputs" / "final_v2_logs" / "export_finalcode.json", "w"), indent=2)


if __name__ == "__main__":
    main()

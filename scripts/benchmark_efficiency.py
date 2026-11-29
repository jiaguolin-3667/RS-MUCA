"""Inference efficiency of the trained Teacher (SegFormer-B5) and Students (SegFormer-B0, -B2).

    python scripts/benchmark_efficiency.py                         # every model with a best.pt, FP32 + FP16
    python scripts/benchmark_efficiency.py --precision fp16        # one precision only
    python scripts/benchmark_efficiency.py --stages teacher student_b2   # selected models only

Models: teacher (outputs/teacher/best.pt), student (B0, outputs/student/best.pt),
student_b2 (B2 experiment, outputs/student_b2/best.pt).

Measures, for ONE 2048x2048 RGB image at batch size 1 on the current GPU, with identical
settings for every model (same input tensor, precision, warm-up, timed iterations and
synchronisation):
  * params_M   - total parameters of the inference model (encoder + 8-class decode head).
                 Training-only Student modules (CTSA, feature projector, EMA) are not part
                 of the checkpoint's inference model and are not counted.
  * latency_ms - mean (and std) wall time per image over --iters runs, after --warmup runs.

Timed region (per image): normalised input tensor already on the GPU -> ONE model forward on
the full 2048x2048 image (no sliding window, no tiling, no resizing) -> logits bilinearly
upsampled to 2048x2048 -> argmax -> torch.cuda.synchronize(). Checkpoint loading, image
decoding and the host->device copy are excluded. `model.eval()` + `torch.inference_mode()`.

CUDA out-of-memory (likely for the Teacher in FP32 on a 16 GB T4) is caught: that row is
written with status "OOM" and no latency, and the benchmark continues. The input resolution
is never reduced. Models are benchmarked one at a time and freed in between, with an optional
cool-down (--cooldown) so the T4's clock/thermal state is similar for each model; the SM
clock and temperature at the start of each timed run are recorded.

Results (<output_root>/efficiency/):
  teacher_student_benchmark.csv      one row per model x precision
  teacher_vs_student_efficiency.csv  Teacher vs each Student, per precision (param ratio, speed-up)
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca.data import read_manifest, read_rgb, to_tensor  # noqa: E402
from rsmuca.utils import PROJECT_ROOT, load_config, output_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_trained  # noqa: E402

SIZE = 2048
NUM_CLASSES = 8
STAGES = {  # stage -> (config, expected variant, label, stage recorded in the checkpoint)
    "teacher": ("configs/teacher.yaml", "b5", "Teacher SegFormer-B5", "teacher"),
    "student": ("configs/student.yaml", "b0", "Student SegFormer-B0 (RS-MUCA)", "student"),
    "student_b2": ("configs/student_b2.yaml", "b2", "Student SegFormer-B2 (RS-MUCA)", "student"),
    "final_teacher": ("configs/final_teacher.yaml", "vitl16", "Teacher DINOv3 ViT-L/16 + SegFormer head (final)",
                      "teacher"),
    "final_student": ("configs/final_student.yaml", "b3", "Student SegFormer-B3 (RS-MUCA, final)", "student"),
    "final_v2_teacher": ("configs/final_v2_teacher.yaml", "vitl16",
                         "Teacher DINOv3 ViT-L/16 + SegFormer head (final V2)", "teacher"),
    "final_v2_student": ("configs/final_v2_student.yaml", "b3", "Student SegFormer-B3 (RS-MUCA, final V2)", "student"),
}
TEACHERS = ("teacher", "final_teacher", "final_v2_teacher")
TEACHER_OF = {"final_student": "final_teacher", "final_v2_student": "final_v2_teacher"}   # every other Student is compared with the B5 Teacher
TIMED_REGION = "GPU tensor -> forward -> upsample to 2048x2048 -> argmax -> sync"


# --------------------------------------------------------------------------- inference
def predict_full(model, x, amp: bool) -> torch.Tensor:
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
        logits = model(x)
    logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return logits.argmax(1)


def predict_tiled(model, x, amp: bool, tile: int) -> torch.Tensor:
    _, _, h, w = x.shape
    pred = torch.empty(1, h, w, dtype=torch.long, device=x.device)
    for y in range(0, h, tile):
        for xx in range(0, w, tile):
            pred[:, y:y + tile, xx:xx + tile] = predict_full(model, x[:, :, y:y + tile, xx:xx + tile], amp)
    return pred


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _free(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def time_runs(fn, warmup: int, iters: int, dev: torch.device) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync(dev)
    times = []
    for _ in range(iters):
        _sync(dev)
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


# --------------------------------------------------------------------------- GPU state
def other_gpu_processes() -> list[str]:
    """Compute processes on the GPU other than this one (they would distort latency)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [l.strip() for l in q.splitlines() if l.strip() and l.split(",")[0].strip() != str(os.getpid())]


def gpu_clock_temp() -> tuple[str, str]:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        clk, temp = [v.strip() for v in q.stdout.splitlines()[0].split(",")]
        return clk, temp
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return "", ""


# --------------------------------------------------------------------------- core
def benchmark_model(model, x, precisions, mode: str, tile: int, warmup: int, iters: int) -> list[dict]:
    """Time ``model`` on ``x`` for each precision. ``mode``: "full" (single forward; OOM is
    reported, never worked around), "auto" (full, tiled fallback on OOM), or "tiled".
    Returns one dict per precision: status, mean/std (ms), mode description, clock, temp."""
    dev = x.device
    results = []
    for prec in precisions:
        amp = prec == "fp16"
        res = {"precision": prec, "status": "ok", "mean": None, "std": None, "mode": mode,
               "sm_clock_MHz": "", "temp_C": ""}
        try:
            with torch.inference_mode():
                used = mode
                if mode in ("full", "auto"):
                    try:
                        predict_full(model, x, amp)
                        _sync(dev)
                        used = "full"
                    except torch.cuda.OutOfMemoryError:
                        if mode == "full":
                            raise
                        _free(dev)
                        print(f"  [{prec}] full-image forward OOM -> tiled {tile}x{tile} (native resolution)")
                        used = "tiled"
                fn = (lambda: predict_full(model, x, amp)) if used == "full" \
                    else (lambda: predict_tiled(model, x, amp, tile))
                res["mode"] = used
                if dev.type == "cuda":
                    res["sm_clock_MHz"], res["temp_C"] = gpu_clock_temp()
                t = time_runs(fn, warmup, iters, dev)
            res["mean"] = statistics.fmean(t)
            res["std"] = statistics.stdev(t) if len(t) > 1 else 0.0
        except torch.cuda.OutOfMemoryError:
            res["status"] = "OOM"
        _free(dev)
        res["mode_desc"] = "full image, single forward" if res["mode"] == "full" \
            else f"tiled {tile}x{tile}, no overlap, batch 1"
        if res["status"] == "OOM":
            print(f"  [{prec}] OUT OF MEMORY at {SIZE}x{SIZE} (single forward) - recorded as OOM, resolution not reduced")
        else:
            print(f"  [{prec}] {res['mode_desc']}: {res['mean']:.2f} ± {res['std']:.2f} ms/image "
                  f"(SM {res['sm_clock_MHz']} MHz, {res['temp_C']} C at start)")
        results.append(res)
    return results


def load_stage(stage: str, ckpt: Path, dev: torch.device, overrides=()):
    cfg_path, variant, _, ckpt_stage = STAGES[stage]
    if not ckpt.is_file():
        raise FileNotFoundError(f"{stage} checkpoint not found: {ckpt}")
    model, st = load_trained(ckpt_stage, load_config(cfg_path, list(overrides)), ckpt, NUM_CLASSES, dev)
    if st.get("variant") not in (None, variant):
        raise ValueError(f"{ckpt} is SegFormer-{st['variant']}, expected {variant}")
    model.eval()
    return model, st


def load_input(image: str | None, dev: torch.device) -> tuple[torch.Tensor, str]:
    path = image or read_manifest(PROJECT_ROOT / "splits/test.csv")[0]["image"]
    img = read_rgb(path)
    if img.shape[:2] != (SIZE, SIZE):
        raise ValueError(f"{path} is {img.shape[1]}x{img.shape[0]}, expected {SIZE}x{SIZE}")
    return to_tensor(img)[None].to(dev), path


def make_row(stage, label, params_m, trainable_m, res, args, ckpt, st, gpu, others) -> dict:
    ok = res["status"] == "ok"
    return {
        "model": label,
        "stage": stage,
        "params_M": f"{params_m:.3f}",
        "trainable_params_M": f"{trainable_m:.3f}",
        "latency_ms_per_image": f"{res['mean']:.2f}" if ok else "",
        "latency_ms_std": f"{res['std']:.2f}" if ok else "",
        "status": res["status"],
        "precision": "FP16 (autocast)" if res["precision"] == "fp16" else "FP32",
        "input": f"{SIZE}x{SIZE} RGB, native resolution",
        "inference_mode": res["mode_desc"],
        "batch_size": 1,
        "warmup_iters": args.warmup,
        "timed_iters": args.iters,
        "timed_region": TIMED_REGION,
        "gpu": gpu,
        "gpu_shared_with": "; ".join(others) or "none",
        "sm_clock_MHz_start": res["sm_clock_MHz"],
        "temp_C_start": res["temp_C"],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "checkpoint": str(ckpt),
        "checkpoint_step": st.get("step"),
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def comparison_rows(rows: list[dict]) -> list[dict]:
    """Teacher vs each Student, per precision: params, latency, param ratio, speed-up."""
    by = {(r["stage"], r["precision"]): r for r in rows}
    students = [st for st in dict.fromkeys(r["stage"] for r in rows) if st not in TEACHERS]

    def lat(r):
        return f"{r['latency_ms_per_image']} ± {r['latency_ms_std']}" if r["status"] == "ok" else r["status"]

    out = []
    for stu in students:
        for prec in dict.fromkeys(r["precision"] for r in rows):
            t, s = by.get((TEACHER_OF.get(stu, "teacher"), prec)), by.get((stu, prec))
            if not (t and s):
                continue
            out.append(_compare(t, s, prec, lat))
    return out


def _compare(t: dict, s: dict, prec: str, lat) -> dict:
    both_ok = t["status"] == s["status"] == "ok"
    return {
        "teacher_model": t["model"],
        "student_model": s["model"],
        "precision": prec,
        "teacher_params_M": t["params_M"],
        "student_params_M": s["params_M"],
        "param_reduction_x": f"{float(t['params_M']) / float(s['params_M']):.1f}",
        "teacher_latency_ms": lat(t),
        "student_latency_ms": lat(s),
        "speedup_x": f"{float(t['latency_ms_per_image']) / float(s['latency_ms_per_image']):.2f}" if both_ok else "",
    }


def print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    wid = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(wid[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(wid[c]) for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=None,
                    help="default: every model whose best.pt exists (teacher, student, student_b2, "
                         "final_teacher, final_student)")
    ap.add_argument("--teacher-checkpoint", default=None, help="defaults to <output_root>/teacher/best.pt")
    ap.add_argument("--student-checkpoint", default=None, help="defaults to <output_root>/student/best.pt")
    ap.add_argument("--student-b2-checkpoint", default=None, help="defaults to <output_root>/student_b2/best.pt")
    ap.add_argument("--checkpoints", nargs="*", default=[], metavar="STAGE=PATH",
                    help="checkpoint override for any stage, e.g. final_teacher=outputs/final_teacher/best.pt")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="config overrides applied to every model (smoke tests: model.pretrained=null)")
    ap.add_argument("--precision", nargs="+", choices=["fp32", "fp16"], default=["fp32", "fp16"],
                    help="fp16 = torch.autocast float16 (mixed precision, as in training/eval)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--cooldown", type=float, default=30.0,
                    help="seconds of GPU idle between models (T4 clocks depend on temperature)")
    ap.add_argument("--image", default=None, help="2048x2048 RGB image (default: first test image)")
    ap.add_argument("--out-dir", default=None, help="defaults to <output_root>/efficiency")
    ap.add_argument("--allow-shared-gpu", action="store_true",
                    help="run even if other processes use the GPU (latency will not be comparable)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")
    others = other_gpu_processes()
    if others and not args.allow_shared_gpu:
        sys.exit("Other processes are using the GPU, so latency would not be comparable:\n  "
                 + "\n  ".join(others) + "\nWait until they finish (e.g. training), or pass --allow-shared-gpu.")
    ckpts = {"teacher": args.teacher_checkpoint, "student": args.student_checkpoint,
             "student_b2": args.student_b2_checkpoint, "final_teacher": None, "final_student": None,
             "final_v2_teacher": None, "final_v2_student": None}
    ckpts = {s: Path(c) if c else output_root() / s / "best.pt" for s, c in ckpts.items()}
    for kv in args.checkpoints:
        k, v = kv.split("=", 1)
        if k not in STAGES:
            sys.exit(f"--checkpoints: unknown stage {k!r}")
        ckpts[k] = Path(v)
    if args.stages is None:
        args.stages = [s for s in STAGES if ckpts[s].is_file()]
        print("models with a best.pt:", ", ".join(args.stages) or "none")
        if not args.stages:
            sys.exit("No trained checkpoints found.")
    missing = [str(ckpts[s]) for s in args.stages if not ckpts[s].is_file()]
    if missing:
        sys.exit("Checkpoint(s) not found: " + ", ".join(missing))
    out_dir = Path(args.out_dir) if args.out_dir else output_root() / "efficiency"

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False      # framework default; keeps algorithm choice fixed
    x, img_path = load_input(args.image, dev)   # the same input tensor for every model
    gpu = torch.cuda.get_device_name(0)
    print(f"input {img_path} ({SIZE}x{SIZE}, batch 1) | {gpu} | precision {args.precision} | "
          f"warmup {args.warmup} | timed iters {args.iters} | single full-image forward")

    rows = []
    for i, stage in enumerate(args.stages):
        if i > 0 and args.cooldown > 0:
            print(f"cool-down {args.cooldown:.0f}s ...", flush=True)
            time.sleep(args.cooldown)
        label = STAGES[stage][2]
        model, st = load_stage(stage, ckpts[stage], dev, args.set)        # untimed
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        # trainable = parameters updated in training (all of them: both models are fully fine-tuned;
        # the Student's training-only projector / CTSA modules are not part of the deployed model)
        trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"{label}: {ckpts[stage]} (step {st.get('step')}) | {params_m:.3f}M params "
              f"({trainable_m:.3f}M trainable)")
        for res in benchmark_model(model, x, args.precision, "full", 0, args.warmup, args.iters):
            rows.append(make_row(stage, label, params_m, trainable_m, res, args, ckpts[stage], st, gpu, others))
        del model
        _free(dev)

    write_csv(out_dir / "teacher_student_benchmark.csv", rows)
    comp = comparison_rows(rows)
    print()
    print_table([{k: r[k] for k in ("model", "precision", "params_M", "trainable_params_M", "latency_ms_per_image",
                                    "latency_ms_std", "status")} for r in rows])
    if comp:
        write_csv(out_dir / "teacher_vs_student_efficiency.csv", comp)
        print()
        print_table(comp)
    print(f"\n-> {out_dir / 'teacher_student_benchmark.csv'}" + (
        f"\n-> {out_dir / 'teacher_vs_student_efficiency.csv'}" if comp else ""))


if __name__ == "__main__":
    main()

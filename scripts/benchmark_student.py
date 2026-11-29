"""Inference efficiency of a trained Student (SegFormer-B0, or the B2 experiment): parameters and latency.

    python scripts/benchmark_student.py                      # B0 Student, FP32 and FP16 rows (default)
    python scripts/benchmark_student.py --precision fp32     # one precision only
    python scripts/benchmark_student.py --stage student_b2   # B2 Student -> student_b2_benchmark.csv

Measures, for ONE 2048x2048 RGB image at batch size 1 on the current GPU:
  * params_M   - total parameters of the Student inference model (SegFormer encoder +
                 8-class decode head). Training-only modules (CTSA, feature projector, EMA)
                 are not part of the checkpoint's inference model and are not counted.
  * latency_ms - mean wall time per image over --iters runs, after --warmup runs.

Timed region (per image): normalised input tensor already on the GPU -> model forward ->
logits bilinearly upsampled to 2048x2048 -> argmax -> torch.cuda.synchronize().
Checkpoint loading, image decoding and the host->device copy are excluded.
The image is processed at its native resolution (no resizing). If a full-image forward
runs out of memory (``--mode auto``), non-overlapping tiles (``--tile``, default 1024)
are run one at a time (batch size 1) and the latency is the total for the whole image.

Uses the same timing code as scripts/benchmark_efficiency.py (Teacher vs Student).
Results: <output_root>/efficiency/<stage>_benchmark.csv (one row per precision), i.e.
student_benchmark.csv (B0) or student_b2_benchmark.csv (B2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_efficiency import (STAGES, benchmark_model, load_input, load_stage, make_row,  # noqa: E402
                                  other_gpu_processes, write_csv)
from rsmuca.utils import output_root  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["student", "student_b2"], default="student",
                    help="student = B0 (outputs/student), student_b2 = B2 experiment (outputs/student_b2)")
    ap.add_argument("--checkpoint", default=None, help="defaults to <output_root>/<stage>/best.pt")
    ap.add_argument("--precision", nargs="+", choices=["fp32", "fp16"], default=["fp32", "fp16"],
                    help="fp16 = torch.autocast float16 (mixed precision, as in training/eval)")
    ap.add_argument("--mode", choices=["auto", "full", "tiled"], default="auto")
    ap.add_argument("--tile", type=int, default=1024, help="tile size for tiled mode (no overlap)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--image", default=None, help="2048x2048 RGB image (default: first test image)")
    ap.add_argument("--out", default=None, help="defaults to <output_root>/efficiency/<stage>_benchmark.csv")
    ap.add_argument("--allow-shared-gpu", action="store_true",
                    help="run even if other processes use the GPU (latency will not be comparable)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")
    others = other_gpu_processes()
    if others and not args.allow_shared_gpu:
        sys.exit("Other processes are using the GPU, so latency would not be comparable:\n  "
                 + "\n  ".join(others) + "\nWait until they finish (e.g. training), or pass --allow-shared-gpu.")
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False      # framework default; keeps algorithm choice fixed
    ckpt = Path(args.checkpoint) if args.checkpoint else output_root() / args.stage / "best.pt"
    if not ckpt.is_file():
        sys.exit(f"Student checkpoint not found: {ckpt} (finish Student training first)")
    out = Path(args.out) if args.out else output_root() / "efficiency" / f"{args.stage}_benchmark.csv"

    # ---- untimed: checkpoint + image loading, host->device copy
    model, st = load_stage(args.stage, ckpt, dev)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    x, img_path = load_input(args.image, dev)
    gpu = torch.cuda.get_device_name(0)
    label = STAGES[args.stage][2]
    print(f"Student {ckpt} (step {st.get('step')}) | {params_m:.3f}M params | {gpu}\n"
          f"input {img_path} (batch 1) | warmup {args.warmup} | timed iters {args.iters}")

    res = benchmark_model(model, x, args.precision, args.mode, args.tile, args.warmup, args.iters)
    write_csv(out, [make_row(args.stage, label, params_m, r, args, ckpt, st, gpu, others) for r in res])
    print(f"-> {out}")


if __name__ == "__main__":
    main()

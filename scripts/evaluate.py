"""Full-resolution evaluation of the Teacher or Student + HERE-style tables.

    python scripts/evaluate.py --stage teacher            # original test sets (default)
    python scripts/evaluate.py --stage student
    python scripts/evaluate.py --stage student --split val
    python scripts/evaluate.py --stage student --config configs/student_b2.yaml   # B2 experiment

Writes <stage dir>/eval_<split>/{results.json,metrics_summary.csv} and, for the test split,
<stage dir>/per_country_iou.{png,csv,json}, where <stage dir> = <output_root>/<paths.output_dir>.
When both Teacher and Student test results exist, also teacher_vs_student_iou.{png,csv,json}:
in <output_root>/ for the original B0 Student (outputs/student), otherwise in the Student's
own directory (e.g. outputs/student_b2/), so other experiments never overwrite B0 results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca import engine  # noqa: E402
from rsmuca.models import build_model, strip_checkpoint_wrappers  # noqa: E402
from rsmuca.offline import build_for_inference  # noqa: E402
from rsmuca.tables import country_table, write_comparison, write_country_table  # noqa: E402
from rsmuca.utils import PROJECT_ROOT, load_checkpoint, load_config, output_root, stage_dir  # noqa: E402

LABELS = {"teacher": "Teacher (SegFormer-B5)", "student": "Student (SegFormer-B0, RS-MUCA-adapted)"}


def stage_label(stage: str, variant: str, arch: str = "segformer") -> str:
    if stage == "teacher":
        return "Teacher (DINOv3 ViT-L/16 + SegFormer head)" if arch == "dinov3" else LABELS["teacher"]
    return f"Student (SegFormer-{variant.upper()}, RS-MUCA-adapted)"
SYNTH_BANNER = "SYNTHETIC SMOKE TEST - NOT MODEL PERFORMANCE"
UNVERIFIED_BANNER = "WARNING: class names come from an UNVERIFIED colour->class mapping"


def load_trained(stage: str, cfg: dict, ckpt: Path, num_classes: int, device):
    st = load_checkpoint(ckpt)
    if st.get("stage") not in (None, stage):
        raise ValueError(f"{ckpt} is a {st.get('stage')} checkpoint, not {stage}")
    # finalcode export: identical to build_model when the pretrained backbone is present; otherwise
    # the same architecture is built from the bundled config.json (weights come from the checkpoint)
    model = build_for_inference(cfg["model"], num_classes, PROJECT_ROOT)
    model.load_state_dict(strip_checkpoint_wrappers(st["model"]))
    return model.to(device).eval(), st


def comparison(out_root: Path, class_names, banner=None, t_dir=None, s_dir=None,
               student_label="Student (SegFormer-B0)"):
    t_dir, s_dir = t_dir or out_root / "teacher", s_dir or out_root / "student"
    tr, sr = t_dir / "eval_test" / "results.json", s_dir / "eval_test" / "results.json"
    if not (tr.is_file() and sr.is_file()):
        print("Comparison skipped: needs both teacher and student test results.")
        return None
    tdf = country_table(json.loads(tr.read_text()), class_names)
    sdf = country_table(json.loads(sr.read_text()), class_names)
    df = write_comparison(tdf, sdf, out_root, banner, student_label=student_label)
    print(f"Wrote {out_root / 'teacher_vs_student_iou.png'}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["teacher", "student"], required=True)
    ap.add_argument("--config", default=None, help="defaults to configs/<stage>.yaml")
    ap.add_argument("--checkpoint", default=None, help="defaults to <output_root>/<stage>/best.pt")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max-images", type=int, default=None, help="debug only; tables need the full set")
    ap.add_argument("--save-preds", action="store_true", help="save class-index prediction PNGs")
    ap.add_argument("--synthetic", action="store_true", help="SMOKE TEST ONLY: synthetic images/masks")
    ap.add_argument("--tag", default=None,
                    help="write to eval_<split>_<tag>/ (e.g. another split set via --set paths.splits_dir=...); "
                         "no country/comparison figures")
    args = ap.parse_args()

    cfg = load_config(args.config or f"configs/{args.stage}.yaml", args.set)
    palette = engine.load_palette(cfg)
    if not args.synthetic:
        palette.require_verified("evaluation on real masks")
    out = stage_dir(cfg) / ("_synthetic_smoke" if args.synthetic else "")
    ckpt = Path(args.checkpoint) if args.checkpoint else out / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, st = load_trained(args.stage, cfg, ckpt, palette.num_classes, device)
    if st.get("synthetic") and not args.synthetic:
        raise RuntimeError(f"{ckpt} comes from a synthetic smoke test; refusing to report it as a result.")
    print(f"Evaluating {args.stage} {ckpt} (step {st.get('step')}) on {args.split} "
          f"| window {cfg['eval']['window']} overlap {cfg['eval']['overlap']} (native resolution)")

    ds = engine.build_eval_dataset(cfg, palette, args.split, args.synthetic, args.max_images)
    eval_dir = out / f"eval_{args.split}{'_' + args.tag if args.tag else ''}"
    res = engine.evaluate(model, ds, palette, cfg, device, args.split, save_dir=eval_dir,
                          pred_dir=eval_dir / "pred" if args.save_preds else None)
    res["checkpoint"], res["step"], res["split"], res["n_images"] = str(ckpt), st.get("step"), args.split, len(ds)
    res["synthetic"], res["splits_dir"] = args.synthetic, cfg["paths"]["splits_dir"]
    engine.save_results(res, eval_dir, palette)
    o = res["overall"]
    print(f"{args.split}: mIoU {o['miou']:.4f} | FG mIoU {o['fg_miou']:.4f} | pixel acc {o['pixel_acc']:.4f} "
          f"| loss {res['loss']:.4f}")

    banner = SYNTH_BANNER if args.synthetic else (None if palette.verified else UNVERIFIED_BANNER)
    if args.split == "test" and not args.tag and (args.max_images is None or args.synthetic):
        variant = cfg["model"]["variant"]
        write_country_table(res, palette.class_names, out,
                            stage_label(args.stage, variant, cfg["model"].get("arch", "segformer")), banner)
        print(f"Wrote {out / 'per_country_iou.png'}")
        if not args.synthetic:
            b0_dir, b5_dir = output_root() / "student", output_root() / "teacher"
            if (args.stage == "teacher" and out == b5_dir) or out == b0_dir:   # original layout (B5 / B0)
                comparison(output_root(), palette.class_names, banner)
            elif args.stage == "student":                  # other Student experiments: own dir, vs own Teacher
                t_dir = output_root() / Path(cfg["teacher"]["checkpoint"]).parent
                comparison(out, palette.class_names, banner, t_dir=t_dir, s_dir=out,
                           student_label=f"Student (SegFormer-{variant.upper()})")
            else:
                print("Teacher vs Student comparison is written when the Student is evaluated.")


if __name__ == "__main__":
    main()

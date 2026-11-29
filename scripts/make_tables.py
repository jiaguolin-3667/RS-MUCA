"""Re-generate HERE-style tables from saved evaluation results (no GPU needed).

    python scripts/make_tables.py            # teacher, student and comparison from outputs/
                                             # (+ student_b2 and its comparison, if evaluated)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca.palette import Palette  # noqa: E402
from rsmuca.tables import write_country_table  # noqa: E402
from rsmuca.utils import output_root, resolve_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import LABELS, UNVERIFIED_BANNER, comparison, stage_label  # noqa: E402

EXTRA_STUDENTS = {"student_b2": "b2"}   # other Student experiments: tables + comparison in their own dir

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--palette", default="configs/palette.yaml")
    ap.add_argument("--root", default=None, help="output root (default: outputs/ or $RSMUCA_OUTPUT_ROOT)")
    args = ap.parse_args()
    pal = Palette.from_yaml(resolve_path(args.palette))
    root = Path(args.root) if args.root else output_root()
    banner = None if pal.verified else UNVERIFIED_BANNER
    for stage in ("teacher", "student"):
        f = root / stage / "eval_test" / "results.json"
        if not f.is_file():
            print(f"[skip] {f} not found")
            continue
        res = json.loads(f.read_text())
        if res.get("synthetic"):
            print(f"[skip] {f} is synthetic")
            continue
        write_country_table(res, pal.class_names, root / stage, LABELS[stage], banner)
        print(f"[ok] {root / stage / 'per_country_iou.png'}")
    comparison(root, pal.class_names, banner)
    for d, variant in EXTRA_STUDENTS.items():
        f = root / d / "eval_test" / "results.json"
        if not f.is_file() or json.loads(f.read_text()).get("synthetic"):
            continue
        write_country_table(json.loads(f.read_text()), pal.class_names, root / d, stage_label("student", variant), banner)
        comparison(root / d, pal.class_names, banner, t_dir=root / "teacher", s_dir=root / d,
                   student_label=f"Student (SegFormer-{variant.upper()})")
        print(f"[ok] {root / d / 'per_country_iou.png'}")

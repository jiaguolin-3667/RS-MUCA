"""HERE-style per-country x per-class IoU tables (PNG / CSV / JSON).

Rows: DEU, AUT, BEL, FRA, NLD, Overall. Columns: the seven barrier classes + Foreground mIoU.
Cells are IoU in [0, 1] with four decimals; N/A = class absent from that country's
ground truth. The Overall row comes from the summed (aggregated) confusion matrices,
not from averaging country IoUs. Background is excluded from all displayed columns.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import COUNTRIES  # noqa: E402
from .metrics import iou_from_confusion  # noqa: E402

ROWS = COUNTRIES + ["Overall"]
FG_COL = "Foreground mIoU"
NOTE = ("IoU per class on the evaluation set. N/A: class absent from the ground truth of that "
        "country. Overall: computed from the aggregated confusion matrix of all countries. "
        "Background excluded from columns and from Foreground mIoU.")


def _fg_row(conf: np.ndarray | None, class_names: dict[int, str]) -> dict:
    fg_names = [class_names[k] for k in sorted(class_names) if k != 0]
    if conf is None:
        return {**{n: None for n in fg_names}, FG_COL: None}
    iou = iou_from_confusion(np.asarray(conf))
    row = {class_names[k]: (None if np.isnan(iou[k]) else float(iou[k])) for k in sorted(class_names) if k != 0}
    fg = iou[1:]
    row[FG_COL] = float(np.nanmean(fg)) if np.any(~np.isnan(fg)) else None
    return row


def country_table(results: dict, class_names: dict[int, str]) -> pd.DataFrame:
    """``results`` is the evaluator output (needs results['confusion'][country])."""
    conf = results["confusion"]
    per = {c: np.asarray(conf[c]) for c in COUNTRIES if c in conf}
    overall = sum(per.values()) if per else None
    rows = [{"Country": c, **_fg_row(per.get(c), class_names)} for c in COUNTRIES]
    rows.append({"Country": "Overall", **_fg_row(overall, class_names)})
    return pd.DataFrame(rows)


def _fmt(v, signed=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def _wrap(name: str, width: int = 12) -> str:
    """Wrap header labels only at underscores / spaces, never inside a word."""
    lines = textwrap.wrap(name.replace("_", "_ "), width, break_long_words=False)
    return "\n".join(lines).replace("_ ", "_")


def render_png(df: pd.DataFrame, path: Path, title: str, banner: str | None = None,
               signed_cols: tuple[str, ...] = (), note: str = NOTE) -> None:
    cols = list(df.columns)
    cells = [[str(r["Country"])] + [_fmt(r[c], c in signed_cols) for c in cols[1:]] for _, r in df.iterrows()]
    header = [_wrap(c) for c in cols]
    n_rows = len(cells)
    fig_w = 1.3 + 1.2 * (len(cols) - 1)
    table_h = 0.36 * n_rows + 0.62                       # body rows + taller header row
    foot = ([banner] if banner else []) + textwrap.wrap(note, int(fig_w * 17))
    foot_h = 0.17 * len(foot) + 0.15
    fig = plt.figure(figsize=(fig_w, table_h + foot_h + 0.55), dpi=200)
    ax = fig.add_axes((0.01, (foot_h + 0.05) / fig.get_figheight(), 0.98, table_h / fig.get_figheight()))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=header, cellLoc="center", bbox=(0, 0, 1, 1))
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    head_frac = 0.62 / table_h
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#c8c8c8")
        cell.set_linewidth(0.6)
        cell.set_height(head_frac if r == 0 else (1 - head_frac) / n_rows)
        if r == 0:
            cell.set_facecolor("#1f3b5a")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            is_overall = r == n_rows
            cell.set_facecolor("#e8eef5" if is_overall else ("#f7f7f7" if r % 2 == 0 else "white"))
            if is_overall or c == 0 or c == len(cols) - 1:
                cell.get_text().set_fontweight("bold")
            txt = cell.get_text().get_text()
            if c > 0 and cols[c] in signed_cols and txt not in ("N/A", ""):
                v = float(txt)
                cell.get_text().set_color("#1a7f37" if v > 0 else ("#b42318" if v < 0 else "black"))
    fig.text(0.5, 1 - 0.12 / fig.get_figheight(), title, ha="center", va="top", fontsize=12, fontweight="bold")
    y = (foot_h - 0.05) / fig.get_figheight()
    for i, line in enumerate(foot):
        is_banner = bool(banner) and i == 0
        fig.text(0.5, y, line, ha="center", va="top", fontsize=7.5 if is_banner else 7,
                 color="#b42318" if is_banner else "#444444", fontweight="bold" if is_banner else "normal")
        y -= 0.17 / fig.get_figheight()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _df_json(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
            for r in df.to_dict(orient="records")]


def write_country_table(results: dict, class_names: dict[int, str], out_dir: Path, model_label: str,
                        banner: str | None = None, stem: str = "per_country_iou") -> pd.DataFrame:
    df = country_table(results, class_names)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False, na_rep="N/A", float_format="%.4f")
    (out_dir / f"{stem}.json").write_text(json.dumps(
        {"model": model_label, "rows": _df_json(df), "note": NOTE, "banner": banner}, indent=2))
    render_png(df, out_dir / f"{stem}.png", f"{model_label}: per-country IoU", banner)
    return df


def write_comparison(teacher_df: pd.DataFrame, student_df: pd.DataFrame, out_dir: Path,
                     banner: str | None = None, stem: str = "teacher_vs_student_iou",
                     student_label: str = "Student (SegFormer-B0)") -> pd.DataFrame:
    """Delta (Student - Teacher) per class and Foreground mIoU, plus both FG mIoUs."""
    t = teacher_df.set_index("Country")
    s = student_df.set_index("Country")
    rows = []
    for c in ROWS:
        r = {"Country": c}
        for col in t.columns:
            tv, sv = t.loc[c, col], s.loc[c, col]
            ok = tv is not None and sv is not None and not pd.isna(tv) and not pd.isna(sv)
            r[f"Δ {col}" if col != FG_COL else f"Δ {FG_COL}"] = float(sv - tv) if ok else None
        r[f"Teacher {FG_COL}"] = t.loc[c, FG_COL]
        r[f"Student {FG_COL}"] = s.loc[c, FG_COL]
        rows.append(r)
    df = pd.DataFrame(rows)
    df = df[["Country"] + [c for c in df.columns if c.startswith("Δ") and FG_COL not in c]
            + [f"Teacher {FG_COL}", f"Student {FG_COL}", f"Δ {FG_COL}"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False, na_rep="N/A", float_format="%.4f")
    (out_dir / f"{stem}.json").write_text(json.dumps(
        {"rows": _df_json(df), "teacher": _df_json(teacher_df), "student": _df_json(student_df),
         "definition": "Δ = Student IoU − Teacher IoU (same evaluation set).", "banner": banner},
        indent=2))
    render_png(df, out_dir / f"{stem}.png", f"Teacher (SegFormer-B5) vs {student_label}: ΔIoU",
               banner, signed_cols=tuple(c for c in df.columns if c.startswith("Δ")),
               note="Δ = Student − Teacher IoU on the same evaluation set (green: Student better). "
                    "Teacher/Student Foreground mIoU columns are absolute values. " + NOTE)
    return df

"""Build docs/ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md + docs/figures/ (shipped in finalcode.zip).

    .venv-final/bin/python scripts/make_analysis_doc.py                       # -> outputs/final_v2_results/analysis
    .venv-final/bin/python scripts/make_analysis_doc.py --out finalcode/docs --examples-rel ../inference_examples

The document has three kinds of content:
  * a written discussion of the algorithms and training choices (static text in this file);
  * an empirical comparison (tables + figures) generated from the result files on disk; missing inputs are
    rendered as "pending" so the script can run at any time;
  * a visual comparison built from the qualitative inference examples, and an interpretation section taken
    from scripts/analysis_discussion.md (written after the results were inspected; optional).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
T2, S2 = OUT / "final_v2_teacher", OUT / "final_v2_student"   # the final delivered models
CLASSES = ["background", "guardrail", "double_guardrail", "jersey_barrier", "wall_flat", "tunnel_wall",
           "overpass_fence", "unknown_barrier"]
SHORT = ["Bkg", "Guardrail", "Double gr.", "Jersey", "Flat wall", "Tunnel wall", "Overpass fence", "Unknown"]
COUNTRIES = ["DEU", "AUT", "BEL", "FRA", "NLD"]
DOC_NAME = "ALGORITHMS_AND_PERFORMANCE_ANALYSIS.md"

# reference categorical palette (dataviz skill): hue = model role; lighter = earlier baseline model
BLUE, BLUE_L = "#257de0", "#9cc3f0"
ORANGE, ORANGE_L = "#f47230", "#f9b993"
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
MODELS = {  # key: (label, dir, colour)
    "T2": ("DINOv3 ViT-L/16 Teacher", T2, BLUE),
    "S2": ("SegFormer-B3 Student", S2, ORANGE),
}


# ----------------------------------------------------------------------------------------------- io helpers
def jload(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def jl(p: Path):
    return [json.loads(l) for l in open(p)] if p.is_file() else []


def res(d: Path, tag: str = ""):
    return jload(d / ("eval_test" + ("_" + tag if tag else "")) / "results.json")


def f4(v):
    return "N/A" if v is None else f"{v:.4f}"


def table(header, rows):
    def num(v):
        try:
            float(str(v).replace(",", "").split(" ")[0]); return True
        except ValueError:
            return str(v) in ("N/A", "pending", "—")
    al = ["---"] + [("---:" if rows and all(num(r[i]) for r in rows) else "---") for i in range(1, len(header))]
    s = ["| " + " | ".join(map(str, header)) + " |", "|" + "|".join(al) + "|"]
    s += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(s)


PENDING = "_Pending: generated automatically once this result exists._"


# ----------------------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
                         "savefig.bbox": "tight", "hatch.color": "white", "hatch.linewidth": 1.2})
    return plt


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_prev_test(figdir: Path):
    """FG mIoU / mIoU on the previous 214-tile test set for every model ever trained in the project."""
    rows = [("SegFormer-B5 Teacher (prev.)", jload(OUT / "teacher/eval_test/results.json"), "T"),
            ("SegFormer-B0 Student (prev.)", jload(OUT / "student/eval_test/results.json"), "S"),
            ("SegFormer-B2 Student (prev.)", jload(OUT / "student_b2/eval_test/results.json"), "S"),
            ("DINOv3 ViT-L/16 Teacher (final)", res(T2, "prev_test"), "T"),
            ("SegFormer-B3 Student (final)", res(S2, "prev_test"), "S")]
    rows = [r for r in rows if r[1]]
    if not rows:
        return None, rows
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.6, 0.48 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, (name, r, role) in zip(y, rows):
        v = r["overall"]["fg_miou"]
        final = "final" in name
        c = (BLUE if role == "T" else ORANGE) if final else (BLUE_L if role == "T" else ORANGE_L)
        ax.barh(yi, v, height=0.62, color=c, edgecolor="white", linewidth=2)
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=9, color=INK,
                fontweight="bold" if final else "normal")
    ax.set_yticks(y, [r[0] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        if "final" in r[0]:
            t.set_fontweight("bold")
    ax.set_xlabel("Test FG mIoU (previous 214-tile test set; higher is better)")
    ax.set_xlim(0, max(r[1]["overall"]["fg_miou"] for r in rows) * 1.15)
    _grid(ax, "x")
    ax.set_title("Final models vs earlier baselines (214-tile test set)", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Teacher"), Patch(color=ORANGE, label="Student"),
                       Patch(color="#d0d0d0", label="lighter = earlier baseline")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8.5)
    p = figdir / "fig1_model_evolution_prev_test.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p, rows


def fig_per_class(figdir: Path):
    av = [(k, res(MODELS[k][1])) for k in MODELS]
    av = [(k, r) for k, r in av if r]
    if not av:
        return None
    plt = _plt()
    cats = CLASSES[1:] + ["FG mIoU"]
    labels = SHORT[1:] + ["FG mIoU"]
    x = np.arange(len(cats))
    w = 0.8 / len(av)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for i, (k, r) in enumerate(av):
        name, _, c = MODELS[k]
        vals = [r["overall"]["per_class_iou"].get(cc) if cc != "FG mIoU" else r["overall"]["fg_miou"] for cc in cats]
        vals = [np.nan if v is None else v for v in vals]
        ax.bar(x - 0.4 + w * (i + 0.5), vals, width=w, color=c, edgecolor="white", linewidth=1.5, label=name)
        if True:
            for xi, v in zip(x, vals):
                if np.isfinite(v):
                    ax.text(xi - 0.4 + w * (i + 0.5), v + 0.008, f"{v:.2f}", ha="center", fontsize=7, color=INK, rotation=90)
    ax.axvline(len(cats) - 1.5, color="#c8c8c8", linewidth=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Test IoU (full 857-tile test set)")
    ax.set_ylim(0, 0.8)
    _grid(ax)
    ax.legend(ncol=2, frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Per-class test IoU, Teacher vs Student", loc="left")
    p = figdir / "fig2_per_class_iou_full_test.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_per_country(figdir: Path):
    av = [(k, res(MODELS[k][1])) for k in MODELS]
    av = [(k, r) for k, r in av if r]
    if not av:
        return None
    plt = _plt()
    M = np.array([[r["per_country"][c]["fg_miou"] for c in COUNTRIES] + [r["overall"]["fg_miou"]] for _, r in av])
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(av) + 1.4))
    im = ax.imshow(M, cmap="Blues", vmin=0.15, vmax=max(0.5, M.max()), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.38 else INK)
    ax.set_xticks(range(len(COUNTRIES) + 1), COUNTRIES + ["Overall"])
    ax.set_yticks(range(len(av)), [MODELS[k][0] for k, _ in av])
    ax.axvline(len(COUNTRIES) - 0.5, color="white", linewidth=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="FG mIoU")
    ax.set_title("Per-country test FG mIoU (full 857-tile test set)", loc="left")
    p = figdir / "fig3_per_country_full_test.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def val_hist(d: Path):
    return [(r["step"], r["fg_miou"]) for r in jl(d / "train_log.jsonl") if r.get("kind") == "val"]


def fig_val_curves(figdir: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    any_ = False
    for ax, pair, title in ((axes[0], ("T2",), "Teacher (DINOv3 ViT-L/16)"),
                            (axes[1], ("S2",), "Student (SegFormer-B3, RS-MUCA)")):
        for k in pair:
            name, d, c = MODELS[k]
            ls = "-"
            h = val_hist(d)
            if not h:
                continue
            any_ = True
            s, v = map(np.array, zip(*h))
            ax.plot(s, v, ls, color=c, linewidth=2,
                    marker="o", markersize=4, label=name)
            b = int(np.argmax(v))
            ax.scatter([s[b]], [v[b]], s=80, facecolor=c, edgecolor="white", linewidth=2, zorder=5)
            ax.annotate(f"best {v[b]:.3f} @ {s[b]:,}", (s[b], v[b]), textcoords="offset points",
                        xytext=(-10, 9), ha="right", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Optimizer update")
        _grid(ax, "both")
    axes[0].set_ylabel("Validation FG mIoU (729 tiles)")
    if not any_:
        plt.close(fig); return None
    p = figdir / "fig4_validation_curves.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _smooth(y, k=25):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.concatenate([np.full(k - 1, np.nan), c])


def fig_student_losses(figdir: Path):
    tr = [r for r in jl(S2 / "train_log.jsonl") if r.get("kind") == "train"]
    if not tr:
        return None
    plt = _plt()
    terms = [("sup", "Supervised (CE + Dice)"), ("kd", "Pixel KD (T = 2)"), ("feat", "Feature distillation"),
             ("pseudo", "Pseudo-label CE"), ("cons", "Masked output consistency"), ("s_lambda_cons", "λ(t) consistency weight")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    for ax, (k, t) in zip(axes.ravel(), terms):
        for rows, c, ls, lab in ((tr, ORANGE, "-", "Student"),):
            if not rows or k not in rows[0]:
                continue
            s = np.array([r["step"] for r in rows]); y = np.array([r.get(k, np.nan) for r in rows], float)
            ax.plot(s, y if k.startswith("s_") else _smooth(y), ls, color=c, linewidth=1.8, label=lab)
        ax.set_title(t, loc="left", fontsize=10)
        _grid(ax, "both")
    for ax in axes[1]:
        ax.set_xlabel("Optimizer update")
    fig.suptitle("Student training signals (25-record moving average of 20-step means)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    p = figdir / "fig5_student_loss_terms.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def load_eff():
    import pandas as pd
    out = {}
    for tag, d in (("final", OUT / "final_v2_efficiency"),):
        f = d / "teacher_student_benchmark.csv"
        if f.is_file():
            b = pd.read_csv(f)
            b = b[b["stage"].astype(str).isin(["final_v2_teacher", "final_v2_student"])]   # final models only
            if len(b):
                out[tag] = b.reset_index(drop=True)
    return out


def fig_accuracy_cost(figdir: Path, eff):
    pts = []
    for tag in ("final",):
        if tag not in eff:
            continue
        b = eff[tag]
        for role, k in (("teacher", "T2"), ("student", "S2")):
            r = res(MODELS[k][1])
            row = b[(b["stage"] == f"final_v2_{role}") & (b["precision"].str.startswith("FP16")) & (b["status"] == "ok")]
            if r is not None and len(row):
                pts.append((k, float(row["latency_ms_per_image"].iloc[0]), float(row["params_M"].iloc[0]),
                            r["overall"]["fg_miou"]))
    if not pts:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for k, lat, par, fg in pts:
        name, _, c = MODELS[k]
        ax.scatter(lat / 1000, fg, s=40 + par * 1.2, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{name}\n{par:.0f} M params", (lat / 1000, fg), textcoords="offset points", xytext=(12, -4),
                    fontsize=8.5, color=INK)
    ax.set_xlabel("FP16 latency per 2048² tile on a Tesla T4 (s, lower is better)")
    ax.set_ylabel("Test FG mIoU (full 857-tile set)")
    xs = [p[1] / 1000 for p in pts]
    ax.set_xlim(min(xs) * 0.7, max(xs) * 1.55)
    ys = [p[3] for p in pts]
    ax.set_ylim(min(ys) - 0.03, max(ys) + 0.03)
    _grid(ax, "both")
    ax.set_title("Accuracy vs inference cost (marker area ∝ parameters)", loc="left")
    p = figdir / "fig6_accuracy_vs_latency.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_confusion(figdir: Path):
    av = [(k, res(MODELS[k][1])) for k in ("T2", "S2")]
    av = [(k, r) for k, r in av if r and r.get("confusion")]
    if not av:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(av), figsize=(6.4 * len(av), 5.6))
    axes = np.atleast_1d(axes)
    for ax, (k, r) in zip(axes, av):
        cm = r["confusion"]
        cm = np.array(cm.get("overall", cm) if isinstance(cm, dict) else cm, float)
        rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(rn.shape[0]):
            for j in range(rn.shape[1]):
                if cm[i].sum() > 0 and rn[i, j] >= 0.005:
                    ax.text(j, i, f"{100 * rn[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if rn[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(SHORT)), SHORT, rotation=45, ha="right")
        ax.set_yticks(range(len(SHORT)), SHORT)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("Ground-truth class")
        ax.set_title(f"{MODELS[k][0]} — row-normalised (%)", loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    p = figdir / "fig7_confusion_matrices.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


# ----------------------------------------------------------------------------------------------- static text
ALGO_TEXT = r"""
## 1. Problem and design goals

The task is **semantic segmentation of road barriers** in 2048 × 2048 aerial RGB tiles (Web-Mercator zoom 17,
≈ 1.2 m/pixel at European latitudes) supplied by HERE Technologies, into 8 classes: background, guardrail,
double guardrail, jersey barrier, flat wall, tunnel wall, overpass fence and unknown barrier.
Four properties of the data drove every design decision:

1. **Extreme class imbalance and thin structures.** Background is ≈ 98% of pixels; most barriers are 2–6 pixels
   wide and hundreds of pixels long. Errors of one or two pixels in width change IoU dramatically, and down-sampling
   the input destroys the objects.
2. **Fine-grained, partly ambiguous classes.** Guardrail vs double guardrail vs jersey barrier is often decided by
   a few pixels of texture or shadow; "unknown barrier" is by definition a residual class.
3. **Few labels, many images.** 809 labeled training tiles (a class-aware 20% subset of the training pool) vs
   5,465 unlabeled tiles (3,237 from the original delivery + 2,228 newly delivered and verified tiles).
4. **Deployment cost.** HERE needs a model that can process large map areas, so the final deliverable must be a
   compact network, while the best accuracy comes from very large foundation models.

These lead to the overall recipe: **train the most accurate model we can afford on the labeled data (the
Teacher), then transfer its knowledge — together with the unlabeled imagery — into a 7× smaller Student with
a semi-supervised objective (RS-MUCA + distillation).** Evaluation always runs at native resolution.

## 2. Data handling choices

| Choice | What was done | Why |
|---|---|---|
| Leakage-aware splits | Spatial groups (shared zoom-13 block or 8-adjacency, union-find); validation = whole groups; newly delivered tiles excluded if adjacent to / in the group of a validation tile, or adjacent to / in the z13 block of a test tile | Neighbouring tiles share roads and barriers; a random split would leak and inflate validation scores. |
| Class-aware labeled subset | 20% of training tiles chosen to cover every class | Rare classes (tunnel wall, overpass fence, flat wall) would otherwise be almost absent from the labeled set. |
| Native-resolution 1024² crops | Never resize; crop 1024² from 2048² tiles | Barriers are only a few pixels wide; 1024² still contains enough road context and fits a T4 with checkpointing. |
| 50% foreground-guided crops | Crop centre on a random barrier pixel (±256 px jitter) half of the time | With 98% background, uniform crops often contain no barrier at all; FG-guided crops raise the useful gradient signal without discarding background context. |
| Dihedral augmentation only (labeled) | 90° rotations + flips, applied with exact index operations | Aerial imagery has no canonical orientation; index operations keep masks exact (no interpolation of thin labels). |
| Strong photometric + CutMix view (unlabeled) | Colour jitter, grayscale, blur, CutMix/Cutout, targets mixed with the same box | The standard weak/strong consistency recipe of FixMatch-style and RS-MUCA methods. |
| New data verification | integrity, name/quadkey, decodability, size, blank-tile, exact/coordinate/near-duplicate and leakage checks | New imagery may only add diversity; it must never add leakage or corrupt samples. |
| Class weights | $w_c = \mathrm{clip}(\sqrt{f_0/f_c}, 1, 10)$ → $[1, 10, …, 10]$ | Square-root inverse frequency with a cap: enough to counter imbalance without the instability of raw inverse frequency. |

## 3. The Teacher: why DINOv3 ViT-L/16

**Architecture.** DINOv3 ViT-L/16 (303 M-parameter backbone, self-supervised on LVD-1689M) → ViTDet simple
feature pyramid from blocks 6/12/18/24 (strides 4/8/16/32) → SegFormer all-MLP decoder (336.6 M parameters in
total).

**Why this backbone.** The project first used a SegFormer-B5 Teacher (ImageNet-1k MiT encoder, 84.6 M). On the
same 214-tile test set it reached 0.316 FG mIoU, and its students inherited its errors. DINOv3 was chosen
because (i) its self-supervised dense features are state-of-the-art for linear-probe segmentation and transfer
well to remote-sensing imagery; (ii) a linear probe on our tiles already separated barrier from background
patches with balanced accuracy 0.805 vs 0.670 for a random-initialised ViT-L, confirming
that the features carry the relevant information; (iii) a frozen Teacher is only needed at training time, so its
size does not affect deployment.

**Why a ViTDet pyramid and a SegFormer head.** A plain ViT produces one stride-16 map — too coarse for 3-pixel
barriers, and incompatible with the multi-scale interfaces of RS-MUCA. The ViTDet "simple feature pyramid"
builds strides 4–32 from intermediate blocks with deconvolutions/pooling, which (a) restores fine resolution for
thin structures and (b) gives **exactly the strides of the MiT-B3 Student stages**, so every Teacher–Student
feature pair used in distillation and cross-attention is spatially aligned without resampling. The SegFormer
decoder keeps the decoding stage identical in kind to the Student's and to the earlier B5 Teacher. GroupNorm is
used in the neck because the Teacher micro-batch is only 2 crops.

**Training choices.** Labeled data only (CE with class weights + soft Dice), AdamW with a 10× lower learning
rate on the pretrained backbone (2e-5) than on the random neck/head (2e-4), weight decay 0.05, stochastic depth
0.1, fp16 autocast and activation checkpointing per ViT block (needed to fit 1024² crops of a ViT-L on a 16 GB
T4). DINOv3's RoPE coordinate augmentation is disabled so that training and sliding-window inference see
identical positional encodings.

**Schedule.** 16,000 updates (≈ 64,000 labeled 1024² crops, about 20 passes over the 809 labeled tiles),
linear warm-up of 500 updates, validation on all 729 validation tiles every 1,000 updates, and early stopping
(patience 5,000, min-delta 0.002, not before update 10,000) as a safeguard against over-fitting the small
labeled set. A long schedule was chosen because shorter pilot schedules were still improving on validation
when the learning rate reached zero.

## 4. The Student: why SegFormer-B3

| Option considered | Params | Outcome / reason |
|---|---:|---|
| SegFormer-B0 (first student) | 3.7 M | Too small: 0.263 FG mIoU on the 214-tile test set, well below its B5 Teacher. |
| SegFormer-B2 (second student) | 27.4 M | 0.331 FG mIoU — slightly *above* the B5 Teacher, showing RS-MUCA + unlabeled data works; but limited by the Teacher. |
| **SegFormer-B3 (final)** | **47.2 M** | 7.1× smaller than the DINOv3 Teacher and 1.7–4× faster; hierarchical stages at strides 4/8/16/32 match the Teacher pyramid; still a standard, easily deployable architecture with ImageNet-1k weights. |

SegFormer was retained as the Student family because its Mix-Transformer encoder is hierarchical (fine
stride-4 features for thin barriers), has no positional embeddings (robust to sliding-window inference at any
size), and its lightweight all-MLP decoder keeps inference cheap.

## 5. Semi-supervised knowledge transfer: the adapted RS-MUCA objective

RS-MUCA (multi-scale uncertainty consistency + cross Teacher–Student attention) was designed for a mean-teacher
setting in which teacher and student share an architecture. Here the Teacher is a **frozen, heterogeneous,
much stronger** network, so the objective combines RS-MUCA's consistency machinery with explicit distillation:

$$
\mathcal{L} = \underbrace{\mathcal{L}_{\text{sup}}}_{\text{labeled}} + \underbrace{w_p \mathcal{L}_{\text{pseudo}} + w_{kd} \mathcal{L}_{\text{KD}} + w_f \mathcal{L}_{\text{feat}}}_{\text{from the frozen Teacher}} + \underbrace{\lambda(t)\big(\mathcal{L}_{\text{cons}} + w_m \mathcal{L}_{\text{MSUC}}\big)}_{\text{from the EMA Student}} + w_c \mathcal{L}_{\text{CTSA}}
$$

| Component | What it does | Why it was chosen |
|---|---|---|
| Supervised CE + Dice | Class-weighted CE plus soft Dice over present foreground classes on labeled crops | CE gives calibrated per-pixel gradients; Dice directly optimises overlap and is insensitive to the 98% background. |
| Confident pseudo-labels ($\tau_p = 0.9$) | CE to the Teacher's argmax where its confidence ≥ 0.9 | Hard targets on unlabeled pixels where the Teacher is reliable; the threshold limits confirmation bias. |
| Pixel KD (Hinton, $T = 2$) | $T^2$-scaled KL between tempered Teacher and Student softmax | Transfers the Teacher's "dark knowledge" (e.g. that a pixel is guardrail-or-double-guardrail) on *all* pixels, including low-confidence ones that pseudo-labels discard. |
| Multi-scale feature distillation | Channel-normalised MSE between projected Student stages and the Teacher pyramid (strides 4–32) | Transfers intermediate representations; possible only because the pyramid was built at the Student's strides. |
| CTSA (cross Teacher–Student attention) | Student queries attend over Teacher keys/values (channel attention) per stage; the fused features are decoded by the Student head and supervised with pseudo-labels | RS-MUCA's mechanism for letting the Student exploit Teacher features directly during training; training-only (6.3 M parameters discarded at inference). |
| EMA Student + MC uncertainty | EMA of the Student (α ≤ 0.99), K = 4 stochastic passes (dropout + noise), predictive entropy | Provides a temporally smoothed target that tracks the Student, and a per-pixel certainty mask. |
| Masked output consistency + MSUC | Huber loss between Student (strong view) and EMA (weak view) logits and stage features, only where entropy < $\tau_u(t)$ | RS-MUCA's core: enforce invariance to strong perturbations at several scales, but only on pixels the model is certain about. |
| Ramp-ups | λ(t) sigmoid ramp to 3.0 over 0.5 T; $\tau_u$ from 0.35 to ln 2 over 0.33 T | Consistency targets are meaningless early in training; ramps prevent early collapse. |

**Stability fixes (found during the B2 experiment).** CTSA channel-attention logits sum over
all $N$ tokens and overflowed fp16 → attention core in fp32 with the $N^{-1/2}$ scale split as $N^{-1/4}$ on
q and k; CTSA outputs grew until the decode head overflowed → affine-free output LayerNorm; CTSA-fused features
updated the shared BatchNorm running statistics and corrupted eval mode (first B2 run collapsed) → BN statistics
frozen during the CTSA decode. A non-finite-loss guard skips and logs bad steps (aborts after 20).

**Unlabeled data and schedule.** The unlabeled pool has 5,465 tiles, including tiles from 9 countries that
have no labels at all, which broadens the appearance diversity the Student sees. The Student trains 16,000 updates
(2 labeled + 4 unlabeled crops per update, i.e. 64,000 unlabeled crops ≈ 11.7 per pool tile) with validation
every 500 updates and the same early-stopping rule as the Teacher; all ramps are defined as fractions of the
schedule (λ reaches its maximum at update 8,000). The distillation source is the frozen final Teacher.

## 6. Optimisation, selection and evaluation protocol

| Choice | Setting | Rationale |
|---|---|---|
| Optimiser | AdamW, encoder LR 2e-5 (T) / 6e-5 (S), head ×10, weight decay 0.05 / 0.01, none on norms/biases | Standard for transformer fine-tuning; low encoder LR protects pretrained features. |
| Schedule | Linear warm-up (500) + linear decay to 0 over the scheduled length | Simple, robust; warm-up avoids early instability with random heads. |
| Mixed precision | fp16 autocast + GradScaler, activation checkpointing, gradient clipping 1.0 | Required to train ViT-L on 1024² crops on a 16 GB T4. |
| Model selection | `best.pt` = best **validation FG mIoU** (729 tiles, full resolution) | FG mIoU ignores the trivially high background IoU and weights every barrier class equally — the quantity that matters for mapping. The test set is never used for selection. |
| Early stopping | patience 5,000 updates, min-delta 0.002, minimum 10,000 updates | Conservative: tolerates transient dips (e.g. while λ(t) ramps); `best.pt` is still updated on every strict improvement. |
| Inference | Sliding window 1024, 25% overlap, Hann-weighted softmax stitching, argmax at 2048², no TTA | Matches the training crop size; weighting removes seams at window borders. |
| Metrics | Confusion-matrix IoU per class; classes absent from the GT are N/A; FG mIoU = mean over present classes 1–7 | Standard, and robust to tunnel wall being absent from some subsets. |
"""

FALLBACK_DISCUSSION = ("_The written interpretation of the results is added after the full pipeline has finished "
                       "(`scripts/analysis_discussion.md`)._")


# ----------------------------------------------------------------------------------------------- empirical text
def section_empirical(figdir: Path, rel: str) -> str:
    s = ["## 7. Comparative empirical analysis\n",
         "All numbers are generated from the result files (`outputs/*/eval_test*/results.json`, `train_log.jsonl`, "
         "efficiency CSVs). Test numbers use the checkpoint with the best validation FG mIoU. Validation (729 tiles) "
         "and test (857 tiles) sets were fixed before training and never used for model selection. The "
         "earlier baseline B5 / B0 / B2 models were trained on a smaller data subset and are compared on the 214-tile test "
         "set that all models share.\n"]

    # 7.1 headline
    s.append("### 7.1 Headline results (full 857-tile test set)\n")
    rows = []
    for k in MODELS:
        r = res(MODELS[k][1])
        tc = jload(MODELS[k][1] / "TRAINING_COMPLETE.json") or {}
        if r:
            o = r["overall"]
            rows.append([MODELS[k][0], f"{r['step']:,}", f4(tc.get("best_val_fg_miou")), f4(o["miou"]),
                         f4(o["fg_miou"]), f4(o["pixel_acc"])])
        else:
            rows.append([MODELS[k][0], "pending", f4(tc.get("best_val_fg_miou")) if tc else "pending",
                         "pending", "pending", "pending"])
    s.append(table(["Model", "Selected step", "Val FG mIoU", "Test mIoU", "Test FG mIoU", "Pixel acc."], rows))
    d = []
    t, st = res(T2), res(S2)
    if t and st:
        d.append(f"- **Student retention:** the SegFormer-B3 Student keeps "
                 f"{100 * st['overall']['fg_miou'] / t['overall']['fg_miou']:.1f}% of the Teacher's test FG mIoU "
                 f"({st['overall']['fg_miou']:.4f} vs {t['overall']['fg_miou']:.4f}) with 7.1× fewer parameters.")
    if d:
        s.append("\n" + "\n".join(d))
    s.append("")

    # 7.2 evolution
    s.append("### 7.2 Final models vs earlier baselines (214-tile test set)\n")
    p, prow = fig_prev_test(figdir)
    if p:
        s.append(f"![Model evolution]({rel}/{p.name})\n")
        s.append(table(["Model", "mIoU", "FG mIoU", "Pixel acc."],
                       [[n, f4(r["overall"]["miou"]), f4(r["overall"]["fg_miou"]), f4(r["overall"]["pixel_acc"])]
                        for n, r, _ in prow]))
        base = {n: r["overall"]["fg_miou"] for n, r, _ in prow}
        ft, fs = base.get("DINOv3 ViT-L/16 Teacher (final)"), base.get("SegFormer-B3 Student (final)")
        b5, b2 = base.get("SegFormer-B5 Teacher (prev.)"), base.get("SegFormer-B2 Student (prev.)")
        if ft and fs and b5 and b2:
            s.append(f"\nOn this subset the final Teacher improves FG mIoU over the SegFormer-B5 Teacher baseline by "
                     f"{ft - b5:+.4f} ({100 * (ft / b5 - 1):+.0f}% relative), and the final Student improves over the "
                     f"best earlier Student (SegFormer-B2) by {fs - b2:+.4f} ({100 * (fs / b2 - 1):+.0f}% relative).")
        s.append("\nTunnel wall is absent from this subset and is excluded from its averages (N/A convention).\n")
    else:
        s.append(PENDING + "\n")

    # 7.3 per class
    s.append("### 7.3 Per-class performance\n")
    p = fig_per_class(figdir)
    if p:
        s.append(f"![Per-class IoU]({rel}/{p.name})\n")
        rr = []
        for k in MODELS:
            r = res(MODELS[k][1])
            if r:
                rr.append([MODELS[k][0]] + [f4(r["overall"]["per_class_iou"].get(c)) for c in CLASSES[1:]])
        s.append(table(["Model"] + SHORT[1:], rr))
        t2, s2 = res(T2), res(S2)
        if t2 and s2:
            s.append("\nStudent / Teacher IoU ratio per class (retention): " + ", ".join(
                f"{SHORT[i]} {100 * s2['overall']['per_class_iou'][c] / t2['overall']['per_class_iou'][c]:.0f}%"
                for i, c in enumerate(CLASSES) if i > 0 and t2["overall"]["per_class_iou"].get(c)
                and s2["overall"]["per_class_iou"].get(c) is not None) + ".")
        s.append("")
    else:
        s.append(PENDING + "\n")
    p = fig_confusion(figdir)
    if p:
        s.append("Row-normalised confusion matrices of the final models (percent of each ground-truth class's pixels):\n")
        s.append(f"![Confusion matrices]({rel}/{p.name})\n")

    # 7.4 per country
    s.append("### 7.4 Per-country generalisation\n")
    p = fig_per_country(figdir)
    s.append(f"![Per-country FG mIoU]({rel}/{p.name})\n" if p else PENDING + "\n")
    rc = [(MODELS[k][0], res(MODELS[k][1])) for k in ("T2", "S2")]
    if all(r is not None for _, r in rc):
        rows = [[n] + [f"{r['per_country'][c]['fg_miou']:.4f}" for c in COUNTRIES] + [f"{r['overall']['fg_miou']:.4f}"]
                for n, r in rc]
        rows.append(["Student / Teacher"] + [f"{100 * rc[1][1]['per_country'][c]['fg_miou'] / rc[0][1]['per_country'][c]['fg_miou']:.0f}%"
                                             for c in COUNTRIES]
                    + [f"{100 * rc[1][1]['overall']['fg_miou'] / rc[0][1]['overall']['fg_miou']:.0f}%"])
        s.append(table(["Model"] + COUNTRIES + ["Overall"], rows))
        s.append("")

    # 7.5 training dynamics
    s.append("### 7.5 Training dynamics\n")
    p = fig_val_curves(figdir)
    if p:
        s.append(f"![Validation curves]({rel}/{p.name})\n")
        rr = []
        for k in MODELS:
            h = val_hist(MODELS[k][1])
            tc = jload(MODELS[k][1] / "TRAINING_COMPLETE.json") or {}
            if h:
                b = max(h, key=lambda x: x[1])
                es = tc.get("early_stopped")
                rr.append([MODELS[k][0], f"{h[-1][0]:,}", len(h), f"{b[1]:.4f} @ {b[0]:,}",
                           "yes" if es else ("no" if tc else "running")])
        s.append(table(["Model", "Last validated step", "Validations", "Best val FG mIoU", "Early-stopped"], rr))
        s.append("")
    p = fig_student_losses(figdir)
    if p:
        s.append(f"![Student loss terms]({rel}/{p.name})\n")

    # 7.6 efficiency
    s.append("### 7.6 Accuracy vs inference cost\n")
    eff = load_eff()
    if eff:
        rr = []
        for tag, b in eff.items():
            for _, r in b.iterrows():
                rr.append([{"final_v2_teacher": MODELS["T2"][0], "final_v2_student": MODELS["S2"][0]}[r["stage"]],
                           r["precision"], f"{r['params_M']:.1f} M",
                           f"{r['latency_ms_per_image']:.0f} ± {r['latency_ms_std']:.0f}" if r["status"] == "ok" else r["status"]])
        s.append(table(["Model", "Precision", "Params", "Latency (ms / 2048² tile, T4)"], rr))
        b = eff.get("final")
        if b is not None:
            ok = b[b["status"] == "ok"]
            sp = []
            for prec in ok["precision"].unique():
                q = ok[ok["precision"] == prec].set_index("stage")
                if {"final_v2_teacher", "final_v2_student"} <= set(q.index):
                    sp.append(f"{prec}: {q.loc['final_v2_teacher', 'latency_ms_per_image'] / q.loc['final_v2_student', 'latency_ms_per_image']:.2f}×")
            if sp:
                s.append(f"\nStudent speed-up over the Teacher (single 2048² tile, batch 1): {'; '.join(sp)}; "
                         f"parameter reduction {ok['params_M'].max() / ok['params_M'].min():.1f}×.")
        p = fig_accuracy_cost(figdir, eff)
        if p:
            s.append(f"\n![Accuracy vs latency]({rel}/{p.name})\n")
    else:
        s.append(PENDING + "\n")
    return "\n".join(s)


def section_visual(examples_dir: Path, rel_ex: str) -> str:
    s = ["## 8. Visual comparison on held-out test tiles\n"]
    ej = jload(examples_dir / "examples.json")
    if not ej:
        return "\n".join(s + [PENDING])
    exs = ej["examples"] if isinstance(ej, dict) else ej
    s.append(f"{len(exs)} held-out test tiles were selected by a fixed, documented protocol "
             f"(see `{rel_ex}/README.md`): one well-predicted example per barrier class, the lowest-scoring "
             "barrier tiles, a rare-class failure, a barrier-free scene with the most false positives, the largest "
             "Teacher–Student disagreement, and typical (median) tiles so that every test country appears. Each "
             "`comparison.png` shows image, ground truth, Teacher and Student predictions (top row) and overlays "
             "plus error maps (bottom row: white = correct barrier, orange = wrong barrier class, red = missed, "
             "magenta = false positive).\n")
    if (examples_dir / "overview_all_examples.png").is_file():
        s.append(f"![Overview of all examples]({rel_ex}/overview_all_examples.png)\n")
    rows = []
    for e in exs:
        def m(who, k):
            v = (e.get(who) or {}).get(k)
            return "—" if v is None else f"{v:.2f}"
        gtc = [c for c in (e.get("gt_class_pixels") or {}) if c != "background"]
        rows.append([e.get("index"), e.get("category"), e.get("country"), ", ".join(gtc) or "none (barrier-free)",
                     m("teacher", "tile_fg_miou"), m("student", "tile_fg_miou"),
                     m("teacher", "barrier_f1"), m("student", "barrier_f1"),
                     f"[comparison]({rel_ex}/{e.get('dir')}/comparison.png)"])
    s.append(table(["#", "Category", "Country", "GT classes", "T tile mIoU", "S tile mIoU", "T barrier F1",
                    "S barrier F1", "Figure"], rows))
    s.append("\nTile mIoU averages the IoU of the barrier classes present in that tile's ground truth; it is not "
             "comparable to the dataset-level FG mIoU, which pools pixels over all tiles.\n")
    for e in exs[:3]:
        s.append(f"**Example {e.get('index')} — {e.get('category')}, {e.get('country')}:** {e.get('reason', '')}\n")
        s.append(f"![example {e.get('index')}]({rel_ex}/{e.get('dir')}/comparison.png)\n")
    return "\n".join(s)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT / "final_v2_results" / "analysis"))
    ap.add_argument("--examples", default=str(OUT / "final_v2_inference_examples"),
                    help="folder written by make_v2_inference_examples.py")
    ap.add_argument("--examples-rel", default=None,
                    help="link prefix from the doc to the examples folder (default: computed relative path)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    ex = Path(a.examples).resolve()
    import os
    rel_ex = a.examples_rel or os.path.relpath(ex, out)

    disc_f = ROOT / "scripts" / "analysis_discussion.md"
    disc = disc_f.read_text().strip() if disc_f.is_file() else FALLBACK_DISCUSSION
    parts = [
        "# Algorithms, Training Choices and Comparative Performance Analysis\n",
        "**RS-MUCA road-barrier segmentation (HERE aerial tiles): DINOv3 ViT-L/16 Teacher → SegFormer-B3 Student, "
        "final delivered model**\n",
        "This document explains *why* the final system is built the way it is — data handling, Teacher and Student "
        "architectures, the semi-supervised distillation objective, and the optimisation / evaluation protocol — "
        "and analyses the final Teacher and Student against each other and against the earlier baseline models, empirically (tables and figures "
        "generated from the result files) and visually (held-out test tiles). The full technical specification is "
        "`../TECHNICAL_REPORT.md`.\n",
        "## Contents\n\n1. Problem and design goals\n2. Data handling choices\n3. The Teacher: why DINOv3 ViT-L/16\n"
        "4. The Student: why SegFormer-B3\n5. Semi-supervised knowledge transfer: the adapted RS-MUCA objective\n"
        "6. Optimisation, selection and evaluation protocol\n7. Comparative empirical analysis\n"
        "8. Visual comparison on held-out test tiles\n9. Discussion and conclusions\n",
        ALGO_TEXT.strip() + "\n",
        section_empirical(figdir, "figures"),
        section_visual(ex, rel_ex),
        "## 9. Discussion and conclusions\n\n" + disc + "\n",
        "---\n_Generated by `scripts/make_analysis_doc.py` from the result files; figures in `figures/`._\n",
    ]
    (out / DOC_NAME).write_text("\n".join(parts))
    print(f"wrote {out / DOC_NAME} and {len(list(figdir.glob('*.png')))} figures")


if __name__ == "__main__":
    main()

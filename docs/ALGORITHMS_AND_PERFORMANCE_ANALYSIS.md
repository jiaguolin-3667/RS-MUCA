# Algorithms, Training Choices and Comparative Performance Analysis

**RS-MUCA road-barrier segmentation (HERE aerial tiles): DINOv3 ViT-L/16 Teacher → SegFormer-B3 Student, final delivered model**

This document explains *why* the final system is built the way it is — data handling, Teacher and Student architectures, the semi-supervised distillation objective, and the optimisation / evaluation protocol — and analyses the final Teacher and Student against each other and against the earlier baseline models, empirically (tables and figures generated from the result files) and visually (held-out test tiles). The full technical specification is `../TECHNICAL_REPORT.md`.

## Contents

1. Problem and design goals
2. Data handling choices
3. The Teacher: why DINOv3 ViT-L/16
4. The Student: why SegFormer-B3
5. Semi-supervised knowledge transfer: the adapted RS-MUCA objective
6. Optimisation, selection and evaluation protocol
7. Comparative empirical analysis
8. Visual comparison on held-out test tiles
9. Discussion and conclusions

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

## 7. Comparative empirical analysis

All numbers are generated from the result files (`outputs/*/eval_test*/results.json`, `train_log.jsonl`, efficiency CSVs). Test numbers use the checkpoint with the best validation FG mIoU. Validation (729 tiles) and test (857 tiles) sets were fixed before training and never used for model selection. The earlier baseline B5 / B0 / B2 models were trained on a smaller data subset and are compared on the 214-tile test set that all models share.

### 7.1 Headline results (full 857-tile test set)

| Model | Selected step | Val FG mIoU | Test mIoU | Test FG mIoU | Pixel acc. |
|---|---:|---:|---:|---:|---:|
| DINOv3 ViT-L/16 Teacher | 16,000 | 0.4138 | 0.4914 | 0.4199 | 0.9907 |
| SegFormer-B3 Student | 15,500 | 0.3143 | 0.4206 | 0.3393 | 0.9884 |

- **Student retention:** the SegFormer-B3 Student keeps 80.8% of the Teacher's test FG mIoU (0.3393 vs 0.4199) with 7.1× fewer parameters.

### 7.2 Final models vs earlier baselines (214-tile test set)

![Model evolution](figures/fig1_model_evolution_prev_test.png)

| Model | mIoU | FG mIoU | Pixel acc. |
|---|---:|---:|---:|
| SegFormer-B5 Teacher (prev.) | 0.4126 | 0.3164 | 0.9879 |
| SegFormer-B0 Student (prev.) | 0.3663 | 0.2628 | 0.9852 |
| SegFormer-B2 Student (prev.) | 0.4251 | 0.3311 | 0.9875 |
| DINOv3 ViT-L/16 Teacher (final) | 0.5408 | 0.4657 | 0.9900 |
| SegFormer-B3 Student (final) | 0.4644 | 0.3769 | 0.9876 |

On this subset the final Teacher improves FG mIoU over the SegFormer-B5 Teacher baseline by +0.1492 (+47% relative), and the final Student improves over the best earlier Student (SegFormer-B2) by +0.0458 (+14% relative).

Tunnel wall is absent from this subset and is excluded from its averages (N/A convention).

### 7.3 Per-class performance

![Per-class IoU](figures/fig2_per_class_iou_full_test.png)

| Model | Guardrail | Double gr. | Jersey | Flat wall | Tunnel wall | Overpass fence | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv3 ViT-L/16 Teacher | 0.6242 | 0.5194 | 0.5073 | 0.4176 | 0.0666 | 0.5694 | 0.2348 |
| SegFormer-B3 Student | 0.5731 | 0.4515 | 0.4218 | 0.3087 | 0.0000 | 0.4627 | 0.1572 |

Student / Teacher IoU ratio per class (retention): Guardrail 92%, Double gr. 87%, Jersey 83%, Flat wall 74%, Tunnel wall 0%, Overpass fence 81%, Unknown 67%.

Row-normalised confusion matrices of the final models (percent of each ground-truth class's pixels):

![Confusion matrices](figures/fig7_confusion_matrices.png)

### 7.4 Per-country generalisation

![Per-country FG mIoU](figures/fig3_per_country_full_test.png)

| Model | DEU | AUT | BEL | FRA | NLD | Overall |
|---|---|---|---|---|---|---|
| DINOv3 ViT-L/16 Teacher | 0.4768 | 0.4817 | 0.3965 | 0.4001 | 0.4612 | 0.4199 |
| SegFormer-B3 Student | 0.3994 | 0.3519 | 0.2895 | 0.3107 | 0.3732 | 0.3393 |
| Student / Teacher | 84% | 73% | 73% | 78% | 81% | 81% |

### 7.5 Training dynamics

![Validation curves](figures/fig4_validation_curves.png)

| Model | Last validated step | Validations | Best val FG mIoU | Early-stopped |
|---|---:|---:|---:|---|
| DINOv3 ViT-L/16 Teacher | 16,000 | 16 | 0.4138 @ 16,000 | no |
| SegFormer-B3 Student | 16,000 | 32 | 0.3143 @ 15,500 | no |

![Student loss terms](figures/fig5_student_loss_terms.png)

### 7.6 Accuracy vs inference cost

| Model | Precision | Params | Latency (ms / 2048² tile, T4) |
|---|---|---:|---:|
| DINOv3 ViT-L/16 Teacher | FP32 | 336.6 M | 12800 ± 25 |
| DINOv3 ViT-L/16 Teacher | FP16 (autocast) | 336.6 M | 3238 ± 6 |
| SegFormer-B3 Student | FP32 | 47.2 M | 3038 ± 26 |
| SegFormer-B3 Student | FP16 (autocast) | 47.2 M | 1943 ± 2 |

Student speed-up over the Teacher (single 2048² tile, batch 1): FP32: 4.21×; FP16 (autocast): 1.67×; parameter reduction 7.1×.

![Accuracy vs latency](figures/fig6_accuracy_vs_latency.png)

## 8. Visual comparison on held-out test tiles

13 held-out test tiles were selected by a fixed, documented protocol (see `../inference_examples/README.md`): one well-predicted example per barrier class, the lowest-scoring barrier tiles, a rare-class failure, a barrier-free scene with the most false positives, the largest Teacher–Student disagreement, and typical (median) tiles so that every test country appears. Each `comparison.png` shows image, ground truth, Teacher and Student predictions (top row) and overlays plus error maps (bottom row: white = correct barrier, orange = wrong barrier class, red = missed, magenta = false positive).

![Overview of all examples](../inference_examples/overview_all_examples.png)

| # | Category | Country | GT classes | T tile mIoU | S tile mIoU | T barrier F1 | S barrier F1 | Figure |
|---|---|---|---|---:|---:|---:|---:|---|
| 1 | success | FRA | guardrail, double_guardrail, unknown_barrier | 0.81 | 0.70 | 0.92 | 0.86 | [comparison](../inference_examples/01_success_FRA_67221-46424-17_12022031212032101/comparison.png) |
| 2 | success | NLD | guardrail, double_guardrail | 0.84 | 0.83 | 0.92 | 0.89 | [comparison](../inference_examples/02_success_NLD_67364-42802-17_12020033300320120/comparison.png) |
| 3 | success | AUT | jersey_barrier, unknown_barrier | 0.75 | 0.72 | 0.79 | 0.77 | [comparison](../inference_examples/03_success_AUT_71596-45233-17_12023011130321102/comparison.png) |
| 4 | success | DEU | guardrail, jersey_barrier, wall_flat, overpass_fence, unknown_barrier | 0.51 | 0.41 | 0.82 | 0.82 | [comparison](../inference_examples/04_success_DEU_69364-43155-17_12020311031130122/comparison.png) |
| 5 | success | BEL | guardrail, jersey_barrier, tunnel_wall, overpass_fence | 0.22 | 0.22 | 0.66 | 0.62 | [comparison](../inference_examples/05_success_BEL_67155-43753-17_12020213023212013/comparison.png) |
| 6 | success | DEU | guardrail, double_guardrail, overpass_fence | 0.34 | 0.40 | 0.74 | 0.69 | [comparison](../inference_examples/06_success_DEU_68835-44457-17_12020330231302013/comparison.png) |
| 7 | success | AUT | guardrail, jersey_barrier, overpass_fence, unknown_barrier | 0.73 | 0.63 | 0.85 | 0.79 | [comparison](../inference_examples/07_success_AUT_69075-45860-17_12022112311210211/comparison.png) |
| 8 | challenging | BEL | guardrail, jersey_barrier, wall_flat, unknown_barrier | 0.20 | 0.13 | 0.57 | 0.52 | [comparison](../inference_examples/08_challenging_BEL_67157-43754-17_12020213023212121/comparison.png) |
| 9 | challenging | AUT | jersey_barrier, wall_flat | 0.10 | 0.23 | 0.77 | 0.79 | [comparison](../inference_examples/09_challenging_AUT_71354-46049-17_12023013232311012/comparison.png) |
| 10 | challenging | DEU | guardrail, jersey_barrier, wall_flat | 0.19 | 0.21 | 0.69 | 0.73 | [comparison](../inference_examples/10_challenging_DEU_69362-43154-17_12020311031130030/comparison.png) |
| 11 | challenging | FRA | guardrail, jersey_barrier, tunnel_wall, unknown_barrier | 0.32 | 0.17 | 0.88 | 0.85 | [comparison](../inference_examples/11_challenging_FRA_65379-47142-17_03133311101300231/comparison.png) |
| 12 | teacher-vs-student | NLD | guardrail, unknown_barrier | 0.77 | 0.41 | 0.86 | 0.64 | [comparison](../inference_examples/12_teacher-vs-student_NLD_67945-42564-17_12020122103101201/comparison.png) |
| 13 | typical | DEU | guardrail, unknown_barrier | 0.54 | 0.34 | 0.71 | 0.59 | [comparison](../inference_examples/13_typical_DEU_69234-44439-17_12020331221130232/comparison.png) |

Tile mIoU averages the IoU of the barrier classes present in that tile's ground truth; it is not comparable to the dataset-level FG mIoU, which pools pixels over all tiles.

**Example 1 — success, FRA:** well-predicted guardrail (class IoU T 0.88 / S 0.86, 16832 GT px)

![example 1](../inference_examples/01_success_FRA_67221-46424-17_12022031212032101/comparison.png)

**Example 2 — success, NLD:** well-predicted double_guardrail (class IoU T 0.89 / S 0.84, 18029 GT px)

![example 2](../inference_examples/02_success_NLD_67364-42802-17_12020033300320120/comparison.png)

**Example 3 — success, AUT:** well-predicted jersey_barrier (class IoU T 0.90 / S 0.87, 5051 GT px)

![example 3](../inference_examples/03_success_AUT_71596-45233-17_12023011130321102/comparison.png)

## 9. Discussion and conclusions

### 9.1 Main findings

1. **The Teacher backbone was the most important choice.**
   - The DINOv3 ViT-L/16 Teacher scores 0.4199 FG mIoU on the full 857-tile test set.
   - On the 214-tile test set shared with the earlier models, it scores 0.4657, against 0.3164 for the SegFormer-B5 Teacher baseline: +0.149 FG mIoU, about 47% relative.
   - This gain is larger than any change made to the distillation objective. Self-supervised features pre-trained on 1.7 B images transfer to thin, elongated barrier structures in aerial imagery far better than ImageNet-1k features. The linear-probe study (0.805 vs 0.670) predicted this before any segmentation training.
2. **A better Teacher gives a better Student, at the same cost.**
   - The SegFormer-B3 Student reaches 0.3393 FG mIoU on the full test set and 0.3769 on the 214-tile set.
   - On the 214-tile set it beats both the best earlier Student (B2, 0.3311; +0.046, +14% relative) and the earlier B5 *Teacher* (0.3164).
   - The Student therefore outperforms the earlier B5 Teacher with roughly half its parameters (47 M vs 85 M) and no transformer of DINOv3 size at inference time.
3. **Distillation keeps about 81% of the Teacher's accuracy at 7.1× fewer parameters.**
   - Retention is 80.8% of the Teacher's test FG mIoU.
   - On a Tesla T4, at batch 1 with a single 2048² tile, the Student is 4.2× faster in FP32 and 1.7× faster in FP16.
   - The FP16 gap is smaller because the Teacher's large matrix multiplications benefit most from tensor cores. In FP32 deployments, or on GPUs without fast FP16, the Student's advantage is the larger figure.

### 9.2 Where the Student loses accuracy

The Student keeps most of the Teacher's quality on frequent, visually distinctive classes. It loses the most on rare and ambiguous ones.

- **Kept well:** guardrail (92% of the Teacher's IoU), double guardrail (87%), jersey barrier (83%).
- **Lost more:** flat wall (74%) and unknown barrier (67%).
- **Tunnel wall:** the Teacher scores only 0.067 IoU and the Student 0.0. The test set contains only about 22.6 k tunnel-wall pixels, roughly 0.0006% of all pixels, in a handful of tiles.
  - The Teacher recovers 20% of them. The Student predicts no tunnel-wall pixels anywhere in the test set.
  - Its confusion row shows these pixels split between background (43%), overpass fence (30%) and guardrail (24%).
  - With so few labeled examples, the distillation signal for this class is weak and is swamped by the pseudo-label and consistency terms of the common classes.
  - Because FG mIoU averages the seven barrier classes equally, this one class costs the Student about 0.01 FG mIoU against the Teacher. The larger absolute gaps are on flat wall (−0.109), overpass fence (−0.107) and jersey barrier (−0.086).

The confusion matrices show the same error structure for both models:

- **Missed barriers dominate.** The largest off-diagonal mass for every barrier class is in the background column; mixing up one barrier class for another is much rarer.
  - 42–53% of unknown-barrier pixels are predicted as background.
  - 22–27% of flat-wall pixels are predicted as background.
- **Systematic class confusions:**
  - Jersey barrier → guardrail: 14% of jersey pixels for both models; the reverse is only 2–4%.
  - Flat wall vs overpass fence: 9–13%.
  - These pairs look alike from above at zoom-17 resolution: a concrete jersey barrier and a steel guardrail are both a few pixels wide.

The Student degrades by roughly the same factor everywhere, rather than failing in particular places.

### 9.3 Generalisation across countries

- **Teacher:** best in AUT (0.482) and DEU (0.477), weakest in BEL (0.397) and FRA (0.400).
- **Student:** follows the same ranking. Its retention is highest in DEU (84%) and NLD (81%) and lowest in AUT and BEL (73%).
- **Interpretation:**
  - DEU dominates the labeled data and the new unlabeled delivery, so both models are best calibrated there.
  - BEL and FRA have more urban interchanges, overpasses and wall-type barriers, which are exactly the harder classes in §9.2.
- **The new unlabeled imagery** included tiles from 14 countries, 9 of them without labels. It enters training only through pseudo-labels and the consistency terms, so its effect on test countries is indirect. The test set covers only the five labeled countries, so performance on the nine unlabeled-only countries has **not** been measured.

### 9.4 Training dynamics and the late instability of the Student

- **Teacher:** improved almost monotonically for the whole 16,000-update schedule. Its best validation score came at the very last validation (0.4138 at 16,000).
  - Early stopping never triggered.
  - The curve was still rising slowly (+0.008 over the last 3,000 updates).
  - A longer schedule would probably gain a little more, at about 1.8 days of single-GPU time per 16 k updates.
- **Student:** rose quickly to about 0.30 validation FG mIoU by update 6,000, then plateaued between 0.30 and 0.31.
- **Instability between updates 12,500 and 14,000:**
  - The masked consistency loss rose from about 0.23 (mean over 9,000–12,500) to about 1.46 (mean over 13,000–14,000).
  - Total loss rose from about 2.0 to about 5.8, and gradient norms increased several-fold.
  - Validation FG mIoU fell to 0.2675 at 13,000 and 0.2505 at 13,500.
  - Training did not diverge. No update produced non-finite parameters; mixed-precision overflow steps were skipped by the gradient scaler as designed.
  - The model recovered to 0.3133 at 14,500 and reached its best, **0.3143 at 15,500**, as the learning rate decayed.
- **Likely cause:** an interaction between the consistency weight, which reaches its full λ = 3.0 after half the schedule, and the uncertainty mask. The supervised and KD losses stayed nearly flat during the episode (sup 0.39 → 0.48, KD ≈ 0.23). The disturbance therefore came from the unlabeled-data terms, most plausibly a stretch of strongly perturbed unlabeled batches on which the Student and its EMA model disagreed confidently, so the certainty mask did not filter the disagreement. This was not isolated experimentally.
- **Effect on the delivered model:** none on correctness. Checkpoints are selected by validation FG mIoU, so the delivered Student comes from the recovered phase (15,500), not from the dip.
- **Lessons for future runs:**
  - Ramp λ to a lower ceiling (about 1.5–2.0).
  - Clip the per-pixel consistency loss.
  - Freeze the EMA update during loss spikes.

  These are noted as future work and were not tuned here.

### 9.5 Qualitative observations (Section 8)

- **Long straight sections:** on highway sections with long, unoccluded guardrails and double guardrails (examples 1–3), both models produce continuous, correctly classified lines. Tile mIoU is 0.70–0.84 and barrier F1 is 0.86–0.92.
- **Lower tile mIoU without poor localisation:** the "success" examples with lower tile mIoU (4–6) contain several co-located classes. There the barrier *is* found (barrier F1 0.62–0.82), but the class assigned to part of it is wrong. This is the jersey/guardrail and wall/fence confusion from §9.2.
- **Challenging tiles** (examples 8–11) are interchanges, shadows, tree cover and tunnel portals. Typical errors are fragmented predictions under occlusion and missed segments next to bridges.
  - In two of these tiles (9 and 10) the Student's tile mIoU is *higher* than the Teacher's. The gap between the two is not uniform, and on hard tiles the smaller model sometimes produces cleaner class assignments.
- **Largest Teacher–Student disagreement** (example 12): the Student breaks a continuous guardrail into short pieces and loses part of the unknown-barrier class. This is the typical form of its accuracy loss: lower recall on thin structures rather than spurious detections.
- **Away from roads:** both models produce very few false positives in fields, forest and built-up areas, consistent with pixel accuracy above 98.8%. Most remaining errors sit on or next to the road corridor.

### 9.6 Conclusions

- **The delivered system:** a DINOv3 ViT-L/16 Teacher trained on labeled tiles, distilled with the adapted RS-MUCA objective on 5,465 unlabeled tiles into a SegFormer-B3 Student.
- **Accuracy against the baselines:**
  - **Teacher:** 0.4199 FG mIoU on the full test set, a clear step up from the SegFormer baseline Teacher.
  - **Student:** 0.3393 FG mIoU on the full test set, the most accurate deployable model produced in the project. It is also more accurate than the previous Teacher.
- **Recommended use:**
  - Use the **Student** for large-area production inference, where its 7× smaller footprint and 1.7–4.2× speed-up matter.
  - Use the **Teacher** when accuracy is the priority, for re-labeling, or as the source of pseudo-labels for future rounds.
- **Most valuable next steps:**
  1. More labeled examples of the rare classes (tunnel wall, flat wall, unknown barrier).
  2. A labeled test sample from the unlabeled-only countries.
  3. A longer Teacher schedule.
  4. A gentler consistency ramp for the Student.

---
_Generated by `scripts/make_analysis_doc.py` from the result files; figures in `figures/`._

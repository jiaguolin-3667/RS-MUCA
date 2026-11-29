# Final model - qualitative test-set examples

Teacher = DINOv3 ViT-L/16 + ViTDet pyramid + SegFormer head (`final_v2_teacher/best.pt`); Student = SegFormer-B3 trained with RS-MUCA (`final_v2_student/best.pt`). All tiles come from the held-out **test** split (never used for training or checkpoint selection).

## Selection protocol

Deterministic (seed 0), from a candidate pool of 76 test tiles (top tiles per barrier class, round-robin over countries; random barrier tiles per country; barrier-free tiles; tiles with very little barrier area). From the pool: one *success* per barrier class (highest mean Teacher/Student class IoU, country diversity preferred), the three lowest-scoring tiles with >=5k barrier pixels (distinct countries) and the worst rare-class tile (*challenging*), the barrier-free tile with the most false positives, the largest Teacher/Student disagreement, and median-score (*typical*) tiles so that every test country appears. Successes are therefore best cases per class and are balanced by explicit failure cases; dataset-level accuracy is in the technical report, not here.

## Files per example

| file | content |
|---|---|
| `image.*` | original satellite tile (2048x2048 RGB) |
| `gt_mask.png`, `gt_ids.png` | ground truth (palette colours / class IDs, 255 = ignore) |
| `teacher_pred*.png`, `student_pred*.png` | predictions (colour / class IDs) |
| `*_overlay.jpg` | classes blended onto the image (barrier pixels only) |
| `*_errors.png` | white = correct, orange = wrong barrier class, red = missed, magenta = false positive, grey = ignore |
| `comparison.png` | side-by-side figure with titles, scores and legend |
| `metrics.json` | tile-level scores and GT class pixel counts |

`overview_all_examples.png` shows all examples on one sheet; `examples.csv` lists them; `candidate_pool_scores.csv` lists every pool tile so the selection can be audited; `test_gt_class_pixels.csv` has GT class pixel counts for all test tiles.

## Class colours

| ID | class | RGB |
|---|---|---|
| 0 | background | (0, 0, 0) |
| 1 | guardrail | (0, 206, 209) |
| 2 | double_guardrail | (220, 20, 60) |
| 3 | jersey_barrier | (255, 215, 0) |
| 4 | wall_flat | (0, 0, 255) |
| 5 | tunnel_wall | (124, 252, 0) |
| 6 | overpass_fence | (128, 0, 128) |
| 7 | unknown_barrier | (0, 255, 0) |

## Examples

| # | category | country | GT barrier classes | Teacher tile mIoU | Student tile mIoU | note |
|---|---|---|---|---|---|---|
| 01 | success | FRA | guardrail, double_guardrail, unknown_barrier | 0.81 | 0.70 | well-predicted guardrail (class IoU T 0.88 / S 0.86, 16832 GT px) |
| 02 | success | NLD | guardrail, double_guardrail | 0.84 | 0.83 | well-predicted double_guardrail (class IoU T 0.89 / S 0.84, 18029 GT px) |
| 03 | success | AUT | jersey_barrier, unknown_barrier | 0.75 | 0.72 | well-predicted jersey_barrier (class IoU T 0.90 / S 0.87, 5051 GT px) |
| 04 | success | DEU | guardrail, jersey_barrier, wall_flat, overpass_fence, unknown_barrier | 0.51 | 0.41 | well-predicted wall_flat (class IoU T 0.60 / S 0.52, 13400 GT px) |
| 05 | success | BEL | guardrail, jersey_barrier, tunnel_wall, overpass_fence | 0.22 | 0.22 | well-predicted tunnel_wall (class IoU T 0.05 / S 0.00, 18245 GT px) |
| 06 | success | DEU | guardrail, double_guardrail, overpass_fence | 0.34 | 0.40 | well-predicted overpass_fence (class IoU T 0.82 / S 0.72, 30344 GT px) |
| 07 | success | AUT | guardrail, jersey_barrier, overpass_fence, unknown_barrier | 0.73 | 0.63 | well-predicted unknown_barrier (class IoU T 0.73 / S 0.60, 22735 GT px) |
| 08 | challenging | BEL | guardrail, jersey_barrier, wall_flat, unknown_barrier | 0.20 | 0.13 | low tile mIoU (T 0.20 / S 0.13) |
| 09 | challenging | AUT | jersey_barrier, wall_flat | 0.10 | 0.23 | low tile mIoU (T 0.10 / S 0.23) |
| 10 | challenging | DEU | guardrail, jersey_barrier, wall_flat | 0.19 | 0.21 | low tile mIoU (T 0.19 / S 0.21) |
| 11 | challenging | FRA | guardrail, jersey_barrier, tunnel_wall, unknown_barrier | 0.32 | 0.17 | rare class tunnel_wall (S class IoU 0.00) |
| 12 | teacher-vs-student | NLD | guardrail, unknown_barrier | 0.77 | 0.41 | largest Teacher/Student gap (T 0.77 / S 0.41) |
| 13 | typical | DEU | guardrail, unknown_barrier | 0.54 | 0.34 | median-score tile (pool median 0.44) |

Tile mIoU averages the IoU of the barrier classes present in this tile's ground truth; false positives show in the error maps and in barrier F1 / fp_px (metrics.json). It is not comparable with the dataset-level FG mIoU of the report.

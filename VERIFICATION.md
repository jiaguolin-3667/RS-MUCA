# Export verification

Run 2026-11-29 20:28:56 UTC on the training machine, using only this folder (no
pretrained backbone weights; data read through `RSMUCA_DATA_ROOT`).

| check | result |
|---|---|
| checkpoint SHA-256 (`checkpoints/SHA256SUMS`) | all match |
| `pytest tests` inside the export | 50 passed, 6 skipped in 435.07s (0:07:15) |
| teacher: exported checkpoint + exported code vs. original checkpoint + original code, 6 test tiles | FG mIoU 0.497011 vs 0.497011, max abs metric difference 0.00e+00 |
| student: exported checkpoint + exported code vs. original checkpoint + original code, 6 test tiles | FG mIoU 0.366233 vs 0.366233, max abs metric difference 0.00e+00 |
| `scripts/predict.py` from the export | writes 67959-43708-17_12020302121332311_color.png, 67959-43708-17_12020302121332311_overlay.jpg, 67959-43708-17_12020302121332311_pred.png |
| `pip install --dry-run -r requirements.txt` | ok |

The archive was then built, every member's CRC was tested, the listing was compared with this folder, and an extracted copy was compared file by file (SHA-256).

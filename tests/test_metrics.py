import json

import numpy as np
import pandas as pd
import torch

from rsmuca.metrics import SegEvaluator, iou_from_confusion, update_confusion
from rsmuca.tables import country_table, write_comparison, write_country_table

NAMES = {0: "background", 1: "guardrail", 2: "double_guardrail", 3: "jersey_barrier", 4: "wall_flat",
         5: "tunnel_wall", 6: "overpass_fence", 7: "unknown_barrier"}


def test_confusion_and_ignore():
    conf = torch.zeros(3, 3, dtype=torch.int64)
    gt = torch.tensor([0, 1, 1, 2, 255])
    pr = torch.tensor([0, 1, 0, 2, 1])
    update_confusion(conf, pr, gt, 3)
    assert conf.tolist() == [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
    iou = iou_from_confusion(conf.numpy())
    assert np.allclose(iou, [0.5, 0.5, 1.0])


def test_absent_class_is_nan_even_with_false_positives():
    conf = np.array([[5, 2, 0], [0, 3, 0], [0, 0, 0]])
    conf[0, 2] = 4                       # predicted class 2, never in GT
    iou = iou_from_confusion(conf)
    assert np.isnan(iou[2])
    assert iou[0] == 5 / 11


def test_overall_uses_aggregated_confusion(tmp_path):
    """SYNTHETIC confusion matrices: Overall must equal IoU of the summed matrix."""
    ev = SegEvaluator(8)
    rng = np.random.default_rng(0)
    for c in ["DEU", "AUT", "BEL", "FRA", "NLD"]:
        gt = torch.from_numpy(rng.integers(0, 8, 5000))
        if c == "BEL":
            gt[gt == 5] = 0              # tunnel_wall absent in BEL
        pr = gt.clone()
        flip = torch.from_numpy(rng.random(5000) < 0.3)
        pr[flip] = torch.from_numpy(rng.integers(0, 8, int(flip.sum())))
        ev.update(pr, gt, c)
    res = ev.results(NAMES)
    df = country_table(res, NAMES)
    total = sum(np.array(res["confusion"][c]) for c in ["DEU", "AUT", "BEL", "FRA", "NLD"])
    iou = iou_from_confusion(total)
    row = df.set_index("Country").loc["Overall"]
    assert np.isclose(row["guardrail"], iou[1])
    assert np.isclose(row["Foreground mIoU"], np.nanmean(iou[1:]))
    assert pd.isna(df.set_index("Country").loc["BEL", "tunnel_wall"])
    assert list(df["Country"]) == ["DEU", "AUT", "BEL", "FRA", "NLD", "Overall"]
    write_country_table(res, NAMES, tmp_path / "t", "SYNTHETIC", banner="SYNTHETIC")
    csv = (tmp_path / "t" / "per_country_iou.csv").read_text()
    assert "N/A" in csv and "Foreground mIoU" in csv
    js = json.loads((tmp_path / "t" / "per_country_iou.json").read_text())
    assert js["rows"][2]["tunnel_wall"] is None
    cmp = write_comparison(df, df, tmp_path)
    assert np.allclose([v for v in cmp["Δ guardrail"]], 0)
    assert (tmp_path / "teacher_vs_student_iou.png").stat().st_size > 10000

"""Final Model V2: early stopping, new-data verification helpers and V1/V2 config invariants."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rsmuca.utils import EarlyStopping  # noqa: E402
import prepare_v2_data as p2  # noqa: E402

# keys that V2 may change relative to V1; everything else (architecture, crops, augmentation, losses,
# RS-MUCA / distillation hyperparameters, stability fixes, evaluation protocol) must be identical
ALLOWED = {("paths", "splits_dir"), ("paths", "output_dir"), ("teacher", "checkpoint"), ("train", "iterations"),
           ("train", "warmup_iters"), ("train", "val_interval"), ("train", "early_stopping")}


def flat(d, prefix=()):
    for k, v in d.items():
        if isinstance(v, dict) and k != "early_stopping":
            yield from flat(v, prefix + (k,))
        else:
            yield prefix + (k,), v


@pytest.mark.parametrize("v1,v2", [("final_teacher", "final_v2_teacher"), ("final_student", "final_v2_student")])
def test_v2_config_only_changes_schedule(v1, v2):
    a = dict(flat(yaml.safe_load((ROOT / f"configs/{v1}.yaml").read_text())))
    b = dict(flat(yaml.safe_load((ROOT / f"configs/{v2}.yaml").read_text())))
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed <= ALLOWED, changed - ALLOWED
    assert b[("train", "iterations")] > a[("train", "iterations")]
    assert b[("model", "pretrained")] == a[("model", "pretrained")]          # original pretrained weights
    assert "v2" in b[("paths", "output_dir")]
    if ("teacher", "checkpoint") in b:
        assert b[("teacher", "checkpoint")].startswith("final_v2_teacher/")
        assert b[("semi", "ctsa_freeze_bn_stats")] and b[("semi", "ctsa_out_ln")]


def test_early_stopping_disabled_by_default():
    es = EarlyStopping(None, 1000)
    for s in range(1, 100):
        es.update(0.1, s)
        assert not es.should_stop(s)


def test_early_stopping_patience_and_min_delta():
    es = EarlyStopping({"enabled": True, "patience_steps": 3000, "min_delta": 0.002, "min_steps": 4000}, 16000)
    hist = {1000: .20, 2000: .25, 3000: .30, 4000: .301, 5000: .3015, 6000: .3019}
    stops = []
    for s, v in hist.items():
        es.update(v, s)
        stops.append(es.should_stop(s))
    # last significant gain at 3000 (+0.001 etc. are below min_delta) -> stop at 6000, not before min_steps
    assert stops == [False, False, False, False, False, True]
    assert es.ref_step == 3000
    es2 = EarlyStopping({"enabled": True, "patience_steps": 3000, "min_delta": 0.0, "min_steps": 0.5}, 16000)
    assert es2.min_steps == 8000                                           # fraction of the schedule
    es2.load_state_dict(es.state_dict())
    assert es2.ref == pytest.approx(.30) and es2.ref_step == 3000


def test_quadkey_matches_v1_filenames():
    with open(ROOT / "splits_full_v2" / "labeled.csv") as fh:
        for r in list(csv.DictReader(fh))[:200]:
            assert p2.quadkey(int(r["x"]), int(r["y"]), int(r["z"])) == r["quadkey"]


def test_inspect_file_flags_corrupt_and_blank(tmp_path):
    rng = np.random.default_rng(0)
    good = tmp_path / "1-1-17_0.jpeg"
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(good, quality=90)
    r = p2.inspect_file(str(good))
    assert r["ok_decode"] and r["format"] == "JPEG" and r["mode"] == "RGB" and r["frac_black"] < .1
    trunc = tmp_path / "trunc.jpeg"
    trunc.write_bytes(good.read_bytes()[: len(good.read_bytes()) // 2])
    assert not p2.inspect_file(str(trunc))["ok_decode"]
    blank = tmp_path / "blank.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(blank)
    b = p2.inspect_file(str(blank))
    assert b["ok_decode"] and b["frac_black"] == 1.0 and b["gray_std"] == 0.0


def test_dhash_near_duplicate_detection():
    rng = np.random.default_rng(1)
    img = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).resize((256, 256), Image.BILINEAR))
    noisy = np.clip(img.astype(int) + rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
    other = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    h, hn, ho = p2.dhash256(img), p2.dhash256(noisy), p2.dhash256(other)
    assert p2.popcount(h ^ hn) <= 8 < p2.popcount(h ^ ho)

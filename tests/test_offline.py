"""Inference loading without the pretrained backbones (rsmuca/offline.py) and the exported checkpoints."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "DINOv3ViTModel"):
    pytest.skip("transformers without DINOv3", allow_module_level=True)

from rsmuca.models import DINOV3_ARCH  # noqa: E402
from rsmuca.offline import build_architecture, load_for_inference  # noqa: E402
from rsmuca.utils import load_config  # noqa: E402

DINO_CFG = ROOT / "pretrained_weights" / "dinov3-vitl16-pretrain-lvd1689m" / "config.json"
CKPTS = {"teacher": (ROOT / "checkpoints" / "final_v2_teacher_best.pt", "configs/final_v2_teacher.yaml"),
         "student": (ROOT / "checkpoints" / "final_v2_student_best.pt", "configs/final_v2_student.yaml")}


@pytest.mark.skipif(not DINO_CFG.is_file(), reason="DINOv3 config.json not present")
def test_dinov3_random_init_architecture_matches_official_config():
    from transformers import DINOv3ViTConfig
    a = DINOv3ViTConfig(**DINOV3_ARCH["vitl16"], layerscale_value=1.0, rope_theta=100.0, key_bias=False).to_dict()
    b = json.loads(DINO_CFG.read_text())
    ignore = {"architectures", "layerscale_value", "transformers_version", "pos_embed_rescale",
              "pos_embed_shift", "pos_embed_jitter", "drop_path_rate"}   # init constant / overridden in DINOv3Seg
    diff = {k: (a.get(k), b[k]) for k in b if k not in ignore and a.get(k) != b[k]}
    assert not diff, diff


def test_student_architecture_from_config_json():
    cfg = load_config("configs/final_v2_student.yaml")
    m = build_architecture(cfg["model"], 8)
    sd = m.state_dict()
    n = sum(v.numel() for v in sd.values() if v.is_floating_point())
    assert len(sd) == 644 and abs(n / 1e6 - 47.23) < 0.01
    out = m.eval()(torch.zeros(1, 3, 128, 128))
    assert out.shape == (1, 8, 32, 32)


@pytest.mark.parametrize("stage", ["student", "teacher"])
def test_exported_checkpoint_loads_strictly(stage):
    ckpt, cfg_path = CKPTS[stage]
    if not ckpt.is_file():
        pytest.skip(f"{ckpt.name} not present (only in the finalcode export)")
    cfg = load_config(cfg_path)
    model, st = load_for_inference(stage, cfg, ckpt, 8, torch.device("cpu"))
    assert st["stage"] == stage and st["step"] > 0 and 0 < st["best_metric"] < 1
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 128, 128))
    assert out.shape[:2] == (1, 8) and torch.isfinite(out).all()

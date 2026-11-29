import shutil

import pytest
import torch

from rsmuca.models import PretrainedWeightsError, build_model
from rsmuca.utils import PROJECT_ROOT

B0 = PROJECT_ROOT / "pretrained/mit-b0"


def test_missing_local_pretrained_is_an_error():
    with pytest.raises(FileNotFoundError):
        build_model({"variant": "b0", "pretrained": "pretrained/does-not-exist"}, 8, PROJECT_ROOT)


def test_wrong_variant_is_an_error():
    with pytest.raises(PretrainedWeightsError):
        build_model({"variant": "b5", "pretrained": str(B0)}, 8, PROJECT_ROOT)


def test_incomplete_encoder_weights_are_an_error(tmp_path):
    shutil.copy(B0 / "config.json", tmp_path / "config.json")
    sd = torch.load(B0 / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if "block.3" not in k}     # drop the last stage
    torch.save(sd, tmp_path / "pytorch_model.bin")
    with pytest.raises(PretrainedWeightsError):
        build_model({"variant": "b0", "pretrained": str(tmp_path)}, 8, PROJECT_ROOT)


def test_unreadable_weights_are_reported(tmp_path):
    shutil.copy(B0 / "config.json", tmp_path / "config.json")
    w = tmp_path / "pytorch_model.bin"
    shutil.copy(B0 / "pytorch_model.bin", w)
    w.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            build_model({"variant": "b0", "pretrained": str(tmp_path)}, 8, PROJECT_ROOT)
    finally:
        w.chmod(0o644)


def test_b2_student_loads_official_encoder_weights():
    from rsmuca.utils import load_config
    mc = load_config("configs/student_b2.yaml")["model"]
    m = build_model(mc, 8, PROJECT_ROOT)
    ref = torch.load(PROJECT_ROOT / mc["pretrained"] / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = m.net.state_dict()
    enc = [k for k in sd if k.startswith("segformer.")]
    assert enc and all(torch.equal(sd[k], ref[k]) for k in enc)
    assert m.channels == [64, 128, 320, 512] and list(m.net.config.depths) == [3, 4, 6, 3]
    assert m.net.decode_head.classifier.out_channels == 8


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_b2_config_differs_from_b0_only_where_intended():
    # Same RS-MUCA setup (Teacher, split, losses, augmentation, EMA, schedule, crops, eval windows).
    from rsmuca.utils import load_config
    b0 = _flatten(load_config("configs/student.yaml"))
    b2 = _flatten(load_config("configs/student_b2.yaml"))
    assert b2.keys() - b0.keys() == {"semi.ctsa_freeze_bn_stats", "semi.ctsa_out_ln"} and b0.keys() <= b2.keys()
    assert b2["semi.ctsa_freeze_bn_stats"] is True       # BN running-stat bug fix (B2 only)
    assert b2["semi.ctsa_out_ln"] is True                # CTSA output-scale / fp16 overflow fix (B2 only)
    diff = {k: (b0[k], b2[k]) for k in b0 if b0[k] != b2[k] and k != "_config_path"}
    assert diff == {
        "paths.output_dir": ("student", "student_b2"),
        "model.variant": ("b0", "b2"),
        "model.pretrained": ("pretrained/mit-b0", "pretrained/mit-b2"),
        "eval.batch_windows": (4, 2),           # memory only; results identical
    }

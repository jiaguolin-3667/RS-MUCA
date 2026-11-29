"""Final model (DINOv3 ViT-L Teacher -> SegFormer-B3 Student, 1024 crops): architecture,
distillation interfaces, RS-MUCA objective, augmentation. Needs .venv-final (transformers
with DINOv3). Architecture-only tests use a randomly initialised ViT-L (no gated weights)."""
import collections
import random

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "DINOv3ViTModel"):
    pytest.skip("transformers without DINOv3 (use .venv-final)", allow_module_level=True)

from rsmuca import data as D  # noqa: E402
from rsmuca.losses import SupervisedLoss  # noqa: E402
from rsmuca.models import (DINOv3Seg, PretrainedWeightsError, StudentAux, _check_dinov3_load,  # noqa: E402
                           build_model)
from rsmuca.palette import Palette  # noqa: E402
from rsmuca.semi import RSMUCAObjective, make_ema  # noqa: E402
from rsmuca.utils import PROJECT_ROOT, load_config  # noqa: E402

CUDA = torch.cuda.is_available()
DEV = torch.device("cuda" if CUDA else "cpu")
needs_cuda = pytest.mark.skipif(not CUDA, reason="ViT-L tests need a GPU")


@pytest.fixture(scope="module")
def teacher():
    torch.manual_seed(0)
    return DINOv3Seg("", 8, "vitl16", grad_checkpointing=True).to(DEV)


@needs_cuda
def test_teacher_pyramid_matches_mit_strides(teacher):
    teacher.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits, feats = teacher(torch.randn(1, 3, 512, 512, device=DEV), return_features=True)
    assert [tuple(f.shape[1:]) for f in feats] == [(256, 128, 128), (512, 64, 64), (1024, 32, 32), (1024, 16, 16)]
    assert tuple(logits.shape) == (1, 8, 128, 128)
    assert teacher.channels == [256, 512, 1024, 1024]


@needs_cuda
def test_teacher_backward_checkpointing_and_rope_determinism(teacher):
    teacher.train()                                  # drop_path 0, RoPE augmentation disabled
    x = torch.randn(1, 3, 256, 256, device=DEV)
    y = torch.randint(0, 8, (1, 256, 256), device=DEV)
    teacher.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        a = teacher(x)
    loss = SupervisedLoss(8).to(DEV)(a, y)["total"]
    assert torch.isfinite(loss)
    loss.backward()
    named = dict(teacher.named_parameters())
    for k in ("backbone.embeddings.patch_embeddings.weight", "backbone.layer.0.attention.q_proj.weight",
              "backbone.layer.23.mlp.down_proj.weight", "decode_head.neck.scales.0.0.weight",
              "decode_head.head.classifier.weight"):
        g = named[k].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, k
    with torch.no_grad():                            # same output train/eval and with/without ckpt
        teacher.decode_head.eval()                   # (decoder BN / dropout off)
        o1 = teacher(x)
        teacher.grad_checkpointing = False
        o2 = teacher(x)
        teacher.grad_checkpointing = True
    assert torch.allclose(o1, o2, atol=1e-4)
    teacher.zero_grad(set_to_none=True)


def test_dinov3_load_check_rejects_missing_or_wrong_arch():
    class C:
        hidden_size, num_hidden_layers, num_attention_heads = 1024, 24, 16
        intermediate_size, patch_size, num_register_tokens = 4096, 16, 4

    class N:
        config = C()
    _check_dinov3_load(N(), {"missing_keys": [], "mismatched_keys": []}, "vitl16", "x")
    with pytest.raises(PretrainedWeightsError):
        _check_dinov3_load(N(), {"missing_keys": ["layer.0.mlp.fc1.weight"], "mismatched_keys": []}, "vitl16", "x")
    C.hidden_size = 768
    with pytest.raises(PretrainedWeightsError):
        _check_dinov3_load(N(), {"missing_keys": [], "mismatched_keys": []}, "vitl16", "x")


def test_final_configs_keep_rsmuca_components_and_b2_fixes():
    t = load_config("configs/final_teacher.yaml")
    s = load_config("configs/final_student.yaml")
    assert t["model"]["arch"] == "dinov3" and "dinov3-vitl16" in t["model"]["pretrained"]
    assert s["model"]["variant"] == "b3" and s["model"]["pretrained"] == "pretrained/mit-b3"
    assert t["train"]["crop_size"] == s["train"]["crop_size"] == 1024
    assert t["train"]["fg_crop_prob"] == s["train"]["fg_crop_prob"] == 0.5
    assert t["paths"]["splits_dir"] == s["paths"]["splits_dir"] == "splits_full"
    assert t["paths"]["data_root"] == s["paths"]["data_root"] == "fulldata/data"
    assert t["paths"]["output_dir"] == "final_teacher" and s["paths"]["output_dir"] == "final_student"
    assert s["teacher"]["checkpoint"] == "final_teacher/best.pt"
    for k in ("model", ):
        for key in ("out_indices", "pyramid_channels", "decoder_hidden_size", "variant", "arch"):
            assert s["teacher"][key] == t[k][key], key
    sm = s["semi"]
    assert sm["ctsa_freeze_bn_stats"] is True and sm["ctsa_out_ln"] is True
    assert sm["use_ema"] and min(sm["w_pseudo"], sm["w_kd"], sm["w_feat"], sm["w_msuc"], sm["w_ctsa"]) > 0
    for c in (t, s):
        assert (c["eval"]["window"], c["eval"]["overlap"]) == (1024, 0.25)


@needs_cuda
@pytest.mark.skipif(not any((PROJECT_ROOT / 'pretrained' / 'mit-b3' / f).is_file()
                                  for f in ('model.safetensors', 'pytorch_model.bin')),
                   reason='MiT-B3 ImageNet weights not downloaded (python scripts/download_pretrained.py)')
def test_student_objective_all_losses_finite_grads_and_frozen_teacher(teacher):
    cfg = load_config("configs/final_student.yaml")
    student = build_model(cfg["model"], 8, PROJECT_ROOT).to(DEV).train()
    teacher.eval()
    with torch.no_grad():   # confident Teacher / Student so pseudo-label, CTSA and EMA masks are non-empty
        teacher.decode_head.head.classifier.bias[1] += 12.0
        student.net.decode_head.classifier.bias[1] += 6.0
    aux = StudentAux(student.channels, teacher.channels, 3, (0, 1, 2, 3), ctsa_out_ln=True).to(DEV).train()
    ema = make_ema(student)
    obj = RSMUCAObjective(student, teacher, aux, SupervisedLoss(8).to(DEV), cfg, 100, ema)
    bn = student.net.decode_head.batch_norm
    momenta = []
    h = bn.register_forward_pre_hook(lambda m, i: momenta.append(m.momentum))
    xl = torch.randn(1, 3, 256, 256, device=DEV)
    yl = torch.randint(0, 8, (1, 256, 256), device=DEV)
    xu = torch.randn(2, 3, 256, 256, device=DEV)
    random.seed(0)
    np.random.seed(0)
    res = obj(xl, yl, xu, step=90)
    h.remove()
    L = res["losses"]
    for k, v in L.items():
        assert torch.isfinite(v), k
    for k in ("sup", "pseudo", "kd", "feat", "ctsa"):
        assert float(L[k]) > 0, k
    assert res["stats"]["pseudo_conf_frac"] > 0 and res["stats"]["certain_frac"] > 0
    assert momenta == [bn.momentum, 0.0], momenta   # CTSA decode leaves BN running stats untouched
    L["total"].backward()
    for name, mod in (("student encoder", student.net.segformer), ("student head", student.net.decode_head),
                      ("projector", aux.projector), ("ctsa", aux.ctsa)):
        gs = [p.grad for p in mod.parameters() if p.requires_grad]
        assert gs and all(g is not None and torch.isfinite(g).all() for g in gs), name
        assert sum(float(g.abs().sum()) for g in gs) > 0, name
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    assert all(p.grad is None for p in ema.parameters())
    # feature-distillation interface: projector maps B3 widths onto the Teacher pyramid widths
    assert [m[0].out_channels for m in aux.projector.proj] == teacher.channels
    assert [m[0].in_channels for m in aux.projector.proj] == student.channels == [64, 128, 320, 512]


# --------------------------------------------------------------------------- augmentation
def _dihedral_id(a, b):
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(a, k, axes=(0, 1))
            if flip:
                t = t[:, ::-1]
            if np.array_equal(t, b):
                return k, flip
    raise AssertionError("not a dihedral transform")


def test_rotation_then_hflip_probabilities():
    random.seed(1)
    a = np.arange(4).reshape(2, 2)
    n = 8000
    ks, flips = collections.Counter(), 0
    for _ in range(n):
        (b,) = D.random_dihedral(a)
        k, f = _dihedral_id(a, b)
        ks[k] += 1
        flips += f
    for k in range(4):
        assert abs(ks[k] / n - 0.25) < 0.02, ks
    assert abs(flips / n - 0.5) < 0.02


@pytest.fixture(scope="module")
def palette():
    return Palette.from_yaml(PROJECT_ROOT / "configs/palette.yaml")


def _fake_tile(palette, seed=0):
    """2048x2048 RGB mask with thin barrier lines; the 'image' equals the mask colours, so
    image/mask alignment can be checked after any transform."""
    import yaml
    g = np.random.default_rng(seed)
    cols = np.array([c["rgb"] for c in yaml.safe_load((PROJECT_ROOT / "configs/palette.yaml").read_text())["colors"]],
                    np.uint8)
    m = np.zeros((2048, 2048), np.uint8)
    for _ in range(6):
        r, c = int(g.integers(0, 2040)), int(g.integers(1, len(cols)))
        if g.random() < 0.5:
            m[r:r + 6, 300:1700] = c
        else:
            m[300:1700, r:r + 6] = c
    return cols[m]


def test_labeled_crops_native_resolution_aligned_and_fg_guided(palette, monkeypatch):
    rgb = _fake_tile(palette)
    monkeypatch.setattr(D, "read_rgb", lambda p: rgb)
    calls = []
    real_fc = D.foreground_center
    monkeypatch.setattr(D, "foreground_center", lambda m: calls.append(1) or real_fc(m))
    ds = D.LabeledDataset([{"image": "i", "mask": "m", "country": "DEU"}], palette, 1024, 0.5,
                          augment=True, samples_per_epoch=10 ** 6)
    random.seed(3)
    n = 400
    full_ids = set(np.unique(palette.decode(rgb)).tolist())
    for i in range(n):
        before = len(calls)
        s = ds[i]
        img, mask = s["image"], s["mask"].numpy()
        assert tuple(img.shape) == (3, 1024, 1024) and mask.shape == (1024, 1024)   # crop, never resized
        assert set(np.unique(mask).tolist()) <= full_ids                             # original class IDs only
        back = (D.denormalize(img).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        assert np.array_equal(palette.decode(back), mask)                            # pixel-aligned
        if len(calls) > before:
            assert (mask > 0).any()                                                  # FG-guided crop has barriers
    assert abs(len(calls) / n - 0.5) < 0.08


def test_unlabeled_crops_never_touch_masks(monkeypatch):
    seen = []
    img = np.zeros((2048, 2048, 3), np.uint8)
    monkeypatch.setattr(D, "read_rgb", lambda p: seen.append(p) or img)
    ds = D.UnlabeledDataset(["a/images/x.png"], 1024)
    out = ds[0]
    assert set(out) == {"image"} and tuple(out["image"].shape) == (3, 1024, 1024)
    assert seen == ["a/images/x.png"]


def test_checkpointed_student_state_dict_loads_into_plain_model():
    from rsmuca.models import strip_checkpoint_wrappers
    cfg = load_config("configs/final_student.yaml")["model"]
    a = build_model(cfg, 8, PROJECT_ROOT)                                   # grad_checkpointing: true
    b = build_model({**cfg, "grad_checkpointing": False}, 8, PROJECT_ROOT)
    assert any(".layer." in k for k in a.state_dict())
    b.load_state_dict(strip_checkpoint_wrappers(a.state_dict()))            # strict
    b.load_state_dict(strip_checkpoint_wrappers(b.state_dict()))            # plain keys unchanged

import io

import numpy as np
import pytest
import yaml
from PIL import Image

from rsmuca.palette import Palette, UnverifiedMappingError, decode_palette_index
from rsmuca.utils import PROJECT_ROOT

PAL = Palette.from_yaml(PROJECT_ROOT / "configs/palette.yaml")


def _mask_with_all_colors(size=64):
    m = np.zeros((size, size, 3), np.uint8)
    w = size // len(PAL.colors)
    for k, c in enumerate(PAL.colors):
        m[:, k * w:(k + 1) * w] = c
    return m, w


def test_exact_colors_decode_to_palette_index():
    m, w = _mask_with_all_colors()
    idx = PAL.decode_index(m)
    for k in range(len(PAL.colors)):
        assert (idx[:, k * w:(k + 1) * w] == k).all()


def test_class_mapping_is_applied():
    m, w = _mask_with_all_colors()
    cls = PAL.decode(m)
    for k, cid in enumerate(PAL.color_to_class):
        assert (cls[:, k * w:(k + 1) * w] == cid).all()


def test_small_noise_snaps_to_nearest():
    rng = np.random.default_rng(0)
    m, w = _mask_with_all_colors()
    noisy = np.clip(m.astype(int) + rng.integers(-8, 9, m.shape), 0, 255).astype(np.uint8)
    assert (PAL.decode_index(noisy) == PAL.decode_index(m)).all()


def test_far_and_ambiguous_pixels_are_ignored():
    m = np.zeros((2, 2, 3), np.uint8)
    m[0, 0] = (128, 128, 128)           # far from every palette colour
    m[0, 1] = (0, 230, 104)             # halfway between lime (0,255,0) and turquoise (0,206,209)
    m[1, 0] = (62, 126, 0)              # halfway between black and lawn green
    idx = PAL.decode_index(m)
    assert idx[0, 0] == PAL.ignore_index
    assert idx[0, 1] == PAL.ignore_index
    assert idx[1, 0] == PAL.ignore_index
    assert idx[1, 1] == 0


def test_jpeg_roundtrip_mostly_preserved():
    m = np.zeros((128, 128, 3), np.uint8)
    m[40:44, :] = PAL.colors[1]          # thin line, like a guardrail
    m[:, 90:96] = PAL.colors[6]
    buf = io.BytesIO()
    Image.fromarray(m).save(buf, format="JPEG", quality=85)
    jpg = np.asarray(Image.open(buf).convert("RGB"))
    exact = PAL.decode_index(m)
    dec = PAL.decode_index(jpg)
    valid = dec != PAL.ignore_index
    assert valid.mean() > 0.9
    assert (dec[valid] == exact[valid]).mean() > 0.98   # conservative: wrong labels are rare


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        decode_palette_index(np.zeros((4, 4), np.uint8), PAL.colors, 60, 20)


def test_unverified_mapping_blocks(tmp_path):
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/palette.yaml").read_text())
    cfg["verified"] = False
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(UnverifiedMappingError):
        Palette.from_yaml(p).require_verified("training")
    cfg["verified"] = True
    p.write_text(yaml.safe_dump(cfg))
    Palette.from_yaml(p).require_verified("training")


def test_duplicate_class_ids_rejected(tmp_path):
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/palette.yaml").read_text())
    cfg["colors"][2]["class_id"] = cfg["colors"][1]["class_id"]
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        Palette.from_yaml(p)


def test_colorize_inverts_decode():
    m, _ = _mask_with_all_colors()
    assert (PAL.colorize(PAL.decode(m)) == m).all()


# Dataset readme.txt, "Color Code" / "Class_vs_Label".
README_MAPPING = {
    (0, 0, 0): (0, "background"),
    (0, 206, 209): (1, "guardrail"),
    (220, 20, 60): (2, "double_guardrail"),
    (255, 215, 0): (3, "jersey_barrier"),
    (0, 0, 255): (4, "wall_flat"),
    (124, 252, 0): (5, "tunnel_wall"),
    (128, 0, 128): (6, "overpass_fence"),
    (0, 255, 0): (7, "unknown_barrier"),
}


def test_mapping_matches_dataset_readme():
    assert PAL.verified
    got = {tuple(int(v) for v in rgb): (int(cid), PAL.class_names[int(cid)])
           for rgb, cid in zip(PAL.colors, PAL.color_to_class)}
    assert got == README_MAPPING
    for rgb, (cid, _) in README_MAPPING.items():
        m = np.full((4, 4, 3), rgb, np.uint8)
        assert (PAL.decode(m) == cid).all()
        assert PAL.class_color(cid) == rgb

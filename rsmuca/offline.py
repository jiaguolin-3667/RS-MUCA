"""Inference-time model loading that does not need the original pretrained backbone weights.

Training (``build_model``) always initialises from the official pretrained weights and fails
loudly if they are missing. For *inference from a trained checkpoint* those weights are
irrelevant: every parameter is overwritten by the checkpoint. ``build_for_inference`` therefore

* uses ``build_model`` unchanged when the pretrained directory (config.json + weights) is present
  (identical to the training / evaluation code path), and otherwise
* builds the identical architecture from the bundled ``config.json`` alone (no weight file) and
  relies on the strict ``load_state_dict`` of the trained checkpoint.

The DINOv3 random-init architecture (``DINOV3_ARCH``) matches the official ViT-L/16 config.json in
every architectural field (only ``layerscale_value``, an initialisation constant, differs, and it is
overwritten by the checkpoint); this is asserted in ``tests/test_offline.py``.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .models import (WEIGHT_FILES, DINOv3Seg, SegFormerSeg, build_model, strip_checkpoint_wrappers)
from .utils import PROJECT_ROOT, load_checkpoint


def _pretrained_dir(model_cfg: dict, root: Path) -> Path:
    p = Path(model_cfg.get("pretrained") or "")
    return p if p.is_absolute() else root / p


def has_pretrained_weights(model_cfg: dict, root: Path = PROJECT_ROOT) -> bool:
    d = _pretrained_dir(model_cfg, root)
    return (d / "config.json").is_file() and any((d / f).is_file() for f in WEIGHT_FILES)


def build_architecture(model_cfg: dict, num_classes: int, root: Path = PROJECT_ROOT) -> nn.Module:
    """Same module tree as ``build_model`` but without loading any pretrained weights."""
    mc = {**model_cfg, "grad_checkpointing": False}
    if mc.get("arch", "segformer") == "dinov3":
        return DINOv3Seg("", num_classes, mc["variant"],
                         out_indices=tuple(mc.get("out_indices", (5, 11, 17, 23))),
                         pyramid_channels=tuple(mc.get("pyramid_channels", (256, 512, 1024, 1024))),
                         decoder_hidden_size=int(mc.get("decoder_hidden_size", 768)),
                         drop_path_rate=0.0, grad_checkpointing=False)
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    cfg_json = _pretrained_dir(mc, root) / "config.json"
    if not cfg_json.is_file():
        raise FileNotFoundError(f"{cfg_json} not found (the MiT config.json is needed to build the Student)")
    scfg = SegformerConfig.from_json_file(str(cfg_json))
    scfg.num_labels = num_classes
    m = SegFormerSeg.__new__(SegFormerSeg)
    nn.Module.__init__(m)
    m.variant, m.num_classes = mc["variant"], num_classes
    m.net = SegformerForSemanticSegmentation(scfg)
    m.channels = list(m.net.config.hidden_sizes)
    return m


def build_for_inference(model_cfg: dict, num_classes: int, root: Path = PROJECT_ROOT) -> nn.Module:
    if has_pretrained_weights(model_cfg, root):
        return build_model({**model_cfg, "grad_checkpointing": False}, num_classes, root)
    return build_architecture(model_cfg, num_classes, root)


def load_for_inference(stage: str, cfg: dict, ckpt: str | Path, num_classes: int, device,
                       weights: str = "model"):
    """-> (model in eval mode on ``device``, checkpoint dict). Works with the full training
    checkpoints and with the weights-only checkpoints exported to ``finalcode/checkpoints``."""
    st = load_checkpoint(Path(ckpt))
    if st.get("stage") not in (None, stage):
        raise ValueError(f"{ckpt} is a {st.get('stage')} checkpoint, not {stage}")
    model = build_for_inference(cfg["model"], num_classes)
    model.load_state_dict(strip_checkpoint_wrappers(st[weights]), strict=True)
    return model.to(device).eval(), st


def export_weights_only(src: str | Path, dst: str | Path) -> dict:
    """Training checkpoint -> inference checkpoint (model weights + metadata; no optimizer/RNG)."""
    st = load_checkpoint(Path(src))
    keep = {k: st[k] for k in ("step", "best_metric", "val", "stage", "variant", "num_classes",
                               "class_names", "config", "synthetic") if k in st}
    keep["model"] = strip_checkpoint_wrappers(st["model"])
    keep["exported_from"] = Path(src).name
    keep["note"] = "weights-only export of best.pt (selected by val FG mIoU); optimizer/RNG/aux removed"
    torch.save(keep, dst)
    return keep

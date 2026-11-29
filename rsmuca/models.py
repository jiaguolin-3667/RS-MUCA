"""SegFormer Teacher (B5) / Student (B0) wrappers and cross-architecture modules."""
from __future__ import annotations

import getpass
import os
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from transformers import SegformerConfig, SegformerForSemanticSegmentation

# Channel widths / block depths of the four MiT stages (from the SegFormer paper / HF configs).
STAGE_CHANNELS = {"b0": [32, 64, 160, 256], "b2": [64, 128, 320, 512], "b3": [64, 128, 320, 512],
                  "b5": [64, 128, 320, 512]}
STAGE_DEPTHS = {"b0": [2, 2, 2, 2], "b2": [3, 4, 6, 3], "b3": [3, 4, 18, 3], "b5": [3, 6, 40, 3]}
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class PretrainedWeightsError(RuntimeError):
    pass


class _CheckpointedLayer(nn.Module):
    """Activation checkpointing for one HF ``SegformerLayer`` (HF has no built-in support)."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, hidden_states, height, width, output_attentions=False):
        if self.training and torch.is_grad_enabled() and not output_attentions:
            out = cp.checkpoint(lambda h: self.layer(h, height, width, False)[0], hidden_states,
                                use_reentrant=False)
            return (out,)
        return self.layer(hidden_states, height, width, output_attentions)


_CKPT_KEY = re.compile(r"(encoder\.block\.\d+\.\d+)\.layer\.")


def strip_checkpoint_wrappers(state_dict: dict) -> dict:
    """State dict of a model trained with ``grad_checkpointing`` (``_CheckpointedLayer`` adds a
    ``.layer.`` level) -> keys of the plain model used for evaluation / benchmarking."""
    return {_CKPT_KEY.sub(r"\1.", k): v for k, v in state_dict.items()}


class SegFormerSeg(nn.Module):
    """SegFormer returning logits (B, K, H/4, W/4) and the four encoder feature maps."""

    def __init__(self, pretrained: str, num_classes: int, variant: str,
                 grad_checkpointing: bool = False, local_files_only: bool = False):
        super().__init__()
        self.variant = variant
        self.num_classes = num_classes
        if pretrained:
            self.net, info = SegformerForSemanticSegmentation.from_pretrained(
                pretrained, num_labels=num_classes, ignore_mismatched_sizes=True,
                local_files_only=local_files_only, output_loading_info=True)
            _check_pretrained_load(self.net, info, variant, pretrained)
        else:  # random init (tests only)
            cfg = SegformerConfig.from_pretrained(f"nvidia/mit-{variant}") if not local_files_only \
                else SegformerConfig()
            cfg.num_labels = num_classes
            self.net = SegformerForSemanticSegmentation(cfg)
        self.channels = list(self.net.config.hidden_sizes)
        if grad_checkpointing:
            for blocks in self.net.segformer.encoder.block:
                for i in range(len(blocks)):
                    blocks[i] = _CheckpointedLayer(blocks[i])

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = self.net.segformer(x, output_hidden_states=True, return_dict=True)
        return list(out.hidden_states)

    def decode(self, feats: list[torch.Tensor]) -> torch.Tensor:
        return self.net.decode_head(feats)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feats = self.encode(x)
        logits = self.decode(feats)
        return (logits, feats) if return_features else logits


def _check_pretrained_load(net: nn.Module, info: dict, variant: str, source: str) -> None:
    """Fail loudly unless the architecture matches ``variant`` and every encoder weight
    came from the checkpoint. Only the decode head may be freshly initialised."""
    c = net.config
    if list(c.hidden_sizes) != STAGE_CHANNELS[variant] or list(c.depths) != STAGE_DEPTHS[variant]:
        raise PretrainedWeightsError(
            f"{source} is not MiT-{variant}: hidden_sizes {c.hidden_sizes}, depths {c.depths}")
    missing = [k for k in info["missing_keys"] if not k.startswith("decode_head.")]
    mismatched = [k for k, *_ in info["mismatched_keys"] if not k.startswith("decode_head.")]
    if missing or mismatched:
        raise PretrainedWeightsError(
            f"{source}: encoder weights not loaded (missing {missing[:5]}{'...' if len(missing) > 5 else ''}, "
            f"mismatched {mismatched[:5]}) - refusing to train from random initialisation")


def resolve_pretrained(name_or_path: str, root: Path) -> tuple[str, bool]:
    """Resolve a local copy under ./pretrained (works offline / from other accounts).

    A value that looks like a filesystem path must exist and be readable by the current
    user; there is no silent fallback to the Hub or to random initialisation."""
    if not name_or_path:
        return "", False
    p = Path(name_or_path)
    if not p.is_absolute():
        p = root / p
    looks_local = p.exists() or Path(name_or_path).is_absolute() or name_or_path.startswith(("pretrained", "."))
    if not looks_local:
        return name_or_path, False  # Hub repo id, e.g. "nvidia/mit-b5"
    hint = "run `python scripts/download_pretrained.py`"
    if not (p / "config.json").is_file():
        raise FileNotFoundError(f"Pretrained model not found: {p / 'config.json'} ({hint})")
    weights = [p / f for f in WEIGHT_FILES if (p / f).is_file()]
    if not weights:
        raise FileNotFoundError(f"No weight file ({' or '.join(WEIGHT_FILES)}) in {p} ({hint})")
    for f in [p / "config.json", *weights]:
        if not os.access(f, os.R_OK):
            raise PermissionError(
                f"{f} exists but is not readable by user {getpass.getuser()!r} "
                f"(mode {oct(f.stat().st_mode & 0o777)}); make it world-readable: chmod a+r {f}")
    return str(p), True


def build_model(cfg: dict, num_classes: int, root: Path) -> nn.Module:
    path, local = resolve_pretrained(cfg.get("pretrained", ""), root)
    if cfg.get("arch", "segformer") == "dinov3":
        return DINOv3Seg(path, num_classes, cfg["variant"],
                         out_indices=tuple(cfg.get("out_indices", DINOV3_OUT_INDICES[cfg["variant"]])),
                         pyramid_channels=tuple(cfg.get("pyramid_channels", (256, 512, 1024, 1024))),
                         decoder_hidden_size=int(cfg.get("decoder_hidden_size", 768)),
                         drop_path_rate=float(cfg.get("drop_path_rate", 0.0)),
                         grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
                         local_files_only=local)
    return SegFormerSeg(path, num_classes, cfg["variant"],
                        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
                        local_files_only=local)


# --------------------------------------------------------------------------- DINOv3 Teacher
# Architecture of the official DINOv3 ViT checkpoints (facebook/dinov3-vit*16-pretrain-*).
DINOV3_ARCH = {"vitl16": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16,
                          "intermediate_size": 4096, "patch_size": 16, "num_register_tokens": 4}}
# Intermediate blocks feeding the 4 pyramid levels (evenly spaced, last block included;
# the DINOv2/v3 dense-prediction convention for ViT-L).
DINOV3_OUT_INDICES = {"vitl16": (5, 11, 17, 23)}


def _norm2d(c: int) -> nn.Module:
    return nn.GroupNorm(32, c)   # batch-size independent (Teacher micro-batches are small)


class SimpleFeaturePyramid(nn.Module):
    """ViTDet-style neck: four stride-16 ViT token maps -> strides 4 / 8 / 16 / 32.

    Level i takes intermediate block ``out_indices[i]``: x4 by two stride-2 transposed convs,
    x2 by one, identity, /2 by max-pool; each followed by 1x1 + 3x3 conv with GroupNorm.
    The strides equal those of the four MiT stages, so the multi-scale Student interfaces
    (feature projector, CTSA, MSUC shapes) align spatially with the Teacher."""

    def __init__(self, dim: int, out_channels: tuple[int, ...]):
        super().__init__()
        c0, c1, c2, c3 = out_channels
        h = dim // 2
        self.scales = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(dim, h, 2, stride=2), _norm2d(h), nn.GELU(),
                          nn.ConvTranspose2d(h, h // 2, 2, stride=2)),
            nn.ConvTranspose2d(dim, h, 2, stride=2),
            nn.Identity(),
            nn.MaxPool2d(2),
        ])
        in_ch = [h // 2, h, dim, dim]
        self.out = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ci, co, 1, bias=False), _norm2d(co),
                          nn.Conv2d(co, co, 3, padding=1, bias=False), _norm2d(co))
            for ci, co in zip(in_ch, (c0, c1, c2, c3))])

    def forward(self, maps: list[torch.Tensor]) -> list[torch.Tensor]:
        return [o(s(m)) for s, o, m in zip(self.scales, self.out, maps)]


class DINOv3SegHead(nn.Module):
    """Neck + SegFormer all-MLP decoder. Named ``decode_head`` in :class:`DINOv3Seg` so that
    ``utils.param_groups`` gives the whole randomly initialised part the head learning rate."""

    def __init__(self, dim: int, pyramid_channels: tuple[int, ...], num_classes: int,
                 decoder_hidden_size: int):
        super().__init__()
        from transformers.models.segformer.modeling_segformer import SegformerDecodeHead
        self.neck = SimpleFeaturePyramid(dim, pyramid_channels)
        self.head = SegformerDecodeHead(SegformerConfig(
            hidden_sizes=list(pyramid_channels), num_encoder_blocks=4, num_labels=num_classes,
            decoder_hidden_size=decoder_hidden_size, classifier_dropout_prob=0.1))


class DINOv3Seg(nn.Module):
    """DINOv3 ViT backbone (official pretrained weights) + feature pyramid + SegFormer decoder.

    Same interface as :class:`SegFormerSeg`: ``encode`` returns four feature maps at strides
    4 / 8 / 16 / 32 (the pyramid outputs; these are what the Student distils), ``decode``
    returns logits at stride 4, ``forward(x, return_features)``.

    Input must be ImageNet-normalised with H, W divisible by 16 (the LVD-1689M checkpoints use
    ImageNet mean/std, the same normalisation as the Student). The RoPE coordinate
    augmentation that DINOv3 uses in pre-training (``pos_embed_rescale`` etc.) is disabled, so
    train and eval see the same positional encoding."""

    def __init__(self, pretrained: str, num_classes: int, variant: str = "vitl16",
                 out_indices: tuple[int, ...] = (5, 11, 17, 23),
                 pyramid_channels: tuple[int, ...] = (256, 512, 1024, 1024),
                 decoder_hidden_size: int = 768, drop_path_rate: float = 0.0,
                 grad_checkpointing: bool = False, local_files_only: bool = False):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        self.variant, self.num_classes = variant, num_classes
        self.out_indices = tuple(out_indices)
        overrides = {"drop_path_rate": drop_path_rate, "pos_embed_shift": None,
                     "pos_embed_jitter": None, "pos_embed_rescale": None}
        if pretrained:
            self.backbone, info = DINOv3ViTModel.from_pretrained(
                pretrained, local_files_only=local_files_only, output_loading_info=True,
                attn_implementation="sdpa", **overrides)
            _check_dinov3_load(self.backbone, info, variant, pretrained)
        else:  # random init (tests / memory probes only)
            cfg = DINOv3ViTConfig(**DINOV3_ARCH[variant], layerscale_value=1.0, rope_theta=100.0,
                                  key_bias=False, **overrides)
            cfg._attn_implementation = "sdpa"
            self.backbone = DINOv3ViTModel(cfg)
        c = self.backbone.config
        self.patch_size = c.patch_size
        self.num_prefix = 1 + c.num_register_tokens
        if max(self.out_indices) >= c.num_hidden_layers:
            raise ValueError(f"out_indices {self.out_indices} exceed {c.num_hidden_layers} blocks")
        self.decode_head = DINOv3SegHead(c.hidden_size, tuple(pyramid_channels), num_classes,
                                         decoder_hidden_size)
        self.channels = list(pyramid_channels)
        self.grad_checkpointing = grad_checkpointing

    def _blocks(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, h, w = x.shape
        if h % self.patch_size or w % self.patch_size:
            raise ValueError(f"input {h}x{w} not divisible by patch size {self.patch_size}")
        bb = self.backbone
        hs = bb.embeddings(x.to(bb.embeddings.patch_embeddings.weight.dtype))
        pos = bb.rope_embeddings(x)
        gh, gw = h // self.patch_size, w // self.patch_size
        maps = []
        for i, layer in enumerate(bb.layer):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                hs = cp.checkpoint(layer, hs, None, pos, use_reentrant=False)
            else:
                hs = layer(hs, position_embeddings=pos)
            if i in self.out_indices:
                t = bb.norm(hs)[:, self.num_prefix:]                       # patch tokens only
                maps.append(t.transpose(1, 2).reshape(b, -1, gh, gw))
            if i == max(self.out_indices):
                break
        return maps

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.decode_head.neck(self._blocks(x))

    def decode(self, feats: list[torch.Tensor]) -> torch.Tensor:
        return self.decode_head.head(feats)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feats = self.encode(x)
        logits = self.decode(feats)
        return (logits, feats) if return_features else logits


def _check_dinov3_load(net: nn.Module, info: dict, variant: str, source: str) -> None:
    """Fail loudly unless ``source`` is the expected DINOv3 ViT and every backbone weight loaded."""
    c, want = net.config, DINOV3_ARCH[variant]
    got = {k: getattr(c, k) for k in want}
    if got != want:
        raise PretrainedWeightsError(f"{source} is not DINOv3 {variant}: {got}")
    missing = list(info["missing_keys"])
    mismatched = [k for k, *_ in info["mismatched_keys"]]
    if missing or mismatched:
        raise PretrainedWeightsError(
            f"{source}: DINOv3 weights not loaded (missing {missing[:5]}{'...' if len(missing) > 5 else ''}, "
            f"mismatched {mismatched[:5]}) - refusing to train from random initialisation")


class FeatureProjector(nn.Module):
    """1x1 conv + BN projecting Student stage features to Teacher stage widths (FitNets-style)."""

    def __init__(self, s_channels: list[int], t_channels: list[int]):
        super().__init__()
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(s, t, 1, bias=False), nn.BatchNorm2d(t))
            for s, t in zip(s_channels, t_channels)])

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return [p(f) for p, f in zip(self.proj, feats)]


class CTSA(nn.Module):
    """Cross Teacher-Student Attention (adapted from RS-MUCA ``nets/ctsa.py``).

    As in RS-MUCA: features are mapped by 1x1 conv + GELU, layer-normed, the Student
    tokens form the queries and the Teacher tokens the keys/values of a multi-head
    *channel* attention (C x C, normalised with InstanceNorm before softmax), followed by
    a residual connection, LayerNorm and an output 1x1 conv + GELU.

    Modifications for heterogeneous Teacher/Student:
      * Teacher features (B5 width) are mapped to the Student width by a separate 1x1 conv.
      * Teacher features are resized to the Student stage resolution if needed.
      * Attention is computed per image (Student image i attends to Teacher image i,
        which sees the same, spatially aligned crop) instead of to keys concatenated
        across the whole batch.
      * The module is a persistent, trained submodule; RS-MUCA re-creates it with
        random weights every iteration.
      * ``out_ln``: optional parameter-free LayerNorm on the output, putting the fused
        features on the same normalised scale as the MiT stage outputs they replace. Without
        it the output scale is unconstrained (the Student decode head ends in train-mode BN)
        and the CTSA loss drove it up until the decode-head fp16 ``linear_fuse`` output
        overflowed (B2 step 2535). No parameters, so checkpoints load either way.
    """

    def __init__(self, s_channels: int, t_channels: int, num_heads: int = 3, dropout: float = 0.1,
                 out_ln: bool = False):
        super().__init__()
        c = s_channels
        self.num_heads = num_heads
        self.map_s = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU())
        self.map_t = nn.Sequential(nn.Conv2d(t_channels, c, 1), nn.GELU())
        self.norm_s = nn.LayerNorm(c, eps=1e-6)
        self.norm_t = nn.LayerNorm(c, eps=1e-6)
        self.q = nn.Linear(c, c * num_heads, bias=False)
        self.k = nn.Linear(c, c * num_heads, bias=False)
        self.v = nn.Linear(c, c * num_heads, bias=False)
        self.psi = nn.InstanceNorm2d(num_heads)
        self.out = nn.Linear(c * num_heads, c, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(c, eps=1e-6)
        self.map_out = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU())
        self.out_ln = nn.LayerNorm(c, eps=1e-6, elementwise_affine=False) if out_ln else None
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, f_s: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f_s.shape
        if f_t.shape[-2:] != (h, w):
            f_t = F.interpolate(f_t, size=(h, w), mode="bilinear", align_corners=False)
        es = self.map_s(f_s).flatten(2).transpose(1, 2)            # (B, N, C)
        et = self.map_t(f_t).flatten(2).transpose(1, 2)
        qs, kt = self.norm_s(es), self.norm_t(et)
        nh = self.num_heads
        q = self.q(qs).view(b, -1, nh, c).permute(0, 2, 3, 1)       # (B, h, C, N)
        k = self.k(kt).view(b, -1, nh, c).permute(0, 2, 1, 3)       # (B, h, N, C)
        v = self.v(kt).view(b, -1, nh, c).permute(0, 2, 3, 1)       # (B, h, C, N)
        # Channel attention contracts over all N = H*W tokens, so the raw logits grow
        # linearly with N (16384 at stage 0 of a 512 crop) and overflowed fp16 (max 65504)
        # before the 1/sqrt(N) scaling; InstanceNorm then turned inf into NaN. Run the
        # attention core in fp32 and split the scale as N^-1/4 on q and k (same function).
        with torch.autocast(device_type=f_s.device.type, enabled=False):
            dt = torch.promote_types(q.dtype, torch.float32)
            s = q.shape[-1] ** -0.25
            attn = torch.matmul(q.to(dt) * s, k.to(dt) * s)         # (B, h, C, C)
            attn = self.attn_drop(torch.softmax(self.psi(attn), dim=-1))
            ctx = torch.matmul(attn, v.to(dt))                       # (B, h, C, N)
        ctx = ctx.permute(0, 3, 1, 2).reshape(b, -1, nh * c)        # (B, N, h*C)
        y = self.proj_drop(self.out(ctx)) + es
        y = self.norm_out(y).transpose(1, 2).reshape(b, c, h, w)
        if self.out_ln is None:
            return self.map_out(y)
        # map_out is the only op whose output scale is unconstrained: run it in fp32 and
        # normalise straight away (|y| <= sqrt(c) per token), so nothing large reaches fp16.
        with torch.autocast(device_type=y.device.type, enabled=False):
            y = self.map_out(y.to(torch.promote_types(y.dtype, torch.float32)))
            return self.out_ln(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class StudentAux(nn.Module):
    """Training-only modules attached to the Student (discarded at inference)."""

    def __init__(self, s_channels: list[int], t_channels: list[int], ctsa_heads: int = 3,
                 ctsa_stages: tuple[int, ...] = (0, 1, 2, 3), ctsa_out_ln: bool = False):
        super().__init__()
        self.projector = FeatureProjector(s_channels, t_channels)
        self.ctsa_stages = tuple(ctsa_stages)
        self.ctsa = nn.ModuleDict({str(i): CTSA(s_channels[i], t_channels[i], ctsa_heads, out_ln=ctsa_out_ln)
                                   for i in self.ctsa_stages})

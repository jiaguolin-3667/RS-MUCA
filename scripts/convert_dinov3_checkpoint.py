"""Convert an original Meta DINOv3 ViT checkpoint (.pth, facebookresearch/dinov3 key layout) into a
Hugging Face ``DINOv3ViTModel`` directory (config.json + model.safetensors + SOURCE.json).

    python scripts/convert_dinov3_checkpoint.py \
        --pth pretrained_weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
        --out pretrained_weights/dinov3-vitl16-pretrain-lvd1689m

* The .pth is loaded with ``weights_only=True`` (no pickled code is executed).
* Its SHA-256 must start with the 8-hex suffix in the file name (torch.hub naming convention).
* The key mapping must be a bijection onto the HF model's state dict (no missing / unexpected keys);
  the fused qkv is split, the masked k-bias must be zero (HF ``key_bias=False``), and the stored RoPE
  periods must equal the HF frequencies.
* Verification: the converted HF model is compared, on a random input, against an independent
  re-implementation of the original Meta forward pass that uses the ORIGINAL tensors directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import DINOv3ViTConfig, DINOv3ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca.models import DINOV3_ARCH  # noqa: E402

BLOCK_MAP = {"norm1": "norm1", "attn.proj": "attention.o_proj", "ls1.gamma": "layer_scale1.lambda1",
             "norm2": "norm2", "mlp.fc1": "mlp.up_proj", "mlp.fc2": "mlp.down_proj",
             "ls2.gamma": "layer_scale2.lambda1"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_config(variant: str) -> DINOv3ViTConfig:
    # Values of the released DINOv3 ViT-L/16 LVD-1689M model (RoPE base 100, no k-bias, LayerNorm eps 1e-5,
    # plain GELU MLP, 4 register tokens). pos_embed_rescale is the pre-training augmentation; the
    # segmentation model disables it at load time.
    return DINOv3ViTConfig(**DINOV3_ARCH[variant], rope_theta=100.0, key_bias=False, query_bias=True,
                           value_bias=True, proj_bias=True, mlp_bias=True, layer_norm_eps=1e-5,
                           use_gated_mlp=False, hidden_act="gelu", layerscale_value=1e-5,
                           pos_embed_rescale=2.0, image_size=224)


def convert(sd: dict, cfg: DINOv3ViTConfig) -> dict:
    d = cfg.hidden_size
    out = {"embeddings.cls_token": sd["cls_token"],
           "embeddings.mask_token": sd["mask_token"].reshape(1, 1, d),
           "embeddings.register_tokens": sd["storage_tokens"],
           "embeddings.patch_embeddings.weight": sd["patch_embed.proj.weight"],
           "embeddings.patch_embeddings.bias": sd["patch_embed.proj.bias"],
           "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"]}
    used = {"cls_token", "mask_token", "storage_tokens", "patch_embed.proj.weight", "patch_embed.proj.bias",
            "norm.weight", "norm.bias", "rope_embed.periods"}
    for i in range(cfg.num_hidden_layers):
        p, q = f"blocks.{i}.", f"layer.{i}."
        w, b, m = sd[p + "attn.qkv.weight"], sd[p + "attn.qkv.bias"], sd[p + "attn.qkv.bias_mask"]
        bias = b * m   # the effective bias of the original LinearKMaskedBias forward
        if not torch.isfinite(bias).all() or bias[d:2 * d].abs().max() != 0:
            raise ValueError(f"block {i}: effective k-bias is non-zero / non-finite (HF key_bias=False)")
        for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
            out[q + f"attention.{name}.weight"] = w[j * d:(j + 1) * d]
        out[q + "attention.q_proj.bias"], out[q + "attention.v_proj.bias"] = bias[:d], bias[2 * d:]
        used |= {p + "attn.qkv.weight", p + "attn.qkv.bias", p + "attn.qkv.bias_mask"}
        for src, dst in BLOCK_MAP.items():
            for suf in ("", ".weight", ".bias"):
                if p + src + suf in sd and (suf or src.endswith("gamma")):
                    out[q + dst + suf] = sd[p + src + suf]
                    used.add(p + src + suf)
    if set(sd) - used:
        raise ValueError(f"unmapped checkpoint keys: {sorted(set(sd) - used)[:10]}")
    return {k: v.contiguous().clone() for k, v in out.items()}


@torch.no_grad()
def reference_forward(sd: dict, cfg: DINOv3ViTConfig, x: torch.Tensor) -> torch.Tensor:
    """Original-layout DINOv3 ViT forward (eval mode), written against the Meta keys."""
    d, h, n_layers = cfg.hidden_size, cfg.num_attention_heads, cfg.num_hidden_layers
    hd, eps, ps = d // h, cfg.layer_norm_eps, cfg.patch_size
    t = F.conv2d(x, sd["patch_embed.proj.weight"], sd["patch_embed.proj.bias"], stride=ps)
    B, _, gh, gw = t.shape
    t = t.flatten(2).transpose(1, 2)
    t = torch.cat([sd["cls_token"].expand(B, -1, -1), sd["storage_tokens"].expand(B, -1, -1), t], 1)
    n_pre = 1 + sd["storage_tokens"].shape[1]
    # RoPE: patch centres in [-1, 1], angles = 2*pi*coord / period (original periods tensor)
    ys = (torch.arange(0.5, gh) / gh) * 2 - 1
    xs = (torch.arange(0.5, gw) / gw) * 2 - 1
    coords = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), -1).flatten(0, 1)        # (HW, 2)
    ang = 2 * math.pi * coords[:, :, None] / sd["rope_embed.periods"].float()[None, None]  # (HW, 2, hd/4)
    ang = ang.flatten(1).tile(2)                                                           # (HW, hd)
    cos, sin = ang.cos(), ang.sin()

    def rope(z):  # z: (B, h, N, hd); prefix tokens are not rotated
        pre, pt = z[:, :, :n_pre], z[:, :, n_pre:]
        x1, x2 = pt.chunk(2, -1)
        return torch.cat([pre, pt * cos + torch.cat([-x2, x1], -1) * sin], 2)

    for i in range(n_layers):
        p = f"blocks.{i}."
        y = F.layer_norm(t, (d,), sd[p + "norm1.weight"], sd[p + "norm1.bias"], eps)
        qkv = F.linear(y, sd[p + "attn.qkv.weight"], sd[p + "attn.qkv.bias"] * sd[p + "attn.qkv.bias_mask"])
        q, k, v = qkv.reshape(B, -1, 3, h, hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v).transpose(1, 2).reshape(B, -1, d)
        t = t + sd[p + "ls1.gamma"] * F.linear(a, sd[p + "attn.proj.weight"], sd[p + "attn.proj.bias"])
        y = F.layer_norm(t, (d,), sd[p + "norm2.weight"], sd[p + "norm2.bias"], eps)
        y = F.linear(F.gelu(F.linear(y, sd[p + "mlp.fc1.weight"], sd[p + "mlp.fc1.bias"])),
                     sd[p + "mlp.fc2.weight"], sd[p + "mlp.fc2.bias"])
        t = t + sd[p + "ls2.gamma"] * y
    return F.layer_norm(t, (d,), sd["norm.weight"], sd["norm.bias"], eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="vitl16")
    ap.add_argument("--source", default="Google Drive copy of the official Meta DINOv3 release "
                                        "(dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth), provided by the user")
    args = ap.parse_args()
    pth, out = Path(args.pth), Path(args.out)

    digest = sha256(pth)
    m = re.search(r"-([0-9a-f]{8})\.pth$", pth.name)
    if not m or not digest.startswith(m.group(1)):
        raise SystemExit(f"SHA-256 {digest} does not match the file-name hash suffix of {pth.name}")
    print(f"sha256 {digest} (matches file-name suffix {m.group(1)})")

    sd = torch.load(pth, map_location="cpu", weights_only=True)
    sd = {k: v.float() if k != "rope_embed.periods" else v for k, v in sd.items()}
    if not all(torch.isfinite(v.float()).all() for v in sd.values()):
        raise SystemExit("checkpoint contains non-finite values")
    cfg = hf_config(args.variant)
    hf_sd = convert(sd, cfg)

    model = DINOv3ViTModel(cfg).eval()
    want = set(model.state_dict())
    if set(hf_sd) != want:
        raise SystemExit(f"key mismatch: missing {sorted(want - set(hf_sd))[:5]} unexpected {sorted(set(hf_sd) - want)[:5]}")
    for k, v in model.state_dict().items():
        if v.shape != hf_sd[k].shape:
            raise SystemExit(f"shape mismatch {k}: {tuple(hf_sd[k].shape)} vs {tuple(v.shape)}")
    inv = 1 / sd["rope_embed.periods"].float()
    if not torch.allclose(inv, model.rope_embeddings.inv_freq, rtol=1e-2):   # periods stored in bf16
        raise SystemExit(f"RoPE periods differ from HF rope_theta={cfg.rope_theta}")

    out.mkdir(parents=True, exist_ok=True)
    cfg.architectures = ["DINOv3ViTModel"]
    cfg.save_pretrained(out)
    save_file(hf_sd, out / "model.safetensors", metadata={"format": "pt"})

    # verification 1: reload through the same path the Teacher uses; every tensor bit-identical
    loaded, info = DINOv3ViTModel.from_pretrained(out, local_files_only=True, output_loading_info=True)
    if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise SystemExit(f"reload problems: {info}")
    rt = load_file(out / "model.safetensors")
    lsd = loaded.state_dict()
    if not all(torch.equal(rt[k], hf_sd[k]) and torch.equal(lsd[k], hf_sd[k]) for k in hf_sd):
        raise SystemExit("safetensors / reloaded weights differ from the converted tensors")
    # verification 2: HF forward == original-layout reference forward (fp32, CPU)
    loaded.eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 224, 320, generator=g)
    with torch.no_grad():
        hf = loaded(pixel_values=x).last_hidden_state
    ref = reference_forward(sd, cfg, x)
    err = (hf - ref).abs().max().item()
    cos = F.cosine_similarity(hf.flatten(1), ref.flatten(1)).min().item()
    print(f"HF vs reference forward: max |diff| {err:.2e}, min cosine {cos:.8f}")
    if not (cos > 0.99999 and err < 1e-2):
        raise SystemExit("converted model does not reproduce the original forward pass")
    rnd = DINOv3ViTModel(cfg).eval()
    with torch.no_grad():
        cos_rnd = F.cosine_similarity(rnd(pixel_values=x).last_hidden_state.flatten(1), ref.flatten(1)).max().item()
    print(f"(random-init model vs reference: cosine {cos_rnd:.4f})")

    meta = {"repo": "facebook/dinov3-vitl16-pretrain-lvd1689m", "revision": f"meta-release-{m.group(1)}",
            "source": args.source, "variant": args.variant, "file": "model.safetensors",
            "sha256": sha256(out / "model.safetensors"),
            "original": {"file": str(Path("..") / pth.name) if pth.parent == out.parent else str(pth.resolve()),
                         "sha256": digest, "format": "facebookresearch/dinov3 state dict", "num_keys": len(sd),
                         "params_M": round(sum(v.numel() for k, v in sd.items() if k != "rope_embed.periods") / 1e6, 3)},
            "conversion": "scripts/convert_dinov3_checkpoint.py (qkv split, masked k-bias dropped, keys renamed)",
            "verification": {"hf_vs_reference_max_abs_diff": err, "hf_vs_reference_min_cosine": cos,
                             "random_init_vs_reference_cosine": cos_rnd, "keys": len(hf_sd)}}
    (out / "SOURCE.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} ({len(hf_sd)} tensors)")


if __name__ == "__main__":
    main()

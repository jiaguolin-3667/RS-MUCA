"""Download the official pretrained encoders into ./pretrained so that
training works offline and from other Linux accounts (e.g. a JupyterLab kernel running
as `jupyter`; no per-user HF cache needed).

The files are copied byte-for-byte from the official Hugging Face repositories
(ImageNet-1k MiT encoders nvidia/mit-b{0,2,3,5}; DINOv3 ViT-L/16 facebook/dinov3-vitl16-pretrain-lvd1689m)
at a pinned revision; the weight file is checked against the repository's LFS SHA-256, and every file
is made world-readable (0644).

The DINOv3 repositories are GATED: accept the DINOv3 licence on the model page with your Hugging Face
account, then authenticate (`huggingface-cli login`, or HF_TOKEN=<token> in the environment).

    python scripts/download_pretrained.py            # skip models already verified
    python scripts/download_pretrained.py --force    # re-download
    python scripts/download_pretrained.py --models facebook/dinov3-vitl16-pretrain-lvd1689m nvidia/mit-b3
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MIT_FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")
DINO_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
# Pinned commits of the official repositories (verified 2026-10-21).
REVISIONS = {
    "nvidia/mit-b5": "40357155205b036cf11b61f132d53d2f8861f170",
    "nvidia/mit-b0": "80983a413c30d36a39c20203974ae7807835e2b4",
    "nvidia/mit-b2": "3bb39e8739149c3777d0325349b2a6c32c6413db",   # verified 2026-10-22
    "nvidia/mit-b3": "0e0522cf0515903a0d35abc5adc9df78a25fde7c",   # verified 2026-10-30
    # gated; revision = repository head on 2026-10-30 (api/models/... "sha")
    "facebook/dinov3-vitl16-pretrain-lvd1689m": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
}
# Files per repository (first = config, last = weights).
FILES = {r: (DINO_FILES if r.startswith("facebook/dinov3") else MIT_FILES) for r in REVISIONS}
MANIFEST = "SOURCE.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def already_ok(dst: Path) -> bool:
    m = dst / MANIFEST
    if not m.is_file():
        return False
    meta = json.loads(m.read_text())
    return (dst / meta["file"]).is_file() and sha256(dst / meta["file"]) == meta.get("sha256")


def fetch(repo: str, revision: str, dst: Path) -> dict:
    files = FILES.get(repo, MIT_FILES)
    WEIGHTS = files[-1]
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    except Exception as e:  # gated repo without accepted licence / token
        raise RuntimeError(f"Cannot access {repo}: {type(e).__name__}: {e}\n"
                           "If the repository is gated: accept its licence on huggingface.co and run "
                           "`huggingface-cli login` (or set HF_TOKEN).") from e
    lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    if WEIGHTS not in lfs:
        raise RuntimeError(f"{repo}@{revision} has no {WEIGHTS}")
    dst.mkdir(parents=True, exist_ok=True)
    # Remove weights from older layouts (e.g. a re-saved model.safetensors), which
    # transformers would otherwise prefer over the official pytorch_model.bin.
    for stale in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json",
                  "pytorch_model.bin.index.json"):
        if stale != WEIGHTS:
            (dst / stale).unlink(missing_ok=True)
    for f in files:
        src = hf_hub_download(repo, f, revision=revision)
        shutil.copyfile(src, dst / f)
        (dst / f).chmod(0o644)
    got = sha256(dst / WEIGHTS)
    if got != lfs[WEIGHTS]:
        (dst / WEIGHTS).unlink()
        raise RuntimeError(f"SHA-256 mismatch for {repo}/{WEIGHTS}: {got} != {lfs[WEIGHTS]}")
    meta = {"repo": repo, "revision": revision, "file": WEIGHTS, "sha256": got}
    (dst / MANIFEST).write_text(json.dumps(meta, indent=2) + "\n")
    (dst / MANIFEST).chmod(0o644)
    dst.chmod(0o755)
    return meta


def add_safetensors(dst: Path) -> None:
    """Write model.safetensors next to the verified official pytorch_model.bin (bit-identical
    tensors). transformers >= 4.50 refuses ``torch.load`` of .bin files with torch < 2.6
    (CVE-2025-32434), which the final-model environment (.venv-final) needs for DINOv3."""
    import torch
    from safetensors.torch import load_file, save_file
    meta = json.loads((dst / MANIFEST).read_text())
    if sha256(dst / meta["file"]) != meta["sha256"]:
        raise RuntimeError(f"{dst / meta['file']} does not match SOURCE.json; refusing to convert")
    sd = torch.load(dst / meta["file"], map_location="cpu", weights_only=True)
    sd = {k: v.contiguous() for k, v in sd.items()}
    out = dst / "model.safetensors"
    save_file(sd, str(out), metadata={"format": "pt"})
    back = load_file(str(out))
    if back.keys() != sd.keys() or any(not torch.equal(back[k], sd[k]) for k in sd):
        out.unlink()
        raise RuntimeError("safetensors round-trip mismatch")
    out.chmod(0o644)
    meta["safetensors"] = {"file": out.name, "sha256": sha256(out), "converted_from": meta["file"],
                           "note": "bit-identical tensors, converted locally by download_pretrained.py"}
    (dst / MANIFEST).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[ok] {out} ({len(sd)} tensors, identical to {meta['file']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(REVISIONS))
    ap.add_argument("--out", default=str(ROOT / "pretrained"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--safetensors", action="store_true",
                    help="also write a bit-identical model.safetensors for .bin checkpoints (needed by .venv-final)")
    args = ap.parse_args()
    for repo in args.models:
        dst = Path(args.out) / repo.split("/")[-1]
        if not args.force and already_ok(dst):
            print(f"[skip] {dst} already verified")
        else:
            meta = fetch(repo, REVISIONS.get(repo, "main"), dst)
            print(f"[ok] {repo}@{meta['revision'][:12]} -> {dst / meta['file']} (sha256 {meta['sha256'][:16]}...)")
        if args.safetensors and FILES.get(repo, MIT_FILES)[-1].endswith(".bin"):
            add_safetensors(dst)

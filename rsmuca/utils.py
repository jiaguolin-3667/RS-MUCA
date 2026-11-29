"""Config, seeding, logging, checkpointing and LR scheduling helpers."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- config
def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML; ``overrides`` like ["train.batch_size=1", "model.pretrained=null"]."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    cfg = yaml.safe_load(path.read_text()) or {}
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must look like key.sub=value, got {ov!r}")
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(p: str | Path | None, base: Path = PROJECT_ROOT) -> Path | None:
    if p is None:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else base / p


def output_root() -> Path:
    """Outputs go to $RSMUCA_OUTPUT_ROOT if set (e.g. when running as another Linux user
    who cannot write to the project directory), else <project>/outputs."""
    env = os.environ.get("RSMUCA_OUTPUT_ROOT")
    return Path(env) if env else PROJECT_ROOT / "outputs"


def stage_dir(cfg: dict) -> Path:
    d = resolve_path(cfg["paths"]["output_dir"], output_root())
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- seeding
def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


# --------------------------------------------------------------------------- logging
class JsonlLogger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **rec):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


# --------------------------------------------------------------------------- optim / schedule
def param_groups(model: torch.nn.Module, lr: float, head_lr_mult: float, weight_decay: float,
                 extra: list[torch.nn.Module] = ()):
    """Encoder at ``lr``; decode head and training-only modules at ``lr * head_lr_mult``.
    No weight decay on norms / biases (SegFormer recipe)."""
    groups = {k: {"params": [], "lr": lr * m, "weight_decay": wd}
              for k, m, wd in [("enc", 1, weight_decay), ("enc_nd", 1, 0.0),
                               ("head", head_lr_mult, weight_decay), ("head_nd", head_lr_mult, 0.0)]}
    def add(module, force_head=False):
        for n, p in module.named_parameters():
            if not p.requires_grad:
                continue
            head = force_head or "decode_head" in n
            nd = p.ndim <= 1 or "norm" in n.lower()
            groups[("head" if head else "enc") + ("_nd" if nd else "")]["params"].append(p)
    add(model)
    for m in extra:
        add(m, force_head=True)
    out = [g for g in groups.values() if g["params"]]
    for g in out:
        g["initial_lr"] = g["lr"]
    return out


def lr_factor(step: int, total: int, warmup: int, power: float = 1.0, min_factor: float = 0.0) -> float:
    """Linear warm-up then polynomial decay (SegFormer / mmseg default)."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_factor + (1 - min_factor) * (1 - prog) ** power


def set_lr(optimizer, factor: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = g["initial_lr"] * factor


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    state["rng"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save(state, tmp)
    os.replace(tmp, path)                     # atomic: never leaves a half-written ckpt


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def restore_rng(state: dict) -> None:
    rng = state.get("rng")
    if not rng:
        return
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def deepcopy_cfg(cfg: dict) -> dict:
    return copy.deepcopy({k: v for k, v in cfg.items()})


def cuda_mem_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0


def cycle(loader):
    """Infinite iterator over a DataLoader (re-shuffles every pass)."""
    while True:
        for batch in loader:
            yield batch


def fmt_secs(s: float) -> str:
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m" if s >= 3600 else f"{int(s // 60)}m{int(s % 60):02d}s"


def isfinite(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all()) if torch.is_tensor(x) else math.isfinite(x)


# --------------------------------------------------------------------------- reproducibility
def run_info(cfg: dict, argv: list[str]) -> dict:
    """Seeds, command line, library versions, GPU and pretrained-weight provenance of a run."""
    import platform
    import sys

    import transformers
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": list(argv), "seed": cfg.get("seed"),
            "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic": torch.backends.cudnn.deterministic,
            "pretrained_sources": {}}
    for sec in ("model", "teacher"):
        pre = (cfg.get(sec) or {}).get("pretrained")
        src = resolve_path(pre) / "SOURCE.json" if pre else None
        if src is not None and src.is_file():
            info["pretrained_sources"][sec] = json.loads(src.read_text())
    return info


class NonFiniteGuard:
    """Skip optimizer steps whose loss is non-finite (logged), abort after ``max_skips`` in
    total. ``max_skips == 0`` keeps the original behaviour (raise on the first one)."""

    def __init__(self, max_skips: int = 0):
        self.max_skips, self.skipped = int(max_skips or 0), 0

    def check(self, loss: torch.Tensor, step: int, detail) -> bool:
        """True if ``loss`` is finite; False if this step should be skipped; raises otherwise."""
        if isfinite(loss):
            return True
        self.skipped += 1
        if self.skipped > self.max_skips:
            raise FloatingPointError(f"Non-finite loss at step {step} ({self.skipped} non-finite "
                                     f"steps, limit {self.max_skips}): {detail}")
        print(f"WARNING: non-finite loss at step {step}, skipping the step "
              f"({self.skipped}/{self.max_skips}): {detail}", flush=True)
        return False


class EarlyStopping:
    """Conservative early stopping on validation FG mIoU (added for Final Model V2).

    Configured by ``train.early_stopping`` = {enabled, patience_steps, min_delta, min_steps}.
    Absent / disabled -> never stops (V1 behaviour). Training stops after a validation at
    ``step`` when ``step >= min_steps`` AND the last *significant* improvement (an increase of
    more than ``min_delta`` over the best value at that time) is ``>= patience_steps`` updates
    old. ``best.pt`` selection is unaffected (any strict improvement still saves best.pt).
    The state (``ref`` = best value at the last significant improvement, ``ref_step``) is saved
    in checkpoints so it survives a resume."""

    def __init__(self, cfg: dict | None, total: int):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.patience = int(cfg.get("patience_steps", 0))
        self.min_delta = float(cfg.get("min_delta", 0.0))
        ms = cfg.get("min_steps", 0)
        self.min_steps = int(round(ms * total)) if isinstance(ms, float) and ms <= 1.0 else int(ms)
        self.ref, self.ref_step = -1.0, 0

    def update(self, metric: float, step: int) -> None:
        if metric > self.ref + self.min_delta:
            self.ref, self.ref_step = float(metric), int(step)

    def should_stop(self, step: int) -> bool:
        return (self.enabled and step >= self.min_steps and self.patience > 0
                and step - self.ref_step >= self.patience)

    def state_dict(self) -> dict:
        return {"ref": self.ref, "ref_step": self.ref_step}

    def load_state_dict(self, st: dict | None) -> None:
        if st:
            self.ref, self.ref_step = float(st["ref"]), int(st["ref_step"])

    def describe(self) -> str:
        if not self.enabled:
            return "early stopping off"
        return (f"early stopping: patience {self.patience} updates, min_delta {self.min_delta}, "
                f"not before step {self.min_steps}")

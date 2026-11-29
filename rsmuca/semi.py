"""Adapted RS-MUCA objective for a frozen SegFormer-B5 Teacher and a SegFormer-B0 Student.

Per optimizer micro-step (labeled batch xl/yl, unlabeled weak view xu_w):

  L = L_sup                                    supervised CE + Dice            [RS-MUCA]
    + w_pseudo * L_pseudo                      B5 confident pseudo-labels       [modification]
    + w_kd     * L_kd                          pixel KL(B5 || B0), T            [modification]
    + w_feat   * L_feat                        projected 4-stage feature align  [modification]
    + λ(t)     * (L_cons + w_msuc * L_msuc)    EMA-B0 uncertainty-masked        [RS-MUCA]
                                               output + multi-scale consistency
    + w_ctsa   * L_ctsa                        Cross Teacher-Student Attention  [RS-MUCA, adapted]

λ(t) = consistency_max * sigmoid_rampup(t) and the entropy threshold schedule
(0.5 + 0.5 * ramp) * ln 2 follow RS-MUCA. The Student sees the strong view
(photometric jitter + CutMix/Cutout = RS-MUCA ``SA``); Teacher and EMA see the weak
view (crop + flip/rot90 in the loader), so all targets are pixel-aligned. Targets are
mixed with the same CutMix box as the Student input.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import apply_mix, cutmix_or_cutout_mask, strong_photometric
from .losses import (SupervisedLoss, entropy, feature_align_loss, kd_kl, masked_huber,
                     masked_pseudo_ce, sigmoid_rampup, uncertainty_threshold, up)
from .models import SegFormerSeg, StudentAux


def make_ema(student: nn.Module) -> nn.Module:
    ema = copy.deepcopy(student)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema: nn.Module, student: nn.Module, decay: float, step: int) -> None:
    """RS-MUCA ``update_ema_variables`` (Student -> EMA-Student; identical architectures)."""
    a = min(1 - 1 / (step + 1), decay)
    for e, s in zip(ema.parameters(), student.parameters()):
        e.mul_(a).add_(s.detach(), alpha=1 - a)
    for e, s in zip(ema.buffers(), student.buffers()):
        e.copy_(s)


@contextmanager
def frozen_bn_stats(module: nn.Module):
    """Train-mode BN (batch statistics, same gradients) without updating running statistics."""
    bns = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, mo in zip(bns, saved):
            m.momentum = mo


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode (frozen BN) but stochastic dropout / drop-path for MC uncertainty."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)) or "DropPath" in type(m).__name__:
            m.train()


class RSMUCAObjective(nn.Module):
    def __init__(self, student: SegFormerSeg, teacher: SegFormerSeg, aux: StudentAux,
                 sup_loss: SupervisedLoss, cfg: dict, total_steps: int, ema: nn.Module | None = None):
        super().__init__()
        self.student, self.teacher, self.aux, self.sup, self.ema = student, teacher, aux, sup_loss, ema
        self.s = cfg["semi"]
        self.amp = cfg["train"]["amp"]
        self.total = max(1, total_steps)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def _ac(self, device):
        return torch.autocast("cuda", enabled=self.amp and device.type == "cuda", dtype=torch.float16)

    @torch.no_grad()
    def _targets(self, xu_w: torch.Tensor, step: int) -> dict:
        s, dev = self.s, xu_w.device
        with self._ac(dev):
            t_logits, t_feats = self.teacher(xu_w, return_features=True)
        tgt = {"t_logits": t_logits.float(), "t_feats": [f.float() for f in t_feats]}
        if self.ema is not None:
            enable_mc_dropout(self.ema)
            probs = []
            for i in range(s["mc_passes"]):
                noise = torch.clamp(torch.randn_like(xu_w) * s["mc_noise_std"],
                                    -2 * s["mc_noise_std"], 2 * s["mc_noise_std"])
                with self._ac(dev):
                    e_logits, e_feats = self.ema(xu_w + noise, return_features=True)
                if i == 0:
                    tgt["ema_logits"] = e_logits.float()
                    tgt["ema_feats"] = [f.float() for f in e_feats]
                probs.append(e_logits.float().softmax(1))
            unc = entropy(torch.stack(probs).mean(0))                      # (B,1,H/4,W/4)
            thr = uncertainty_threshold(step, s["uncertainty_rampup"] * self.total, s.get("uncertainty_scale", 1.0))
            tgt["certain"] = (unc < thr).float()
            tgt["uncertainty_thr"] = thr
        return tgt

    def forward(self, xl: torch.Tensor, yl: torch.Tensor, xu_w: torch.Tensor, step: int) -> dict:
        s, dev = self.s, xl.device
        tgt = self._targets(xu_w, step)

        # ---- strong view (RS-MUCA SA) and identically mixed targets
        b, _, h, w = xu_w.shape
        box, perm = cutmix_or_cutout_mask(b, h, w, dev, s.get("p_cutmix", 0.5))
        xu_s = apply_mix(strong_photometric(xu_w), box, perm, fill=0.0)   # 0 = mean grey after norm
        mix = (lambda t: apply_mix(t, box, perm)) if perm is not None else (lambda t: t)
        t_prob = mix(up(tgt["t_logits"], (h, w)).softmax(1))
        conf, pseudo = t_prob.max(1)
        conf_mask = (conf >= s["pseudo_threshold"]).float()
        T = s["kd_temperature"]
        t_prob_T = mix((tgt["t_logits"] / T).softmax(1))
        t_feats = [mix(f) for f in tgt["t_feats"]]

        # ---- Student forward on labeled + strong unlabeled
        nl = xl.shape[0]
        with self._ac(dev):
            logits, feats = self.student(torch.cat([xl, xu_s]), return_features=True)
        logits_l, logits_u = logits[:nl], logits[nl:]
        feats_u = [f[nl:] for f in feats]

        out = {}
        sup = self.sup(logits_l, yl)
        out["sup"] = sup["total"]
        out["pseudo"] = masked_pseudo_ce(logits_u, pseudo, conf_mask)
        out["kd"] = kd_kl(logits_u, t_prob_T, T)
        with self._ac(dev):
            proj = self.aux.projector(feats_u)
        out["feat"] = feature_align_loss(proj, t_feats)

        lam = s["consistency_max"] * sigmoid_rampup(step, s["consistency_rampup"] * self.total)
        if self.ema is not None:
            certain = mix(tgt["certain"])
            out["cons"] = masked_huber(logits_u, mix(tgt["ema_logits"]), certain)
            out["msuc"] = sum(masked_huber(fs, mix(fe), certain)
                              for fs, fe in zip(feats_u, tgt["ema_feats"])) / len(feats_u)
        else:
            out["cons"] = out["msuc"] = logits.sum() * 0.0

        # ---- CTSA: Student queries attend to Teacher keys/values, decoded by the Student head
        # The CTSA-fused features have a different distribution from the real Student features;
        # letting them update the shared decode-head BN running stats corrupts eval mode and the
        # EMA (which copies those buffers). Collapsed the first B2 run; off by default (B0 as trained).
        if s["w_ctsa"] > 0:
            freeze = (frozen_bn_stats(self.student.net.decode_head) if s.get("ctsa_freeze_bn_stats", False)
                      else nullcontext())
            with self._ac(dev), freeze:
                fused = [self.aux.ctsa[str(i)](f, t_feats[i]) if str(i) in self.aux.ctsa else f
                         for i, f in enumerate(feats_u)]
                ctsa_logits = self.student.decode(fused)
            out["ctsa"] = masked_pseudo_ce(ctsa_logits, pseudo, conf_mask)
        else:
            out["ctsa"] = logits.sum() * 0.0

        out["total"] = (out["sup"] + s["w_pseudo"] * out["pseudo"] + s["w_kd"] * out["kd"]
                        + s["w_feat"] * out["feat"] + lam * (out["cons"] + s["w_msuc"] * out["msuc"])
                        + s["w_ctsa"] * out["ctsa"])
        out["ce"], out["dice"] = sup["ce"], sup["dice"]
        stats = {"lambda_cons": lam, "pseudo_conf_frac": float(conf_mask.mean()),
                 "certain_frac": float(tgt["certain"].mean()) if "certain" in tgt else None,
                 "uncertainty_thr": tgt.get("uncertainty_thr"), "cutmix": perm is not None}
        return {"losses": out, "stats": stats}

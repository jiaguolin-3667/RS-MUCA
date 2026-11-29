"""CTSA numerical stability (regression for `ctsa: nan` at Student step 293).

CTSA is channel attention: q @ k^T contracts over all N = H*W tokens, so the raw
logits grow linearly with N (N = 16384 at stage 0 of a 512 crop). In fp16 the raw sum
overflowed to inf before the 1/sqrt(N) scaling, and InstanceNorm turned inf into NaN.
"""
import pytest
import torch

from rsmuca.models import CTSA

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (fp16 autocast)")


def _correlated_inputs(b=2, cs=32, ct=64, hw=128, device="cpu"):
    # Spatially uniform features: every token contributes with the same sign to q @ k^T,
    # the worst case for the N-term sum (real stage-0 features are strongly correlated).
    g = torch.Generator().manual_seed(0)
    f_s = torch.randn(b, cs, 1, 1, generator=g).expand(b, cs, hw, hw).contiguous() * 3
    f_t = torch.randn(b, ct, 1, 1, generator=g).expand(b, ct, hw, hw).contiguous() * 3
    return f_s.to(device), f_t.to(device)


def _ctsa(device, qk_gain=1.0):
    torch.manual_seed(0)
    m = CTSA(32, 64, num_heads=3)
    with torch.no_grad():                          # qk_gain=2 gives |q| ~ 3.8, as measured in
        m.q.weight *= qk_gain                      # the crashed run's CTSA at step 250
        m.k.weight *= qk_gain
    return m.to(device).train()


@cuda
def test_ctsa_finite_under_fp16_at_stage0_resolution():
    m = _ctsa("cuda", qk_gain=2.0)                 # raw q @ k^T would reach ~1e5 > fp16 max
    f_s, f_t = _correlated_inputs(device="cuda")
    f_s.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.float16):
        y = m(f_s, f_t)
    assert torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert torch.isfinite(f_s.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


@cuda
def test_ctsa_fp16_matches_fp32():
    m = _ctsa("cuda", qk_gain=2.0).eval()                       # no dropout -> deterministic
    f_s, f_t = _correlated_inputs(hw=64, device="cuda")
    f_s = f_s + 0.5 * torch.randn_like(f_s)        # realistic: correlated + noise
    with torch.no_grad():
        ref = m(f_s, f_t)
        with torch.autocast("cuda", dtype=torch.float16):
            amp = m(f_s, f_t).float()
    assert (amp - ref).abs().max() < 5e-2


def test_ctsa_attention_logits_unchanged_by_stable_scaling():
    # The stable form must be the same function as the RS-MUCA formulation
    # softmax(InstanceNorm(q k^T / sqrt(N))) in exact arithmetic (checked in fp64).
    m = _ctsa("cpu").double().eval()
    f_s = torch.randn(2, 32, 16, 16, dtype=torch.float64)
    f_t = torch.randn(2, 64, 16, 16, dtype=torch.float64)
    with torch.no_grad():
        y = m(f_s, f_t)
        b, c, h, w = f_s.shape
        es = m.map_s(f_s).flatten(2).transpose(1, 2)
        et = m.map_t(f_t).flatten(2).transpose(1, 2)
        qs, kt = m.norm_s(es), m.norm_t(et)
        nh = m.num_heads
        q = m.q(qs).view(b, -1, nh, c).permute(0, 2, 3, 1)
        k = m.k(kt).view(b, -1, nh, c).permute(0, 2, 1, 3)
        v = m.v(kt).view(b, -1, nh, c).permute(0, 2, 3, 1)
        attn = torch.softmax(m.psi(torch.matmul(q, k) / (q.shape[-1] ** 0.5)), dim=-1)
        ctx = torch.matmul(attn, v).permute(0, 3, 1, 2).reshape(b, -1, nh * c)
        ref = m.map_out(m.norm_out(m.out(ctx) + es).transpose(1, 2).reshape(b, c, h, w))
    assert torch.allclose(y, ref, atol=1e-10)


def test_frozen_bn_stats_keeps_running_stats_and_batch_norm_output():
    # Regression for the first B2 run: the CTSA decode updated the decode-head BN running
    # stats with a second feature distribution, collapsing eval mode and the EMA.
    from rsmuca.semi import frozen_bn_stats
    torch.manual_seed(0)
    bn = torch.nn.BatchNorm2d(8).train()
    bn(torch.randn(4, 8, 5, 5))
    rm, rv = bn.running_mean.clone(), bn.running_var.clone()
    x = torch.randn(4, 8, 5, 5) * 50 + 20
    with frozen_bn_stats(torch.nn.Sequential(bn)):
        y = bn(x)
    assert torch.equal(bn.running_mean, rm) and torch.equal(bn.running_var, rv)
    assert bn.momentum == 0.1                      # restored
    assert torch.allclose(y, torch.nn.functional.batch_norm(x, None, None, bn.weight, bn.bias, True), atol=1e-5)
    bn(x)
    assert not torch.equal(bn.running_mean, rm)    # normal updates resume afterwards


# --- CTSA output scale (regression for `ctsa: nan` at B2 Student step 2535) ---------------
# The CTSA output feeds the Student decode head, which ends in train-mode BN, so the CTSA loss
# is blind to the output scale; it drove the CTSA output weights up (cos(dW, W) ~ 0.9) until
# the decode head's fp16 linear_fuse output passed 65504 (inf -> BN -> NaN). Measured at the
# crash: CTSA-path linear_fuse |out| 65645 vs ~110 on the real path, map_out ||W|| 61 vs 18
# at step 2000. Reproduced here with inflated map_out weights and a B2-sized decode head.
B2_CH, B5_CH = [64, 128, 320, 512], [64, 128, 320, 512]


def _b2_ctsa_path(out_ln, inflate, device):
    from transformers import SegformerConfig
    from transformers.models.segformer.modeling_segformer import SegformerDecodeHead
    torch.manual_seed(0)
    head = SegformerDecodeHead(SegformerConfig(hidden_sizes=B2_CH, decoder_hidden_size=768, num_labels=8))
    ctsa = torch.nn.ModuleList([CTSA(s, t, 3, out_ln=out_ln) for s, t in zip(B2_CH, B5_CH)])
    with torch.no_grad():
        for m in ctsa:                              # the drifted state: large CTSA output weights
            m.map_out[0].weight *= inflate
            m.map_out[0].bias += 0.5 * inflate
    head, ctsa = head.to(device).train(), ctsa.to(device).train()
    g = torch.Generator().manual_seed(1)
    sizes = [32, 16, 8, 4]                          # 128 crop; channel attention is N-independent here
    f_s = [torch.randn(4, c, s, s, generator=g).to(device) for c, s in zip(B2_CH, sizes)]
    f_t = [torch.randn(4, c, s, s, generator=g).to(device) for c, s in zip(B5_CH, sizes)]
    fuse = {}
    head.linear_fuse.register_forward_hook(lambda m, i, o: fuse.__setitem__("out", o.detach()))
    return head, ctsa, f_s, f_t, fuse


def _ctsa_loss(head, ctsa, f_s, f_t):
    from rsmuca.losses import masked_pseudo_ce
    with torch.autocast("cuda", dtype=torch.float16):
        logits = head([m(s, t) for m, s, t in zip(ctsa, f_s, f_t)])
    pseudo = torch.zeros(logits.shape[0], 128, 128, dtype=torch.long, device=logits.device)
    return masked_pseudo_ce(logits, pseudo, torch.ones(pseudo.shape, device=logits.device))


@cuda
def test_unnormalised_ctsa_output_scale_is_invisible_to_the_loss_then_overflows():
    # Documents the failure mode (out_ln=False is the B0 / pre-fix behaviour): the CTSA loss
    # is the same at 1x and 1e4x output scale (nothing restrains the drift), and at 3e4x the
    # fp16 decode head overflows and the loss is NaN.
    losses = [float(_ctsa_loss(*_b2_ctsa_path(False, k, "cuda")[:4])) for k in (1.0, 1e4)]
    assert abs(losses[0] - losses[1]) < 1e-3
    head, ctsa, f_s, f_t, fuse = _b2_ctsa_path(out_ln=False, inflate=3e4, device="cuda")
    loss = _ctsa_loss(head, ctsa, f_s, f_t)
    assert not torch.isfinite(fuse["out"]).all() and not torch.isfinite(loss)


@cuda
@pytest.mark.parametrize("inflate", [1.0, 60.0, 3e4, 1e6])
def test_ctsa_out_ln_keeps_loss_and_gradients_finite_under_fp16(inflate):
    head, ctsa, f_s, f_t, fuse = _b2_ctsa_path(out_ln=True, inflate=inflate, device="cuda")
    for f in f_s:
        f.requires_grad_(True)
    loss = _ctsa_loss(head, ctsa, f_s, f_t)
    assert torch.isfinite(loss)
    assert fuse["out"].float().abs().max() < 1e4    # far below the fp16 limit, independent of inflate
    (loss * 2.0 ** 16).backward()                   # GradScaler-sized loss scale
    params = [p for p in list(head.parameters()) + list(ctsa.parameters()) if p.grad is not None]
    assert params and all(torch.isfinite(p.grad).all() for p in params)
    assert all(torch.isfinite(f.grad).all() for f in f_s)


def test_ctsa_out_ln_output_is_bounded_and_scale_free():
    m = CTSA(32, 64, num_heads=3, out_ln=True).eval()
    f_s, f_t = torch.randn(2, 32, 8, 8), torch.randn(2, 64, 8, 8)
    with torch.no_grad():
        y = m(f_s, f_t)
        m.map_out[0].weight *= 1e3                  # GELU(1e3 x) ~ 1e3 ReLU(x): LN removes the scale
        m.map_out[0].bias *= 1e3
        y_big = m(f_s, f_t)
    assert y.abs().max() <= 32 ** 0.5 + 1e-4 and y_big.abs().max() <= 32 ** 0.5 + 1e-4
    assert torch.allclose(y.mean(1), torch.zeros(()), atol=1e-5)
    assert CTSA(32, 64).state_dict().keys() == CTSA(32, 64, out_ln=True).state_dict().keys()  # resumable

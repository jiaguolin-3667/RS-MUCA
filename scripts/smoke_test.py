"""End-to-end smoke tests (NO full training; at most two optimizer steps per stage).

    python scripts/smoke_test.py

Model-mechanics tests use clearly-labelled SYNTHETIC class-index masks, because the real
colour->class mapping may be unverified. Real data is only used for label-free I/O
checks (image loading, unlabeled loader, full-resolution sliding-window inference) and
to check that the real-data label gate refuses to run. Report:
outputs/smoke/smoke_report.json. Nothing here is model performance.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "smoke"
PY = sys.executable
RESULTS: list[dict] = []


def check(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                info = fn(*a, **k)
                RESULTS.append({"check": name, "status": "PASS", "info": info, "secs": round(time.time() - t0, 1)})
                print(f"[PASS] {name}" + (f" - {info}" if info else ""), flush=True)
                return info
            except Exception as e:  # noqa: BLE001
                RESULTS.append({"check": name, "status": "FAIL", "info": f"{type(e).__name__}: {e}",
                                "trace": traceback.format_exc()[-2500:], "secs": round(time.time() - t0, 1)})
                print(f"[FAIL] {name} - {type(e).__name__}: {e}", flush=True)
        return run
    return deco


def sh(args, expect_ok=True, timeout=1800):
    p = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    log = OUT / "logs" / (Path(args[0]).stem + "_" + str(len(list((OUT / "logs").glob("*")))) + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"$ {' '.join(args)}\n\n{p.stdout}\n--- stderr ---\n{p.stderr}")
    if expect_ok and p.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} exited {p.returncode}; see {log}\n{p.stderr[-1500:]}")
    return p


# --------------------------------------------------------------------------- checks
@check("1. python imports")
def t_imports():
    import torch, transformers  # noqa: F401,E401
    import rsmuca.data, rsmuca.engine, rsmuca.inference, rsmuca.losses, rsmuca.metrics  # noqa: F401,E401
    import rsmuca.models, rsmuca.palette, rsmuca.semi, rsmuca.splits, rsmuca.tables  # noqa: F401,E401
    return f"torch {torch.__version__}, transformers {transformers.__version__}, " \
           f"cuda {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'})"


@check("2-3. model init + pretrained weight loading (B5 & B0)")
def t_models(ctx):
    import torch
    from rsmuca.models import build_model
    for v in ("b5", "b0"):
        m = build_model({"variant": v, "pretrained": f"pretrained/mit-{v}"}, 8, ROOT)
        ref = torch.load(ROOT / f"pretrained/mit-{v}/pytorch_model.bin", map_location="cpu", weights_only=True)
        sd = m.net.state_dict()
        enc = [k for k in sd if k.startswith("segformer.")]
        bad = [k for k in enc if k not in ref or not torch.equal(sd[k], ref[k])]
        if not enc or bad:
            raise AssertionError(f"{v}: {len(bad)}/{len(enc)} encoder tensors differ from official weights")
        if m.net.decode_head.classifier.out_channels != 8:
            raise AssertionError("head is not 8-class")
        ctx[v] = m
    n5 = sum(p.numel() for p in ctx["b5"].parameters()) / 1e6
    n0 = sum(p.numel() for p in ctx["b0"].parameters()) / 1e6
    return f"B5 {n5:.1f}M params, B0 {n0:.1f}M params, all encoder tensors == official nvidia/mit-* weights"


def _fwd_bwd(model, crop, bs, ckpt):
    import torch
    from rsmuca.losses import SupervisedLoss
    from rsmuca.models import _CheckpointedLayer
    dev = torch.device("cuda")
    if ckpt:
        for blocks in model.net.segformer.encoder.block:
            for i in range(len(blocks)):
                if not isinstance(blocks[i], _CheckpointedLayer):
                    blocks[i] = _CheckpointedLayer(blocks[i])
    model.to(dev).train()
    crit = SupervisedLoss(8).to(dev)
    x = torch.randn(bs, 3, crop, crop, device=dev)
    y = torch.randint(0, 8, (bs, crop, crop), device=dev)          # SYNTHETIC labels
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16):
        logits, feats = model(x, return_features=True)
    loss = crit(logits, y)["total"]
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    if not (g > 0 and torch.isfinite(loss)):
        raise AssertionError("no gradient / non-finite loss")
    return logits.shape, [tuple(f.shape[1:]) for f in feats], torch.cuda.max_memory_allocated() / 2 ** 30


def _probe(model, crop, bs, ckpt):
    """Reduce batch, then crop, on OOM (smoke-test auto-fit)."""
    import torch
    tried = []
    while True:
        try:
            return (*_fwd_bwd(model, crop, bs, ckpt), crop, bs, tried)
        except torch.cuda.OutOfMemoryError:
            tried.append((crop, bs))
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if bs > 1:
                bs //= 2
            elif crop > 256:
                crop -= 128
            else:
                raise


@check("4-5. Teacher (B5) forward + backward @ configured crop/batch/grad-checkpointing, AMP")
def t_teacher(ctx):
    from rsmuca.utils import load_config
    c = load_config("configs/teacher.yaml")
    t = c["train"]
    shape, fshapes, mem, crop, bs, tried = _probe(ctx["b5"], t["crop_size"], t["batch_size"],
                                                  bool(c["model"].get("grad_checkpointing")))
    ctx["mem"]["teacher"] = {"crop": crop, "batch": bs, "peak_gb": round(mem, 2), "oom_tried": tried}
    if tried:
        _patch_cfg("configs/teacher.yaml", crop, bs, "batch_size")
    return f"logits {tuple(shape)}, feats {fshapes}, peak {mem:.2f} GB (crop {crop}, batch {bs})" + \
           (f"; reduced after OOM at {tried}" if tried else "")


@check("6-7. Student (B0) forward + backward")
def t_student(ctx):
    from rsmuca.utils import load_config
    t = load_config("configs/student.yaml")["train"]
    shape, fshapes, mem, crop, bs, tried = _probe(ctx["b0"], t["crop_size"],
                                                  t["batch_size"] + t["batch_size_unlabeled"], False)
    return f"logits {tuple(shape)}, feats {fshapes}, peak {mem:.2f} GB (crop {crop}, batch {bs})"


@check("8-9. pseudo-labels + RS-MUCA losses (KD, feature align, EMA consistency, MSUC, CTSA) @ student config")
def t_objective(ctx):
    import torch
    from rsmuca.losses import SupervisedLoss
    from rsmuca.models import StudentAux
    from rsmuca.semi import RSMUCAObjective, make_ema, update_ema
    from rsmuca.utils import load_config
    cfg = load_config("configs/student.yaml")
    t = cfg["train"]
    dev = torch.device("cuda")
    s, te = ctx["b0"].to(dev).train(), ctx["b5"].to(dev)
    aux = StudentAux(s.channels, te.channels, 3, (0, 1, 2, 3)).to(dev)
    ema = make_ema(s)
    obj = RSMUCAObjective(s, te, aux, SupervisedLoss(8).to(dev), cfg, 100, ema)
    bl, bu, crop = t["batch_size"], t["batch_size_unlabeled"], t["crop_size"]
    while True:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            xl = torch.randn(bl, 3, crop, crop, device=dev)
            yl = torch.randint(0, 8, (bl, crop, crop), device=dev)      # SYNTHETIC labels
            xu = torch.randn(bu, 3, crop, crop, device=dev)
            res = obj(xl, yl, xu, step=60)
            res["losses"]["total"].backward()
            break
        except torch.cuda.OutOfMemoryError:
            s.zero_grad(set_to_none=True)
            if bu > 1:
                bl, bu = max(1, bl // 2), bu // 2
            else:
                raise
    L = {k: float(v) for k, v in res["losses"].items()}
    bad = [k for k, v in L.items() if v != v or abs(v) == float("inf")]
    if bad:
        raise AssertionError(f"non-finite losses {bad}")
    for k in ("pseudo", "kd", "feat", "cons", "msuc", "ctsa"):
        if k not in L:
            raise AssertionError(f"missing loss {k}")
    if any(p.grad is not None for p in te.parameters()):
        raise AssertionError("frozen Teacher received gradients")
    if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.parameters()):
        raise AssertionError("projector/CTSA got no gradient")
    w0 = next(ema.parameters()).clone()
    update_ema(ema, s, 0.99, 10)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    ctx["mem"]["student"] = {"crop": crop, "batch_l": bl, "batch_u": bu, "peak_gb": round(mem, 2)}
    if (bl, bu) != (t["batch_size"], t["batch_size_unlabeled"]):
        _patch_cfg("configs/student.yaml", crop, bl, "batch_size")
        _patch_cfg("configs/student.yaml", crop, bu, "batch_size_unlabeled")
    s.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)

    # Untrained models never pass the confidence / uncertainty gates, so those losses are 0
    # above. Open the gates to verify they are non-zero and back-propagate.
    obj.s = {**obj.s, "pseudo_threshold": 0.0, "uncertainty_scale": 100.0}
    res2 = obj(xl[:1], yl[:1], xu[:2], step=60)
    L2 = res2["losses"]
    gated = {k: float(L2[k]) for k in ("pseudo", "cons", "msuc", "ctsa")}
    if not all(v > 0 for v in gated.values()):
        raise AssertionError(f"gated losses still zero with open gates: {gated}")
    for k in ("pseudo", "cons", "msuc", "ctsa"):
        s.zero_grad(set_to_none=True)
        aux.zero_grad(set_to_none=True)
        L2[k].backward(retain_graph=True)
        if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in s.parameters()):
            raise AssertionError(f"{k} gives no Student gradient")
    ctsa_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.ctsa.parameters())
    if not ctsa_grad:
        raise AssertionError("CTSA module receives no gradient from L_ctsa")
    s.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)
    return (f"open-gate losses {{{', '.join(f'{k}: {v:.4f}' for k, v in gated.items())}}} all >0 with Student/CTSA "
            f"gradients; default-gate losses {{{', '.join(f'{k}: {v:.4f}' for k, v in L.items())}}}; stats {res['stats']}; "
            f"teacher frozen, EMA updated={not torch.equal(w0, next(ema.parameters()))}; peak {mem:.2f} GB "
            f"(L{bl}+U{bu} @ {crop})")


def _patch_cfg(path, crop, bs, key):
    p = ROOT / path
    s = p.read_text()
    s = re.sub(rf"(\n  {key}:\s*)\d+", rf"\g<1>{bs}", s)
    s = re.sub(r"(\n  crop_size:\s*)\d+", rf"\g<1>{crop}", s)
    p.write_text(s)
    print(f"  !! OOM: {path} updated to crop_size={crop}, {key}={bs}")


@check("10. checkpoint save / load roundtrip")
def t_ckpt(ctx):
    import torch
    from rsmuca.models import build_model
    from rsmuca.utils import load_checkpoint, save_checkpoint
    m = ctx["b0"]
    p = OUT / "ckpt_roundtrip.pt"
    save_checkpoint(p, model=m.state_dict(), step=3)
    m2 = build_model({"variant": "b0", "pretrained": "pretrained/mit-b0"}, 8, ROOT)
    st = load_checkpoint(p)
    m2.load_state_dict(st["model"])
    same = all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    p.unlink()
    if not same or st["step"] != 3:
        raise AssertionError("mismatch after reload")
    return "state dict identical after reload"


@check("11+13. unit tests (palette decoding, metrics, splits, tables)")
def t_pytest():
    p = sh(["-m", "pytest", "-q", "tests"])
    return p.stdout.strip().splitlines()[-1]


@check("12. geographic split manifests (leakage + no masks for unlabeled)")
def t_splits():
    import csv
    from rsmuca.splits import count_adjacent
    sd = ROOT / "splits"
    if not (sd / "split_summary.json").is_file():
        sh(["scripts/prepare_splits.py"])
    rows = {n: list(csv.DictReader(open(sd / f"{n}.csv"))) for n in ("val", "labeled", "unlabeled", "test")}
    if "mask" in rows["unlabeled"][0]:
        raise AssertionError("unlabeled manifest contains mask paths")
    tr = {(r["country"], r["name"]) for n in ("val", "labeled", "unlabeled") for r in rows[n]}
    if len(tr) != 1194 or len(rows["test"]) != 214:
        raise AssertionError(f"counts: train {len(tr)} test {len(rows['test'])}")
    if {r["name"] for r in rows["test"]} & {n for _, n in tr}:
        raise AssertionError("test tiles in train manifests")
    adj = 0
    for c in ("DEU", "AUT", "BEL", "FRA", "NLD"):
        v = [(int(r["x"]), int(r["y"])) for r in rows["val"] if r["country"] == c]
        t = [(int(r["x"]), int(r["y"])) for n in ("labeled", "unlabeled") for r in rows[n] if r["country"] == c]
        adj += count_adjacent(v, t)
    if adj:
        raise AssertionError(f"{adj} val tiles touch train tiles")
    n = {k: len(v) for k, v in rows.items()}
    return f"{n}; val tiles adjacent to train: 0; labeled share of non-val train: " \
           f"{n['labeled'] / (n['labeled'] + n['unlabeled']):.1%}"


@check("real-data label gate refuses unverified mapping")
def t_gate():
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/palette.yaml").read_text())
    cfg["verified"] = False
    tmp = OUT / "palette_unverified.yaml"
    tmp.write_text(yaml.safe_dump(cfg))
    p = sh(["scripts/train_teacher.py", "--max-steps", "1", "--set", f"paths.palette={tmp}"], expect_ok=False)
    tmp.unlink()
    if p.returncode == 0 or "UnverifiedMappingError" not in p.stderr:
        raise AssertionError("training started despite unverified mapping!")
    return "train_teacher.py exits with UnverifiedMappingError on an unverified copy (as intended)"


@check("real-data I/O: unlabeled loader (images only) + labeled crop loader")
def t_real_io():
    from rsmuca.data import LabeledDataset, UnlabeledDataset, read_manifest
    from rsmuca.palette import Palette
    pal = Palette.from_yaml(ROOT / "configs/palette.yaml")
    u = UnlabeledDataset([r["image"] for r in read_manifest(ROOT / "splits/unlabeled.csv")[:2]], 512)
    xu = u[0]["image"]
    lab = LabeledDataset(read_manifest(ROOT / "splits/labeled.csv")[:2], pal, 512, 1.0)
    b = lab[0]
    vals = sorted(set(b["mask"].unique().tolist()))
    return f"unlabeled crop {tuple(xu.shape)}; labeled crop {tuple(b['image'].shape)} mask values {vals} " \
           "(decoded only to test I/O; no training on real labels)"


@check("full-resolution sliding-window inference on a real 2048x2048 image (B5)")
def t_sliding(ctx):
    import torch
    from rsmuca.data import read_manifest, read_rgb, to_tensor
    from rsmuca.inference import sliding_window_logits
    rec = read_manifest(ROOT / "splits/val.csv")[0]
    x = to_tensor(read_rgb(rec["image"]))[None].cuda()
    m = ctx["b5"].cuda().eval()
    t0 = time.time()
    p = sliding_window_logits(m, x, 8, 1024, 0.25, 2)
    torch.cuda.synchronize()
    if p.shape != (1, 8, 2048, 2048) or not torch.allclose(p.sum(1), torch.ones(1, 2048, 2048, device="cuda"), atol=1e-3):
        raise AssertionError(f"bad stitched output {tuple(p.shape)}")
    return f"probs {tuple(p.shape)} sum-to-1 OK, {time.time() - t0:.1f}s/image (untrained head; output not meaningful)"


@check("Stage 1 script: train_teacher.py --synthetic, 2 steps + val + checkpoint + resume")
def t_stage1():
    common = ["--synthetic", "--set", "train.grad_accum=1", "train.log_interval=1", "train.val_interval=2",
              "train.ckpt_interval=1", "eval.num_workers=0"]
    sh(["scripts/train_teacher.py", "--max-steps", "1", *common])
    p = sh(["scripts/train_teacher.py", "--max-steps", "2", "--resume", *common])
    if "Resumed from step 1" not in p.stdout:
        raise AssertionError("resume did not happen")
    d = ROOT / "outputs/teacher/_synthetic_smoke"
    assert (d / "best.pt").is_file() and (d / "latest.pt").is_file()
    return "steps 1 -> resume -> 2; " + [l for l in p.stdout.splitlines() if "VAL" in l][-1].strip()


@check("Stage 2 script: train_student.py --synthetic, 2 steps + val + checkpoint")
def t_stage2():
    p = sh(["scripts/train_student.py", "--synthetic", "--max-steps", "2", "--set", "train.grad_accum=1",
            "train.log_interval=1", "train.val_interval=2", "eval.num_workers=0"])
    d = ROOT / "outputs/student/_synthetic_smoke"
    assert (d / "best.pt").is_file()
    return [l for l in p.stdout.splitlines() if l.startswith("[student] step 2")][-1][:160]


@check("14. evaluation + HERE-style tables (SYNTHETIC)")
def t_tables():
    import pandas as pd
    from rsmuca.palette import Palette
    from rsmuca.tables import country_table, write_comparison
    for st in ("teacher", "student"):
        sh(["scripts/evaluate.py", "--stage", st, "--synthetic", "--set", "eval.num_workers=0"])
    pal = Palette.from_yaml(ROOT / "configs/palette.yaml")
    banner = "SYNTHETIC SMOKE TEST - NOT MODEL PERFORMANCE"
    tdf = country_table(json.loads((ROOT / "outputs/teacher/_synthetic_smoke/eval_test/results.json").read_text()), pal.class_names)
    sdf = country_table(json.loads((ROOT / "outputs/student/_synthetic_smoke/eval_test/results.json").read_text()), pal.class_names)
    write_comparison(tdf, sdf, OUT / "tables", banner)
    files = [ROOT / f"outputs/{s}/_synthetic_smoke/per_country_iou.{e}" for s in ("teacher", "student")
             for e in ("png", "csv", "json")] + [OUT / f"tables/teacher_vs_student_iou.{e}" for e in ("png", "csv", "json")]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise AssertionError(f"missing {missing}")
    df = pd.read_csv(files[1])
    if list(df["Country"]) != ["DEU", "AUT", "BEL", "FRA", "NLD", "Overall"] or len(df.columns) != 9:
        raise AssertionError(f"bad table layout {df.columns.tolist()}")
    return f"{len(files)} files written (synthetic-labelled)"


@check("15. notebooks: valid nbformat + code cells parse")
def t_notebooks():
    import nbformat
    msgs = []
    for nb in ("train.ipynb", "verify_masks.ipynb"):
        n = nbformat.read(ROOT / nb, as_version=4)
        nbformat.validate(n)
        for i, c in enumerate(n.cells):
            if c.cell_type == "code":
                src = "\n".join(l for l in c.source.splitlines() if not l.lstrip().startswith(("!", "%")))
                try:
                    ast.parse(src)
                except SyntaxError as e:
                    raise AssertionError(f"{nb} cell {i}: {e}")
        msgs.append(f"{nb}: {len(n.cells)} cells")
    return "; ".join(msgs)


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = {"mem": {}}
    t_imports()
    t_models(ctx)
    if torch.cuda.is_available() and "b5" in ctx:
        t_teacher(ctx)
        t_student(ctx)
        t_objective(ctx)
        t_sliding(ctx)
    t_ckpt(ctx)
    ctx.pop("b5", None)
    ctx.pop("b0", None)
    torch.cuda.empty_cache()
    t_pytest()
    t_splits()
    t_gate()
    t_real_io()
    t_stage1()
    t_stage2()
    t_tables()
    t_notebooks()
    rep = {"results": RESULTS, "memory": ctx["mem"],
           "passed": sum(r["status"] == "PASS" for r in RESULTS), "failed": sum(r["status"] == "FAIL" for r in RESULTS),
           "note": "Smoke tests use synthetic masks for model mechanics; no number here is model performance."}
    (OUT / "smoke_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\n{rep['passed']} passed, {rep['failed']} failed -> {OUT / 'smoke_report.json'}")
    sys.exit(1 if rep["failed"] else 0)


if __name__ == "__main__":
    main()

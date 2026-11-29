"""Stage 1: supervised Teacher (SegFormer-B5, or DINOv3 ViT-L for the final model) on the labeled subset.

    python scripts/train_teacher.py --config configs/teacher.yaml [--resume]

Saves <output_root>/teacher/{latest.pt,best.pt,train_log.jsonl,val/...}. ``best.pt``
is selected by validation foreground mIoU on the geographic validation split.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca import engine  # noqa: E402
from rsmuca.losses import SupervisedLoss  # noqa: E402
from rsmuca.models import build_model  # noqa: E402
from rsmuca.utils import (PROJECT_ROOT, EarlyStopping, JsonlLogger, NonFiniteGuard, cuda_mem_gb, cycle, fmt_secs,  # noqa: E402
                          load_checkpoint, run_info, load_config, lr_factor, param_groups, restore_rng,
                          save_checkpoint, save_json, set_lr, set_seed, stage_dir)


def main():
    args = engine.common_args(__doc__, "configs/teacher.yaml").parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]
    set_seed(cfg["seed"])
    palette = engine.load_palette(cfg)
    if not args.synthetic:
        engine.assert_real_data_ready(cfg, palette, "Teacher training")
        if not cfg["model"].get("pretrained"):
            raise SystemExit("model.pretrained is empty: real training never starts from a random encoder")
    out = stage_dir(cfg)
    if args.synthetic:
        out = out / "_synthetic_smoke"
        out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA not available - training on CPU will be extremely slow.")

    model = build_model(cfg["model"], palette.num_classes, PROJECT_ROOT).to(device)
    cw = None if args.synthetic else engine.class_weights(cfg, palette)
    crit = SupervisedLoss(palette.num_classes, cw, palette.ignore_index,
                          cfg["loss"]["ce_weight"], cfg["loss"]["dice_weight"]).to(device)
    opt = torch.optim.AdamW(param_groups(model, t["lr"], t["head_lr_mult"], t["weight_decay"]),
                            lr=t["lr"], betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")

    total = int(args.max_steps or t["iterations"])
    n_samples = total * t["batch_size"] * t["grad_accum"] + t["batch_size"]
    ds = engine.build_labeled_dataset(cfg, palette, args.synthetic, n_samples)
    loader = engine.make_loader(ds, t["batch_size"], True, 0 if args.synthetic else t["num_workers"], cfg["seed"])
    val_ds = None if args.no_val else engine.build_eval_dataset(
        cfg, palette, "val", args.synthetic, cfg["eval"].get("val_max_images"))

    step, best = 0, -1.0
    es = EarlyStopping(t.get("early_stopping"), total)
    if args.resume and (out / "latest.pt").is_file():
        st = load_checkpoint(out / "latest.pt")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        scaler.load_state_dict(st["scaler"])
        step, best = st["step"], st["best_metric"]
        es.load_state_dict(st.get("early_stop"))
        restore_rng(st)
        print(f"Resumed from step {step} (best val FG mIoU {best:.4f})")
    save_json(out / "config_resolved.json", {**cfg, "class_weights": cw})
    save_json(out / f"run_info_step{step:06d}.json", run_info(cfg, sys.argv))
    log = JsonlLogger(out / "train_log.jsonl")
    print(es.describe())
    if step < total and es.should_stop(step):
        print(f"[teacher] early-stopping criterion already met at step {step} (last significant improvement "
              f"at step {es.ref_step}); nothing to do.")
        total = step
    guard = NonFiniteGuard(t.get("max_nonfinite_skips", 0))
    arch = "DINOv3" if cfg["model"].get("arch") == "dinov3" else "SegFormer"
    print(f"Teacher {arch}-{cfg['model']['variant'].upper()} | {total} steps | crop {t['crop_size']} | "
          f"batch {t['batch_size']}x{t['grad_accum']} | class weights {cw}")

    def ckpt(path, val=None):
        save_checkpoint(path, model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                        step=step, best_metric=best, early_stop=es.state_dict(), config=cfg, val=val, stage="teacher",
                        variant=cfg["model"]["variant"], num_classes=palette.num_classes,
                        class_names=palette.class_names, synthetic=args.synthetic)

    model.train()
    it = cycle(loader)
    t0, run = time.time(), {}
    while step < total:
        set_lr(opt, lr_factor(step, total, t["warmup_iters"], t["poly_power"]))
        opt.zero_grad(set_to_none=True)
        ok, acc = True, {}
        try:
            for _ in range(t["grad_accum"]):
                b = next(it)
                x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
                with torch.autocast("cuda", enabled=t["amp"] and device.type == "cuda", dtype=torch.float16):
                    logits = model(x)
                losses = crit(logits, y)
                if not guard.check(losses["total"], step, {k: float(v) for k, v in losses.items()}):
                    ok = False
                    break
                scaler.scale(losses["total"] / t["grad_accum"]).backward()
                for k, v in losses.items():
                    acc[k] = acc.get(k, 0.0) + float(v) / t["grad_accum"]
        except torch.cuda.OutOfMemoryError:
            raise SystemExit(f"CUDA out of memory at crop {t['crop_size']} / batch {t['batch_size']}. "
                             "Retry with e.g. --set train.batch_size=1 train.grad_accum=8 "
                             "or train.crop_size=384.")
        if not ok:
            opt.zero_grad(set_to_none=True)
            log.log(kind="skip", step=step, reason="non-finite loss", skipped_total=guard.skipped)
            continue
        for k, v in acc.items():
            run[k] = run.get(k, 0.0) + v
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % t["log_interval"] == 0 or step == total:
            n = t["log_interval"] if step % t["log_interval"] == 0 else step % t["log_interval"]
            rec = {k: v / n for k, v in run.items()}
            el = time.time() - t0
            print(f"[teacher] step {step}/{total} loss {rec['total']:.4f} (ce {rec['ce']:.4f} dice {rec['dice']:.4f}) "
                  f"lr {opt.param_groups[0]['lr']:.2e} gnorm {float(gn):.2f} mem {cuda_mem_gb():.1f}GB "
                  f"elapsed {fmt_secs(el)}", flush=True)
            log.log(kind="train", step=step, **rec, lr=opt.param_groups[0]["lr"], grad_norm=float(gn))
            run = {}
        if val_ds is not None and (step % t["val_interval"] == 0 or step == total):
            res = engine.evaluate(model, val_ds, palette, cfg, device, "val",
                                  save_dir=out / "val" / f"step_{step:06d}")
            fg = res["overall"]["fg_miou"] or 0.0
            log.log(kind="val", step=step, val_loss=res["loss"], miou=res["overall"]["miou"], fg_miou=fg,
                    pixel_acc=res["overall"]["pixel_acc"], per_class_iou=res["overall"]["per_class_iou"],
                    per_country_fg_miou={c: r["fg_miou"] for c, r in res["per_country"].items()})
            print(f"[teacher] VAL step {step}: loss {res['loss']:.4f} mIoU {res['overall']['miou']:.4f} "
                  f"FG mIoU {fg:.4f}", flush=True)
            es.update(fg, step)
            if fg > best:
                best = fg
                ckpt(out / "best.pt", val=res["overall"])
                print(f"[teacher] new best FG mIoU {best:.4f} -> {out / 'best.pt'}")
        if step % t["ckpt_interval"] == 0 or step == total:
            ckpt(out / "latest.pt")
        if val_ds is not None and step % t["val_interval"] == 0 and step < total and es.should_stop(step):
            ckpt(out / "latest.pt")
            info = {"stopped_at_step": step, "scheduled_steps": total, "best_val_fg_miou": best,
                    "last_significant_improvement_step": es.ref_step, "patience_steps": es.patience,
                    "min_delta": es.min_delta, "min_steps": es.min_steps}
            log.log(kind="early_stop", step=step, **info)
            save_json(out / "EARLY_STOPPED.json", info)
            print(f"[teacher] EARLY STOP at step {step}: no FG-mIoU gain > {es.min_delta} since step "
                  f"{es.ref_step} (patience {es.patience}); best {best:.4f}", flush=True)
            break
    if val_ds is None and not (out / "best.pt").exists():
        ckpt(out / "best.pt")   # no validation run: best == last (smoke tests only)
    print(f"Done. latest: {out / 'latest.pt'}  best: {out / 'best.pt'} (FG mIoU {best:.4f})")


if __name__ == "__main__":
    main()

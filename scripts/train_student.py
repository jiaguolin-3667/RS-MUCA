"""Stage 2: semi-supervised SegFormer Student (adapted RS-MUCA, see rsmuca/semi.py).

    python scripts/train_student.py --config configs/student.yaml [--resume]

Teacher policy: the Stage-1 B5 checkpoint is loaded once and kept FROZEN (eval mode,
no gradients, no EMA, no updates). The RS-MUCA mean teacher is an EMA copy of the B0
Student. Only the Student is validated and checkpointed for selection (best.pt by
validation foreground mIoU).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsmuca import engine  # noqa: E402
from rsmuca.losses import SupervisedLoss  # noqa: E402
from rsmuca.models import STAGE_CHANNELS, StudentAux, build_model  # noqa: E402
from rsmuca.semi import RSMUCAObjective, make_ema, update_ema  # noqa: E402
from rsmuca.utils import (PROJECT_ROOT, EarlyStopping, JsonlLogger, NonFiniteGuard, cuda_mem_gb, cycle, fmt_secs,  # noqa: E402
                          load_checkpoint, run_info, load_config, lr_factor, output_root, param_groups,
                          resolve_path, restore_rng, save_checkpoint, save_json, set_lr, set_seed,
                          stage_dir)


def load_teacher(cfg, num_classes, device, synthetic: bool):
    tc = cfg["teacher"]
    arch_keys = ("arch", "variant", "pretrained", "out_indices", "pyramid_channels", "decoder_hidden_size")
    teacher = build_model({k: tc[k] for k in arch_keys if k in tc}, num_classes, PROJECT_ROOT)
    ck = resolve_path(tc["checkpoint"], output_root())
    if ck.is_file():
        st = load_checkpoint(ck)
        if st.get("variant") not in (None, tc["variant"]):
            raise ValueError(f"Teacher checkpoint is {st['variant']}, config expects {tc['variant']}")
        if st.get("synthetic") and not synthetic:
            raise RuntimeError(f"{ck} was produced by a SYNTHETIC smoke test; train the real Teacher first.")
        teacher.load_state_dict(st["model"])
        print(f"Loaded frozen Teacher from {ck} (step {st.get('step')}, val FG mIoU {st.get('best_metric')})")
    elif synthetic:
        print(f"SMOKE TEST: no Teacher checkpoint at {ck}; using the ImageNet-initialised B5 as Teacher.")
    else:
        raise FileNotFoundError(f"Teacher checkpoint not found: {ck}. Run Stage 1 first.")
    return teacher.to(device).eval()


def main():
    args = engine.common_args(__doc__, "configs/student.yaml").parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]
    set_seed(cfg["seed"])
    palette = engine.load_palette(cfg)
    if not args.synthetic:
        engine.assert_real_data_ready(cfg, palette, "Student training")
        if not cfg["model"].get("pretrained"):
            raise SystemExit("model.pretrained is empty: real training never starts from a random encoder")
    out = stage_dir(cfg)
    if args.synthetic:
        t_dir = Path(cfg["teacher"]["checkpoint"]).parent       # e.g. teacher/ or final_teacher/
        cfg["teacher"]["checkpoint"] = str(stage_dir({"paths": {"output_dir": str(t_dir)}}) / "_synthetic_smoke" / "best.pt")
        out = out / "_synthetic_smoke"
        out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k = palette.num_classes

    student = build_model(cfg["model"], k, PROJECT_ROOT).to(device)
    teacher = load_teacher(cfg, k, device, args.synthetic)
    aux = StudentAux(student.channels, teacher.channels, cfg["semi"]["ctsa_heads"],
                     tuple(cfg["semi"]["ctsa_stages"]), cfg["semi"].get("ctsa_out_ln", False)).to(device)
    ema = make_ema(student) if cfg["semi"]["use_ema"] else None
    cw = None if args.synthetic else engine.class_weights(cfg, palette)
    sup = SupervisedLoss(k, cw, palette.ignore_index, cfg["loss"]["ce_weight"], cfg["loss"]["dice_weight"]).to(device)
    total = int(args.max_steps or t["iterations"])
    objective = RSMUCAObjective(student, teacher, aux, sup, cfg, total, ema)

    opt = torch.optim.AdamW(param_groups(student, t["lr"], t["head_lr_mult"], t["weight_decay"], [aux]),
                            lr=t["lr"], betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")
    nl = total * t["batch_size"] * t["grad_accum"] + t["batch_size"]
    nu = total * t["batch_size_unlabeled"] * t["grad_accum"] + t["batch_size_unlabeled"]
    nw = 0 if args.synthetic else t["num_workers"]
    lab = engine.make_loader(engine.build_labeled_dataset(cfg, palette, args.synthetic, nl),
                             t["batch_size"], True, nw // 2 + nw % 2, cfg["seed"])
    unl = engine.make_loader(engine.build_unlabeled_dataset(cfg, args.synthetic, nu, k),
                             t["batch_size_unlabeled"], True, nw // 2, cfg["seed"] + 1)
    val_ds = None if args.no_val else engine.build_eval_dataset(
        cfg, palette, "val", args.synthetic, cfg["eval"].get("val_max_images"))

    step, best = 0, -1.0
    es = EarlyStopping(t.get("early_stopping"), total)
    if args.resume and (out / "latest.pt").is_file():
        st = load_checkpoint(out / "latest.pt")
        student.load_state_dict(st["model"])
        aux.load_state_dict(st["aux"])
        if ema is not None and st.get("ema") is not None:
            ema.load_state_dict(st["ema"])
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
        print(f"[student] early-stopping criterion already met at step {step} (last significant improvement "
              f"at step {es.ref_step}); nothing to do.")
        total = step
    guard = NonFiniteGuard(t.get("max_nonfinite_skips", 0))
    t_arch = "DINOv3" if cfg["teacher"].get("arch") == "dinov3" else "SegFormer"
    print(f"Student SegFormer-{cfg['model']['variant'].upper()} <- frozen Teacher {t_arch}-"
          f"{cfg['teacher']['variant'].upper()} | {total} steps | crop {t['crop_size']} | "
          f"batch L{t['batch_size']}+U{t['batch_size_unlabeled']} x{t['grad_accum']} | EMA {ema is not None}")

    def ckpt(path, val=None):
        save_checkpoint(path, model=student.state_dict(), aux=aux.state_dict(),
                        ema=ema.state_dict() if ema is not None else None, optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=step, best_metric=best, early_stop=es.state_dict(), config=cfg, val=val,
                        stage="student", variant=cfg["model"]["variant"], num_classes=k,
                        class_names=palette.class_names, synthetic=args.synthetic)

    student.train()
    aux.train()
    it_l, it_u = cycle(lab), cycle(unl)
    t0, run, n_run = time.time(), {}, 0
    while step < total:
        set_lr(opt, lr_factor(step, total, t["warmup_iters"], t["poly_power"]))
        opt.zero_grad(set_to_none=True)
        ok, acc = True, {}
        try:
            for _ in range(t["grad_accum"]):
                bl, bu = next(it_l), next(it_u)
                xl = bl["image"].to(device, non_blocking=True)
                yl = bl["mask"].to(device, non_blocking=True)
                xu = bu["image"].to(device, non_blocking=True)
                res = objective(xl, yl, xu, step)
                L = res["losses"]
                if not guard.check(L["total"], step, {k_: float(v) for k_, v in L.items()}):
                    ok = False
                    break
                scaler.scale(L["total"] / t["grad_accum"]).backward()
                for k_, v in L.items():
                    acc[k_] = acc.get(k_, 0.0) + float(v) / t["grad_accum"]
                for k_, v in res["stats"].items():
                    if isinstance(v, (int, float)) and v is not None:
                        acc["s_" + k_] = acc.get("s_" + k_, 0.0) + float(v) / t["grad_accum"]
        except torch.cuda.OutOfMemoryError:
            raise SystemExit(f"CUDA out of memory (crop {t['crop_size']}, batch L{t['batch_size']}+"
                             f"U{t['batch_size_unlabeled']}). Retry with e.g. --set train.batch_size=2 "
                             "train.batch_size_unlabeled=2 train.grad_accum=4")
        if not ok:
            opt.zero_grad(set_to_none=True)
            log.log(kind="skip", step=step, reason="non-finite loss", skipped_total=guard.skipped)
            continue
        for k_, v in acc.items():
            run[k_] = run.get(k_, 0.0) + v
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(aux.parameters()), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            update_ema(ema, student, cfg["semi"]["ema_decay"], step)
        step += 1
        n_run += 1

        if step % t["log_interval"] == 0 or step == total:
            rec = {k_: v / n_run for k_, v in run.items()}
            print(f"[student] step {step}/{total} loss {rec['total']:.4f} | sup {rec['sup']:.3f} "
                  f"pseudo {rec['pseudo']:.3f} kd {rec['kd']:.3f} feat {rec['feat']:.3f} "
                  f"cons {rec['cons']:.4f} msuc {rec['msuc']:.4f} ctsa {rec['ctsa']:.3f} | "
                  f"λ {rec['s_lambda_cons']:.3f} conf {rec['s_pseudo_conf_frac']:.2f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} mem {cuda_mem_gb():.1f}GB {fmt_secs(time.time() - t0)}",
                  flush=True)
            log.log(kind="train", step=step, **rec, lr=opt.param_groups[0]["lr"], grad_norm=float(gn))
            run, n_run = {}, 0
        if val_ds is not None and (step % t["val_interval"] == 0 or step == total):
            res = engine.evaluate(student, val_ds, palette, cfg, device, "val",
                                  save_dir=out / "val" / f"step_{step:06d}")
            fg = res["overall"]["fg_miou"] or 0.0
            log.log(kind="val", step=step, val_loss=res["loss"], miou=res["overall"]["miou"], fg_miou=fg,
                    pixel_acc=res["overall"]["pixel_acc"], per_class_iou=res["overall"]["per_class_iou"],
                    per_country_fg_miou={c: r["fg_miou"] for c, r in res["per_country"].items()})
            print(f"[student] VAL step {step}: loss {res['loss']:.4f} mIoU {res['overall']['miou']:.4f} "
                  f"FG mIoU {fg:.4f}", flush=True)
            es.update(fg, step)
            if fg > best:
                best = fg
                ckpt(out / "best.pt", val=res["overall"])
                print(f"[student] new best FG mIoU {best:.4f} -> {out / 'best.pt'}")
        if step % t["ckpt_interval"] == 0 or step == total:
            ckpt(out / "latest.pt")
        if val_ds is not None and step % t["val_interval"] == 0 and step < total and es.should_stop(step):
            ckpt(out / "latest.pt")
            info = {"stopped_at_step": step, "scheduled_steps": total, "best_val_fg_miou": best,
                    "last_significant_improvement_step": es.ref_step, "patience_steps": es.patience,
                    "min_delta": es.min_delta, "min_steps": es.min_steps}
            log.log(kind="early_stop", step=step, **info)
            save_json(out / "EARLY_STOPPED.json", info)
            print(f"[student] EARLY STOP at step {step}: no FG-mIoU gain > {es.min_delta} since step "
                  f"{es.ref_step} (patience {es.patience}); best {best:.4f}", flush=True)
            break
    if val_ds is None and not (out / "best.pt").exists():
        ckpt(out / "best.pt")
    print(f"Done. latest: {out / 'latest.pt'}  best: {out / 'best.pt'} (FG mIoU {best:.4f})")


if __name__ == "__main__":
    main()

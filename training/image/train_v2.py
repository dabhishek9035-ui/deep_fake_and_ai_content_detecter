"""Train and calibrate a Verity Schema-3 dual-view forensic detector. Run as python -m training.image.train_v2."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

from filelock import FileLock
import numpy as np
import pandas as pd
import PIL
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_curve
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from detector.vision import ENCODERS, PREPROCESS_V3, ForensicNet, ForensicVisionDetector
from training.common import fingerprint, save_atomic, seed_all, source_metrics
from training.image import hybrid, paired
from training.image.v2_data import EVAL_VIEWS, ForensicDataset, audit, encoder_hash, open_rgb, weights


PILOT = Path("/content/drive/MyDrive/deepfake/runs/convnext-pilot-01")


def metrics(rows, logits):
    stats = source_metrics(rows, logits)
    y = rows.label.to_numpy()
    prob = expit(logits)
    fpr, tpr, _ = roc_curve(y, logits)
    stats.pop("objective")
    stats.update(
        average_precision=float(average_precision_score(y, logits)),
        brier=float(np.mean((prob - y) ** 2)),
        balanced_accuracy_at_50=float(((prob[y == 0] < 0.5).mean() + (prob[y == 1] >= 0.5).mean()) / 2),
        balanced_coverage=float(
            ((np.abs(prob[y == 0] - 0.5) > 0.2).mean() + (np.abs(prob[y == 1] - 0.5) > 0.2).mean()) / 2
        ),
        mean_pair_auc=float(np.mean(list(stats["pairs"].values()))),
        recall_at_1pct_fpr=float(tpr[fpr <= 0.01].max()),
    )
    policies = {}
    for low, high in ((0.30, 0.70), (0.40, 0.60), (0.45, 0.55)):
        flag, clear = prob > high, prob < low
        policies[f"{low:.2f}-{high:.2f}"] = dict(
            coverage=float(np.mean(flag | clear)),
            false_flag_rate=float(flag[y == 0].mean()),
            false_clear_rate=float(clear[y == 1].mean()),
            review=int((~(flag | clear)).sum()),
        )
    stats["review_policies"] = policies
    return stats


VAL_VIEWS = ("original", "jpeg50")


def validate(rows, logits, view_names=EVAL_VIEWS):
    views = {}
    view_scores = []
    for view, z in zip(view_names, logits):
        m = metrics(rows, z)
        views[view] = {key: m[key] for key in ("worst_auc", "mean_pair_auc", "auroc", "balanced_accuracy_at_50", "nll")}
        view_scores.append(0.50 * m["mean_pair_auc"] + 0.35 * m["worst_auc"] + 0.15 * m["balanced_accuracy_at_50"])
    return float(min(view_scores)), views


def fit_calibration_v3(rows, logits):
    """Regularized source-balanced Platt calibration across all evaluation views."""
    y = rows.label.to_numpy()
    counts = rows.groupby(["label", "source"]).path.transform("count")
    sources = rows.groupby("label").source.transform("nunique")
    w = (0.5 / (counts * sources)).to_numpy()

    def raw_nll(params):
        scale, offset = params
        total = 0.0
        for view_z in logits:
            z = view_z * scale + offset
            total += float((np.logaddexp(0.0, z) - y * z) @ w)
        return total / len(logits)

    def objective(params):
        scale, _ = params
        return raw_nll(params) + 0.015 * (math.log(max(float(scale), 1e-6)) ** 2)

    fit = minimize(objective, [1.0, 0.0], method="L-BFGS-B", bounds=[(0.35, 3.0), (-6.0, 6.0)])
    if not np.isfinite(fit.fun):
        raise RuntimeError(f"Calibration failed: {fit.message}")
    scale, offset = map(float, fit.x)
    before = raw_nll([1.0, 0.0])
    if objective([scale, offset]) > objective([1.0, 0.0]):
        scale, offset = 1.0, 0.0
    return dict(
        temperature=1.0 / scale,
        offset=offset,
        nll_before=before,
        nll_after=raw_nll([scale, offset]),
    )


def _tracked_keys(net, unfreeze_from):
    prefix = tuple(f"encoder.blocks.{i}." for i in range(unfreeze_from, len(net.encoder.blocks)))
    extra = ("encoder.norm.", "encoder.fc_norm.")
    return [
        k for k in net.state_dict()
        if not k.startswith("encoder.") or k.startswith(prefix) or k.startswith(extra)
    ]


def _extract_state(net, keys):
    sd = net.state_dict()
    return {k: sd[k].detach().cpu().clone() for k in keys}


def _swap_in_state(net, replacement):
    sd = net.state_dict()
    backup = {k: sd[k].detach().clone() for k in replacement}
    for k, val in replacement.items():
        sd[k].copy_(val.to(sd[k].device, dtype=sd[k].dtype))
    return backup


@torch.inference_mode()
def score_views(net, data_root, rows, key, batch_size, workers, device, view_names=EVAL_VIEWS):
    net.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    per_view = []
    for view in view_names:
        ds = ForensicDataset(data_root, rows, key, training=False, view=view)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                            pin_memory=device.type == "cuda")
        parts = []
        for xg_n, xn_n, xg_r, xn_r, _ in loader:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                z = net(
                    xg_n.to(device, non_blocking=True),
                    xn_n.to(device, non_blocking=True),
                    xg_r.to(device, non_blocking=True),
                    xn_r.to(device, non_blocking=True),
                )
            parts.append(z.float().cpu())
        logits = torch.cat(parts).double().numpy()
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite validation/test logits on view {view}")
        per_view.append(logits)
    return np.stack(per_view, axis=0)


def _build_joint_optimizer(net, tail_params, head_params, total_epochs):
    opt = torch.optim.AdamW([
        {"params": tail_params, "lr": 3e-5},
        {"params": head_params, "lr": 2.5e-4},
    ], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, total_epochs - 1), eta_min=3e-6
    )
    return opt, sched


def _set_epoch_train_mode(net, unfreeze_from, fine_tune):
    net.encoder.eval()
    if fine_tune:
        for block in net.encoder.blocks[unfreeze_from:]:
            block.train()
        for attr in ("norm", "fc_norm"):
            mod = getattr(net.encoder, attr, None)
            if mod is not None:
                mod.train()
    for mod in net.head_modules():
        mod.train()


def train_forensic(args, rows, key, net, device):
    train_df, val_df = rows["train"], rows["val"]
    ckpt_path = args.output / f"{key}-checkpoint.pt"
    unfreeze_from = len(net.encoder.blocks) - max(1, len(net.encoder.blocks) // 3)
    tail_params = [p for b in net.encoder.blocks[unfreeze_from:] for p in b.parameters()]
    for attr in ("norm", "fc_norm"):
        mod = getattr(net.encoder, attr, None)
        if mod is not None:
            tail_params.extend(mod.parameters())
    head_params = [p for m in net.head_modules() for p in m.parameters()]
    tracked_keys = _tracked_keys(net, unfreeze_from)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    history = []
    best = None
    ema_state = {k: net.state_dict()[k].detach().float().cpu().clone() for k in tracked_keys}

    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        history = saved["history"]
        best = saved["best"]
        ema_state = saved["ema"]
        _swap_in_state(net, saved["current"])
        if "scaler" in saved and saved["scaler"] is not None:
            scaler.load_state_dict(saved["scaler"])

    completed = len(history)
    if completed == 0:
        net.encoder.requires_grad_(False)
        opt = torch.optim.AdamW(head_params, lr=6e-4, weight_decay=0.03)
        sched = None
    else:
        for p in tail_params:
            p.requires_grad_(True)
        opt, sched = _build_joint_optimizer(net, tail_params, head_params, args.epochs)
        if completed >= 2 and "optimizer" in saved and saved.get("stage") == "joint":
            opt.load_state_dict(saved["optimizer"])
            sched.load_state_dict(saved["scheduler"])

    train_weights = weights(train_df).double()
    samples_per_epoch = min(len(train_df), 12_000)
    train_ds = ForensicDataset(args.data, train_df, key, training=True)

    for epoch in range(completed + 1, args.epochs + 1):
        if best and epoch - best["epoch"] > args.patience:
            print(f"{key}: early stop after {args.patience} epochs without improvement.", flush=True)
            break

        if epoch == 2 and completed < 2:
            for p in tail_params:
                p.requires_grad_(True)
            opt, sched = _build_joint_optimizer(net, tail_params, head_params, args.epochs)

        seed_all(args.seed + epoch)
        gen = torch.Generator().manual_seed(args.seed + epoch)
        sampler = WeightedRandomSampler(
            train_weights.tolist(), num_samples=samples_per_epoch, replacement=True, generator=gen
        )
        loader = DataLoader(
            train_ds, batch_size=args.batch, sampler=sampler,
            num_workers=args.workers, pin_memory=device.type == "cuda",
        )

        _set_epoch_train_mode(net, unfreeze_from, fine_tune=(epoch >= 2))
        running = 0.0
        seen = 0
        ema_gpu = {k: v.to(device) for k, v in ema_state.items()}
        decay = 0.992
        t0 = time.monotonic()
        total_steps = len(loader)

        for step, (xg_n, xn_n, xg_r, xn_r, y) in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            target = (y.to(device).float() * 0.96 + 0.02)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logit, aux_g, aux_n, aux_f = net(
                    xg_n.to(device, non_blocking=True),
                    xn_n.to(device, non_blocking=True),
                    xg_r.to(device, non_blocking=True),
                    xn_r.to(device, non_blocking=True),
                    return_aux=True,
                )
                loss = (
                    nn.functional.binary_cross_entropy_with_logits(logit, target)
                    + 0.15 * nn.functional.binary_cross_entropy_with_logits(aux_g, target)
                    + 0.15 * nn.functional.binary_cross_entropy_with_logits(aux_n, target)
                    + 0.05 * nn.functional.binary_cross_entropy_with_logits(aux_f, target)
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            with torch.no_grad():
                sd = net.state_dict()
                for k, buf in ema_gpu.items():
                    if buf.is_floating_point():
                        buf.lerp_(sd[k].detach().float(), 1.0 - decay)

            running += float(loss.item()) * len(y)
            seen += len(y)
            if step % 100 == 0 or step == total_steps:
                print(
                    f"[{key} ep {epoch}/{args.epochs}] step {step}/{total_steps} "
                    f"| loss {running / max(1, seen):.4f} | {time.monotonic() - t0:.1f}s",
                    flush=True,
                )

        if sched is not None and epoch >= 2:
            sched.step()

        ema_state = {k: v.detach().cpu() for k, v in ema_gpu.items()}
        del ema_gpu

        backup = _swap_in_state(net, ema_state)
        val_logits = score_views(net, args.data, val_df, key, args.batch, args.workers, device, view_names=VAL_VIEWS)
        score, views = validate(val_df, val_logits, view_names=VAL_VIEWS)
        _swap_in_state(net, backup)

        current_state = _extract_state(net, tracked_keys)
        history.append(dict(epoch=epoch, loss=running / max(1, seen), score=score, views=views))
        if best is None or score > best["score"]:
            best = dict(epoch=epoch, score=score, state={k: v.clone() for k, v in ema_state.items()})

        save_atomic(ckpt_path, dict(
            stage="joint" if epoch >= 2 else "warmup",
            history=history,
            best=best,
            current=current_state,
            ema=ema_state,
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict() if sched is not None else None,
            scaler=scaler.state_dict() if scaler.is_enabled() else None,
        ))
        print(
            f"{key} epoch {epoch}/{args.epochs} | loss {running / max(1, seen):.4f} "
            f"| val score {score:.4f} (best {best['score']:.4f} @ ep {best['epoch']})",
            flush=True,
        )

    return dict(encoder=key, head="forensic_v3", score=best["score"], epoch=best["epoch"], history=history)


def read_pt(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def score_report(rows, logits, temperature, offset):
    result = {}
    for name, raw in zip(EVAL_VIEWS, logits):
        calibrated = raw / temperature + offset
        result[name] = dict(raw=metrics(rows, raw), calibrated=metrics(rows, calibrated))
        item = result[name]["calibrated"]
        print(
            f"  {name:8s} AUROC {item['auroc']:.3f}, worst {item['worst_auc']:.3f}, "
            f"balAcc {item['balanced_accuracy_at_50']:.1%}, cov {item['coverage']:.1%}, "
            f"real_flagged {item['real_flagged']}/{item['n_real']}, "
            f"fake_cleared {item['fake_cleared']}/{item['n_fake']}",
            flush=True,
        )
    return result


@torch.inference_mode()
def evaluate_baselines(args, rows, device):
    """Reproduce the shipped schema-1 decisions on the same files, views and cutoffs."""
    from detector.model import Detector
    from training.image.v2_data import apply_eval_view

    legacy = [Detector(path) for path in args.baselines]
    for detector in legacy:
        detector.model.to(device)
    per_batch = []
    for start in range(0, len(rows), args.batch):
        inputs = []
        for path in rows.path.iloc[start:start + args.batch]:
            rgb = open_rgb(args.data / path)
            for view in EVAL_VIEWS:
                image = apply_eval_view(rgb, view)
                inputs.append(legacy[0].prep(legacy[0].crop(image)))
        values = []
        for batch in torch.stack(inputs).split(args.batch):
            batch = batch.to(device)
            values.append(torch.cat([d.model(batch) / d.temperature for d in legacy], dim=1).cpu())
        per_batch.append(torch.cat(values).view(-1, len(EVAL_VIEWS), len(legacy)))
    logits = torch.cat(per_batch).double().numpy()
    result = dict(files=[path.name for path in args.baselines], views={})
    y = rows.label.to_numpy()
    for i, view in enumerate(EVAL_VIEWS):
        z = logits[:, i]
        p = expit(z)
        clear, flag = (p < 0.30).all(1), (p > 0.70).all(1)
        result["views"][view] = dict(
            individual=[metrics(rows, values) for values in z.T],
            consensus=dict(
                coverage=float((clear | flag).mean()),
                real_flagged=int(flag[y == 0].sum()),
                fake_cleared=int(clear[y == 1].sum()),
                review=int((~(flag | clear)).sum()),
            ),
        )
    return result


def finalize(args, rows, winner, report, net, device):
    out, key = args.output, winner["encoder"]
    best_state = read_pt(out / f"{key}-checkpoint.pt")["best"]["state"]
    _swap_in_state(net, best_state)

    cal_z = score_views(net, args.data, rows["cal"], key, args.batch, args.workers, device)
    fit = fit_calibration_v3(rows["cal"], cal_z)
    report["calibration"] = fit
    temp, offset = fit["temperature"], fit["offset"]
    print(f"Calibration T={temp:.4f}, offset={offset:+.4f}, nll {fit['nll_before']:.4f} -> {fit['nll_after']:.4f}",
          flush=True)

    val_z = score_views(net, args.data, rows["val"], key, args.batch, args.workers, device)
    print("Validation metrics (calibrated):", flush=True)
    report["validation"] = score_report(rows["val"], val_z, temp, offset)

    net_cpu = net.cpu()
    full_state = net_cpu.state_dict()
    encoder_state = {
        k[len("encoder."):]: (v.half() if v.is_floating_point() else v).clone()
        for k, v in full_state.items()
        if k.startswith("encoder.")
    }
    head_state = {
        k: (v.float() if v.is_floating_point() else v).clone()
        for k, v in full_state.items()
        if not k.startswith("encoder.")
    }
    bundle = dict(
        schema=3,
        encoder=key,
        preprocess=PREPROCESS_V3,
        positive_class="ai_or_manipulated",
        selected_epoch=int(winner["epoch"]),
        data_id=report["setup"]["data_id"],
        temperature=float(temp),
        offset=float(offset),
        encoder_state=encoder_state,
        head_state=head_state,
    )
    candidate = out / "candidate.pt"
    save_atomic(candidate, bundle)

    reloaded = ForensicVisionDetector(read_pt(candidate))
    for label in (0, 1):
        i = int(np.flatnonzero(rows["val"].label.to_numpy() == label)[0])
        image = open_rgb(args.data / rows["val"].iloc[i].path)
        _, actual = reloaded.predict(image)
        expected = float(expit(val_z[0, i] / temp + offset))
        np.testing.assert_allclose(actual, expected, atol=0.005, rtol=0)
    del reloaded
    os.replace(candidate, out / "detector.pt")
    save_atomic(out / "report.json", report)
    print("Verified CPU export:", out / "detector.pt", flush=True)

    if args.evaluate:
        net.to(device)
        test_z = score_views(net, args.data, rows["test"], key, args.batch, args.workers, device)
        print("Locked test predictions:", flush=True)
        report["test"] = score_report(rows["test"], test_z, temp, offset)
        unseen_set = hybrid.UNSEEN_TEST if args.hybrid else (paired.UNSEEN if args.paired else set())
        if unseen_set:
            subset = (rows["test"].label == 0) | rows["test"].source.isin(unseen_set)
            if subset.any() and rows["test"].loc[subset, "label"].nunique() == 2:
                print("Strictly unseen generators vs held-out test photos:", flush=True)
                report["unseen"] = score_report(
                    rows["test"][subset].reset_index(drop=True),
                    test_z[:, subset.to_numpy()],
                    temp,
                    offset,
                )
        predictions = rows["test"].copy()
        for view, z in zip(EVAL_VIEWS, test_z):
            predictions[view] = expit(z / temp + offset)
        predictions.to_csv(out / "test_predictions.csv", index=False)
        save_atomic(out / "report.json", report)
        if args.baselines:
            net.cpu()
            report["baselines"] = evaluate_baselines(args, rows["test"], device)
            save_atomic(out / "report.json", report)


def run(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.output
    if not (out / "setup.json").exists() and any(p.name != "run.lock" for p in out.iterdir()):
        raise ValueError("Use a new output directory. Existing checkpoints will not be overwritten.")

    verified_meta = None
    if args.hybrid:
        mode = "hybrid"
        table, verified_meta = hybrid.stage(
            args.data,
            paired_scenes=args.paired_scenes,
            wild_real=args.wild_real,
            wild_fake=args.wild_fake,
            workers=max(4, args.workers),
        )
    elif args.paired:
        mode = "paired"
        table = paired.stage(args.data)
    else:
        mode = "manifest"
        path = args.manifest or PILOT / "cross-source/manifest.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Specify --manifest, --paired, or --hybrid.")
        table = pd.read_csv(path, dtype={"group": str, "sha256": str}, keep_default_na=False)

    table, inventory = audit(table, args.data, mode=mode, verified_meta=verified_meta)
    manifest = table.to_csv(index=False, lineterminator="\n")
    setup = dict(
        version=3,
        mode=mode,
        data_id=fingerprint(manifest),
        preprocess=PREPROCESS_V3,
        seed=args.seed,
        torch=str(torch.__version__),
        timm=timm.__version__,
        pillow=PIL.__version__,
        encoders=args.encoders,
        patience=args.patience,
        epochs=args.epochs,
        batch=args.batch,
        device=device.type,
    )
    config = out / "setup.json"
    if config.exists() and json.loads(config.read_text()) != setup:
        raise ValueError("Training inputs changed. Use a different --output.")
    save_atomic(config, setup)
    (out / "manifest.csv").write_text(manifest, encoding="utf-8")
    inventory.to_csv(out / "inventory.csv", index=False)
    if args.audit_only:
        return

    rows = {split: part.reset_index(drop=True) for split, part in table.groupby("split")}
    report = dict(setup=setup, candidates=[], weights={})
    print("Device:", device, flush=True)
    net = None
    for key in args.encoders:
        net = ForensicNet(key, pretrained=True).to(device)
        digest = encoder_hash(net.encoder)
        report["weights"][key] = digest
        candidate = train_forensic(args, rows, key, net, device)
        report["candidates"].append(candidate)
        save_atomic(out / "validation.json", report)
        if key != args.encoders[-1]:
            del net
            net = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    top = max(item["score"] for item in report["candidates"])
    winner = next(item for item in report["candidates"] if item["score"] >= top - 0.005)
    report["winner"] = {k: v for k, v in winner.items() if k != "history"}
    print("Selected on validation:", report["winner"], flush=True)
    key = winner["encoder"]
    if key != args.encoders[-1] or net is None:
        del net
        net = ForensicNet(key, pretrained=True).to(device)
        if encoder_hash(net.encoder) != report["weights"][key]:
            raise ValueError("Pretrained encoder changed during the run")
    finalize(args, rows, winner, report, net, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--hybrid", action="store_true", help="Stage Paired-v2 + WildFake-Sample hybrid corpus")
    source.add_argument("--paired", action="store_true", help="Download paired noncommercial research data")
    source.add_argument("--manifest", type=Path, help="Source-disjoint pilot or cross-source CSV")
    parser.add_argument("--data", type=Path, default=Path("/content/images"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=["siglip2-b"])
    parser.add_argument("--heads", nargs="+", help="Deprecated compatibility option (ignored in Schema 3)")
    parser.add_argument("--paired-scenes", type=int, default=2400)
    parser.add_argument("--wild-real", type=int, default=700)
    parser.add_argument("--wild-fake", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch", type=int, default=24, help="Batch size for training and evaluation")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--evaluate", action="store_true", help="Score the locked winner on the test set")
    parser.add_argument("--baselines", nargs=2, type=Path, metavar=("A", "B"),
                        help="With --evaluate, compare two old ConvNeXt exports and their consensus")
    parser.add_argument("--audit-only", action="store_true", help="Check data and exit before model loading")
    args = parser.parse_args()
    if args.baselines and (not args.evaluate or not all(p.is_file() for p in args.baselines)):
        parser.error("--baselines requires --evaluate and two existing schema-1 .pt files")
    if min(args.batch, args.patience, args.epochs) < 1 or args.workers < 0:
        parser.error("Expected positive batch, patience and epochs, and nonnegative workers")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()

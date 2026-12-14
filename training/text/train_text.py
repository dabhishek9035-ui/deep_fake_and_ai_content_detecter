"""Train, calibrate, and export Verity offline DeBERTa-v3 + stylometric text detector."""
import argparse
import json
import math
import os
from pathlib import Path
import time

from filelock import FileLock
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import transformers

from detector.text_model import (
    TEXT_BACKBONE,
    TEXT_PREPROCESS,
    TextDetector,
    TextForensicNet,
    pack_tokenizer_files,
)
from training.common import fingerprint, save_atomic, seed_all, source_metrics
from training.text import datasets as text_datasets
from training.text.data import (
    TEXT_EVAL_VIEWS,
    TextChunkDataset,
    compute_style_stats,
    make_collate_fn,
    text_weights,
)


VAL_VIEWS = ("clean", "pdf_wrap")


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
    return stats


def validate(rows, logits, view_names=VAL_VIEWS):
    views = {}
    view_scores = []
    for view, z in zip(view_names, logits):
        m = metrics(rows, z)
        views[view] = {k: m[k] for k in ("worst_auc", "mean_pair_auc", "auroc", "balanced_accuracy_at_50", "nll")}
        view_scores.append(0.50 * m["mean_pair_auc"] + 0.35 * m["worst_auc"] + 0.15 * m["balanced_accuracy_at_50"])
    return float(min(view_scores)), views


def fit_calibration_text(rows, logits):
    y = rows.label.to_numpy()
    counts = rows.groupby(["label", "source"])["text"].transform("count")
    sources = rows.groupby("label")["source"].transform("nunique")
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


def _encoder_layers(net):
    return getattr(getattr(net.encoder, "encoder", None), "layer", None)


def _tracked_keys(net, unfreeze_from):
    layers = _encoder_layers(net)
    if layers is None:
        return list(net.state_dict().keys())
    prefixes = tuple(f"encoder.encoder.layer.{i}." for i in range(unfreeze_from, len(layers)))
    extra = ("encoder.encoder.rel_embeddings.", "encoder.encoder.LayerNorm.")
    return [
        k for k in net.state_dict()
        if not k.startswith("encoder.") or k.startswith(prefixes) or k.startswith(extra)
    ]


def _swap_in_state(net, replacement):
    sd = net.state_dict()
    backup = {k: sd[k].detach().clone() for k in replacement}
    for k, val in replacement.items():
        sd[k].copy_(val.to(sd[k].device, dtype=sd[k].dtype))
    return backup


@torch.inference_mode()
def score_views(net, tokenizer, rows, style_center, style_scale, batch_size, workers, max_length, device, view_names):
    net.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    collate = make_collate_fn(tokenizer, max_length=max_length)
    per_view = []
    for view in view_names:
        ds = TextChunkDataset(rows, style_center, style_scale, training=False, view=view)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=workers,
            pin_memory=device.type == "cuda", collate_fn=collate,
        )
        parts = []
        for input_ids, attention_mask, styles, _ in loader:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                z = net(
                    input_ids.to(device, non_blocking=True),
                    attention_mask.to(device, non_blocking=True),
                    styles.to(device, non_blocking=True),
                )
            parts.append(z.float().cpu())
        logits = torch.cat(parts).double().numpy()
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite text logits on view {view}")
        per_view.append(logits)
    return np.stack(per_view, axis=0)


def _configure_stage(net, epoch, total_epochs, steps_per_epoch):
    layers = _encoder_layers(net)
    net.encoder.requires_grad_(False)
    head_params = [p for m in net.head_modules() for p in m.parameters()]
    tail_params = []
    if layers is not None:
        n_layers = len(layers)
        unfreeze_from = (n_layers // 2) if epoch == 1 else max(0, n_layers // 3)
        for layer in layers[unfreeze_from:]:
            for p in layer.parameters():
                p.requires_grad_(True)
                tail_params.append(p)
        for attr in ("rel_embeddings", "LayerNorm"):
            mod = getattr(net.encoder.encoder, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    tail_params.append(p)
    else:
        unfreeze_from = 0
        net.encoder.requires_grad_(True)
        tail_params = list(net.encoder.parameters())

    head_lr = 3e-4 if epoch == 1 else 1.5e-4
    opt = torch.optim.AdamW([
        {"params": tail_params, "lr": 1.5e-5},
        {"params": head_params, "lr": head_lr},
    ], weight_decay=0.02)

    total_steps = max(1, steps_per_epoch)
    warmup = max(1, int(0.10 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return max(0.10, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched, unfreeze_from


def score_report(rows, logits, temperature, offset):
    result = {}
    for name, raw in zip(TEXT_EVAL_VIEWS, logits):
        calibrated = raw / temperature + offset
        result[name] = dict(raw=metrics(rows, raw), calibrated=metrics(rows, calibrated))
        item = result[name]["calibrated"]
        print(
            f"  {name:14s} AUROC {item['auroc']:.3f}, worst {item['worst_auc']:.3f}, "
            f"balAcc {item['balanced_accuracy_at_50']:.1%}, cov {item['coverage']:.1%}, "
            f"human_flagged {item['real_flagged']}/{item['n_real']}, "
            f"ai_cleared {item['fake_cleared']}/{item['n_fake']}",
            flush=True,
        )
    return result


def train_and_evaluate(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = args.output

    if args.manifest:
        table = pd.read_csv(args.manifest, keep_default_na=False)
        req = {"text", "label", "source", "group", "split", "sha256"}
        if not req.issubset(table.columns):
            raise ValueError(f"Manifest missing required columns: {sorted(req - set(table.columns))}")
    else:
        table = text_datasets.stage(
            args.data,
            train_samples=args.train_samples,
            val_samples=args.val_samples,
            cal_samples=args.cal_samples,
            test_samples=args.test_samples,
            include_raid=not args.no_raid,
            seed=args.seed,
        )

    rows = {split: part.reset_index(drop=True) for split, part in table.groupby("split")}
    for needed in ("train", "val", "cal", "test"):
        if needed not in rows or rows[needed]["label"].nunique() != 2:
            raise ValueError(f"Split '{needed}' must exist with both human (0) and AI (1) labels")

    manifest_csv = table[["label", "source", "group", "split", "sha256"]].to_csv(index=False, lineterminator="\n")
    setup = dict(
        version=1,
        preprocess=TEXT_PREPROCESS,
        backbone=args.backbone,
        data_id=fingerprint(manifest_csv),
        seed=args.seed,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        transformers=str(transformers.__version__),
        torch=str(torch.__version__),
        device=device.type,
    )
    config_path = out / "setup.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != setup:
        raise ValueError("Text training configuration changed. Choose a fresh --output folder.")
    save_atomic(config_path, setup)
    table[["label", "source", "group", "split", "sha256"]].to_csv(out / "manifest.csv", index=False)

    from transformers import AutoTokenizer

    def _load_tokenizer(name):
        try:
            return AutoTokenizer.from_pretrained(name)
        except Exception:
            return AutoTokenizer.from_pretrained(name, use_fast=False)

    tokenizer = _load_tokenizer(args.backbone)
    net = TextForensicNet(pretrained_name=args.backbone).float().to(device)
    enc_dtype = next(net.encoder.parameters()).dtype
    assert enc_dtype == torch.float32, f"Expected float32 encoder weights, got {enc_dtype}"
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    print(
        "Device:", device,
        "| Backbone:", args.backbone,
        "| Encoder dtype:", enc_dtype,
        "| AMP:", ("bf16" if use_amp else "fp32"),
        flush=True,
    )

    train_df, val_df = rows["train"], rows["val"]
    train_w = text_weights(train_df)
    stats_path = out / "style-stats.pt"
    if stats_path.is_file():
        st = torch.load(stats_path, map_location="cpu", weights_only=True)
        style_center, style_scale = st["center"], st["scale"]
    else:
        style_center, style_scale = compute_style_stats(train_df, train_w)
        save_atomic(stats_path, dict(center=style_center, scale=style_scale))

    ckpt_path = out / "checkpoint.pt"
    layers = _encoder_layers(net)
    min_unfreeze = max(0, len(layers) // 3) if layers is not None else 0
    tracked_keys = _tracked_keys(net, min_unfreeze)
    ema_state = {k: net.state_dict()[k].detach().float().cpu().clone() for k in tracked_keys}
    history = []
    best = None

    scaler = torch.amp.GradScaler("cuda", enabled=False)

    if ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        history = saved["history"]
        best = saved["best"]
        ema_state = saved["ema"]
        _swap_in_state(net, saved["current"])
        if saved.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(saved["scaler"])

    completed = len(history)
    train_ds = TextChunkDataset(train_df, style_center, style_scale, training=True)
    collate = make_collate_fn(tokenizer, max_length=args.max_length)
    samples_per_epoch = len(train_df)

    for epoch in range(completed + 1, args.epochs + 1):
        if best and epoch - best["epoch"] > args.patience:
            print(f"Early stop after {args.patience} epochs without improvement.", flush=True)
            break

        seed_all(args.seed + epoch)
        gen = torch.Generator().manual_seed(args.seed + epoch)
        sampler = WeightedRandomSampler(
            train_w.double().tolist(), num_samples=samples_per_epoch, replacement=True, generator=gen
        )
        loader = DataLoader(
            train_ds,
            batch_size=args.batch,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate,
        )
        opt_steps = max(1, math.ceil(len(loader) / args.grad_accum))
        opt, sched, _ = _configure_stage(net, epoch, args.epochs, opt_steps)

        net.train()
        ema_gpu = {k: v.to(device) for k, v in ema_state.items()}
        decay = 0.995
        running = 0.0
        seen = 0
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)

        for step, (input_ids, attention_mask, styles, y) in enumerate(loader, 1):
            target = y.to(device).float() * 0.96 + 0.02
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logit, aux_t, aux_s = net(
                    input_ids.to(device, non_blocking=True),
                    attention_mask.to(device, non_blocking=True),
                    styles.to(device, non_blocking=True),
                    return_aux=True,
                )
                loss = (
                    nn.functional.binary_cross_entropy_with_logits(logit, target)
                    + 0.15 * nn.functional.binary_cross_entropy_with_logits(aux_t, target)
                    + 0.05 * nn.functional.binary_cross_entropy_with_logits(aux_s, target)
                ) / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % args.grad_accum == 0 or step == len(loader):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                with torch.no_grad():
                    sd = net.state_dict()
                    for k, buf in ema_gpu.items():
                        if buf.is_floating_point():
                            buf.lerp_(sd[k].detach().float(), 1.0 - decay)

            running += float(loss.item()) * args.grad_accum * len(y)
            seen += len(y)
            if step % 100 == 0 or step == len(loader):
                print(
                    f"[text ep {epoch}/{args.epochs}] step {step}/{len(loader)} "
                    f"| loss {running / max(1, seen):.4f} | {time.monotonic() - t0:.1f}s",
                    flush=True,
                )

        ema_state = {k: v.detach().cpu() for k, v in ema_gpu.items()}
        del ema_gpu

        backup = _swap_in_state(net, ema_state)
        val_logits = score_views(
            net, tokenizer, val_df, style_center, style_scale,
            args.batch, args.workers, args.max_length, device, VAL_VIEWS,
        )
        score, views = validate(val_df, val_logits, view_names=VAL_VIEWS)
        _swap_in_state(net, backup)

        sd_cur = net.state_dict()
        current_state = {k: sd_cur[k].detach().cpu().clone() for k in tracked_keys}
        history.append(dict(epoch=epoch, loss=running / max(1, seen), score=score, views=views))
        if best is None or score > best["score"]:
            best = dict(epoch=epoch, score=score, state={k: v.clone() for k, v in ema_state.items()})

        save_atomic(ckpt_path, dict(
            history=history,
            best=best,
            current=current_state,
            ema=ema_state,
            scaler=scaler.state_dict() if scaler.is_enabled() else None,
        ))
        c = views.get("clean", next(iter(views.values())))
        print(
            f"Epoch {epoch}/{args.epochs} | val score {score:.4f} "
            f"| clean AUROC {c['auroc']:.4f} worst {c['worst_auc']:.4f} "
            f"balAcc {c['balanced_accuracy_at_50']:.1%} nll {c['nll']:.4f} "
            f"(best {best['score']:.4f} @ ep {best['epoch']})",
            flush=True,
        )

    _swap_in_state(net, best["state"])
    cal_z = score_views(
        net, tokenizer, rows["cal"], style_center, style_scale,
        args.batch, args.workers, args.max_length, device, TEXT_EVAL_VIEWS,
    )
    fit = fit_calibration_text(rows["cal"], cal_z)
    temp, offset = fit["temperature"], fit["offset"]
    print(f"Calibration T={temp:.4f}, offset={offset:+.4f}, nll {fit['nll_before']:.4f} -> {fit['nll_after']:.4f}",
          flush=True)

    val_z = score_views(
        net, tokenizer, val_df, style_center, style_scale,
        args.batch, args.workers, args.max_length, device, TEXT_EVAL_VIEWS,
    )
    print("Validation metrics (calibrated):", flush=True)
    report = dict(
        setup=setup,
        winner=dict(backbone=args.backbone, epoch=int(best["epoch"]), score=float(best["score"])),
        history=history,
        calibration=fit,
        validation=score_report(val_df, val_z, temp, offset),
    )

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
        schema=1,
        format="verity_text",
        backbone=args.backbone,
        backbone_config=net_cpu.encoder.config.to_dict(),
        tokenizer_files=pack_tokenizer_files(tokenizer),
        preprocess=TEXT_PREPROCESS,
        positive_class="ai_generated",
        selected_epoch=int(best["epoch"]),
        data_id=setup["data_id"],
        temperature=float(temp),
        offset=float(offset),
        style_center=style_center.float(),
        style_scale=style_scale.float(),
        encoder_state=encoder_state,
        head_state=head_state,
    )
    candidate = out / "candidate_text.pt"
    save_atomic(candidate, bundle)

    reloaded = TextDetector(candidate)
    for label in (0, 1):
        i = int(np.flatnonzero(val_df.label.to_numpy() == label)[0])
        res = reloaded.predict_document(str(val_df.iloc[i].text), max_chunks=1)
        expected = float(expit(val_z[0, i] / temp + offset))
        np.testing.assert_allclose(res["score"], expected, atol=0.02, rtol=0)
    del reloaded
    os.replace(candidate, out / "text_detector.pt")
    save_atomic(out / "report.json", report)
    print("Verified CPU export:", out / "text_detector.pt", flush=True)

    if args.evaluate:
        net.to(device)
        test_z = score_views(
            net, tokenizer, rows["test"], style_center, style_scale,
            args.batch, args.workers, args.max_length, device, TEXT_EVAL_VIEWS,
        )
        print("Locked test predictions:", flush=True)
        report["test"] = score_report(rows["test"], test_z, temp, offset)

        for ood_key in ("ood_gpt4", "ood_gpt4_para"):
            if ood_key in rows:
                ood_df = rows[ood_key]
                if ood_df["label"].nunique() == 1 and ood_df["label"].iloc[0] == 1 and "ood_gpt4" in rows:
                    ood_humans = rows["ood_gpt4"][rows["ood_gpt4"]["label"] == 0]
                    if not ood_humans.empty:
                        ood_df = pd.concat([ood_humans, ood_df], ignore_index=True)
                if ood_df["label"].nunique() == 2:
                    print(f"OOD evaluation ({ood_key}):", flush=True)
                    ood_z = score_views(
                        net, tokenizer, ood_df, style_center, style_scale,
                        args.batch, args.workers, args.max_length, device, TEXT_EVAL_VIEWS,
                    )
                    report[ood_key] = score_report(ood_df, ood_z, temp, offset)

        if "unseen_raid" in rows:
            test_humans = rows["test"][rows["test"]["label"] == 0]
            if not test_humans.empty and not rows["unseen_raid"].empty:
                unseen_df = pd.concat([test_humans, rows["unseen_raid"]], ignore_index=True)
                print("Unseen RAID generators (Cohere) vs held-out test humans:", flush=True)
                unseen_z = score_views(
                    net, tokenizer, unseen_df, style_center, style_scale,
                    args.batch, args.workers, args.max_length, device, TEXT_EVAL_VIEWS,
                )
                report["unseen_raid"] = score_report(unseen_df, unseen_z, temp, offset)

        preds = rows["test"][["label", "source", "group", "sha256"]].copy()
        for view, z in zip(TEXT_EVAL_VIEWS, test_z):
            preds[view] = expit(z / temp + offset)
        preds.to_csv(out / "test_predictions.csv", index=False)
        save_atomic(out / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Optional CSV/Parquet manifest with text,label,source,group,split,sha256")
    parser.add_argument("--data", type=Path, default=Path("/content/text_data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default=TEXT_BACKBONE)
    parser.add_argument("--train-samples", type=int, default=36000)
    parser.add_argument("--val-samples", type=int, default=4000)
    parser.add_argument("--cal-samples", type=int, default=4000)
    parser.add_argument("--test-samples", type=int, default=6000)
    parser.add_argument("--no-raid", action="store_true", help="Train/evaluate on MAGE only without RAID slices")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        train_and_evaluate(args)


if __name__ == "__main__":
    main()

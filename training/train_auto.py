"""Train, select, calibrate and export a ConvNeXt detector from the staged Colab images."""
import argparse
import hashlib
import io
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageFilter, ImageOps
from filelock import FileLock
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import models, transforms


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save_atomic(path, value):
    part = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(value, part)
    else:
        part.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(part, path)


def read_data(args, evaluation_only=False):
    pilot_path = args.pilot / "manifest.csv"
    if not pilot_path.is_file():
        raise FileNotFoundError(f"Missing {pilot_path}. Point --pilot at the staged run on Drive.")
    pilot_text = pilot_path.read_text(encoding="utf-8")
    pilot = pd.read_csv(io.StringIO(pilot_text))
    mix_path = args.pilot / "generator-mix-v3" / "train_manifest.csv"
    mix_file = mix_path.with_name("resume.pt")
    init_path, mix_id = None, None
    table = pilot.copy()
    if mix_path.is_file():
        mix_text = mix_path.read_text(encoding="utf-8")
        mix_id = fingerprint(mix_text)
        training = pd.read_csv(io.StringIO(mix_text))
        training["split"] = "train"
        groups = pilot.set_index("path").group
        training["group"] = training.path.map(groups).fillna(training.source + "/" + training.sha256)
        table = pd.concat([training, pilot.loc[pilot.split != "train"]], ignore_index=True)
        if mix_file.is_file():
            init_path = mix_file
    table = table[["path", "label", "source", "split", "group", "sha256"]].reset_index(drop=True)
    if table.isna().any().any() or table.sha256.duplicated().any():
        raise ValueError("Missing manifest values or duplicate image hashes")
    if set(table.split) != {"train", "val", "cal", "test"}:
        raise ValueError("Expected train, val, cal and test partitions")
    for split, rows in table.groupby("split"):
        if set(rows.label) != {0, 1}:
            raise ValueError(f"{split} needs both binary classes")
    for field in ("group", "source"):
        if table.groupby(table[field].str.casefold()).split.nunique().max() != 1:
            raise ValueError(f"A {field} occurs in multiple splits")
    root = args.data.resolve()
    verify = table.loc[table.split != "train"] if evaluation_only else table
    print(f"Checking {len(verify):,} staged images in {root}", flush=True)
    for row in verify.itertuples():
        path = (root / row.path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(f"Missing or invalid staged path: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Image hash mismatch: {path}")
    return table, fingerprint(pilot_text), mix_id, init_path


def jpeg(image, quality):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as src:
        return src.convert("RGB")


class Images(Dataset):
    def __init__(self, data_root, rows, training=False, compressed=False):
        self.data_root = data_root
        self.rows = rows.reset_index(drop=True)
        self.training, self.compressed = training, compressed
        self.crop = transforms.RandomResizedCrop(224, scale=(0.65, 1.0))
        self.prep = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        # Give each class half the total loss weight, shared equally among its sources.
        counts = self.rows.groupby(["label", "source"]).path.transform("count")
        sources = self.rows.groupby("label").source.transform("nunique")
        self.weights = (len(rows) / (2 * counts * sources)).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        with Image.open(self.data_root / row.path) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
        if self.training:
            # Simulate a photo-service resize and compression before taking the model crop.
            if random.random() < 0.55:
                side = random.choice((384, 512, 768, 1024))
                im.thumbnail((side, side), Image.Resampling.LANCZOS)
                im = jpeg(im, random.randint(45, 95))
            im = self.crop(im)
            if random.random() < 0.5:
                im = ImageOps.mirror(im)
            if random.random() < 0.15:
                im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.0)))
        elif self.compressed:
            im = jpeg(im, 50)
        im = ImageOps.fit(im, (224, 224), method=Image.Resampling.BILINEAR)
        return self.prep(im), int(row.label), self.weights[idx]


@torch.inference_mode()
def predict(net, batches, device):
    net.eval()
    values = []
    for x, _, _ in batches:
        values.append(net(x.to(device)).flatten().cpu().numpy())
    z = np.concatenate(values).astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite logits")
    return z


def decision_metrics(y, z):
    p = expit(z)
    automated = (p < 0.30) | (p > 0.70)
    binary_correct = (z >= 0) == y
    return dict(auroc=float(roc_auc_score(y, z)),
                nll=float(np.mean(np.logaddexp(0, z)-y*z)),
                accuracy_at_50=float(binary_correct.mean()),
                fake_recall_at_50=float((z[y == 1] >= 0).mean()),
                false_alarm_at_50=float((z[y == 0] >= 0).mean()),
                coverage=float(automated.mean()),
                automatic_accuracy=float(binary_correct[automated].mean()) if automated.any() else None,
                fake_cleared=int((p[y == 1] < 0.30).sum()),
                real_flagged=int((p[y == 0] > 0.70).sum()),
                fake_flagged=int((p[y == 1] > 0.70).sum()),
                real_cleared=int((p[y == 0] < 0.30).sum()),
                review=int(((p >= 0.30) & (p <= 0.70)).sum()),
                n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()))


def score_diagnostics(y, logits, temperature):
    result = {}
    for name, z in (("raw", logits), ("calibrated", logits / temperature)):
        stats = decision_metrics(y, z)
        stats["p_fake_percentiles_5_50_95"] = {
            label: np.percentile(expit(z[y == value]), [5, 50, 95]).tolist()
            for label, value in (("real", 0), ("fake", 1))
        }
        result[name] = stats
    return result


def make_batches(args, table, split, compressed=False):
    rows = table.loc[table.split == split]
    ds = Images(args.data, rows, training=split == "train", compressed=compressed)
    return DataLoader(ds, batch_size=args.batch, shuffle=ds.training, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available())


def diagnose(args):
    bundle = torch.load(args.output / "detector.pt", map_location="cpu", weights_only=True)
    table, _, _, _ = read_data(args, evaluation_only=True)
    if fingerprint(table.to_csv(index=False, lineterminator="\n")) != bundle["data_id"]:
        raise ValueError("The pilot or generator-mix manifest differs from the saved model's run.")
    temperature = float(bundle["temperature"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid saved temperature")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.convnext_tiny(weights=None)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    net.load_state_dict(bundle["state_dict"])
    net.to(device)
    report = dict(data_id=bundle["data_id"], epoch=bundle["selected_epoch"],
                  temperature=temperature, views={})
    print(f"Epoch {report['epoch']} | saved temperature {temperature:.4f}")
    print("View         Scores        AUROC   NLL   Acc@50  Coverage  Review  Fake cleared  Real flagged")
    for view, split in (("validation", "val"), ("calibration", "cal"),
                        ("clean", "test"), ("jpeg50", "test")):
        batches = make_batches(args, table, split, compressed=view == "jpeg50")
        y = batches.dataset.rows.label.to_numpy()
        scores = score_diagnostics(y, predict(net, batches, device), temperature)
        report["views"][view] = scores
        for name, row in scores.items():
            print(f"{view:12} {name:11} {row['auroc']:6.3f} {row['nll']:6.3f} "
                  f"{row['accuracy_at_50']:7.1%} {row['coverage']:9.2%} {row['review']:7} "
                  f"{row['fake_cleared']:13} {row['real_flagged']:13}", flush=True)
    save_atomic(args.output / "diagnostics.json", report)
    print("Saved", args.output / "diagnostics.json")


def validation(net, views, device):
    report = {}
    for name, batches in views.items():
        z = predict(net, batches, device)
        rows = batches.dataset.rows
        y = rows.label.to_numpy()
        losses = np.logaddexp(0, z) - y*z
        source_losses = rows.assign(loss=losses).groupby(["label", "source"]).loss.mean()
        # Average the hardest real and fake source losses for this view.
        score = float(source_losses.groupby(level="label").max().mean())
        report[name] = dict(score=score, **decision_metrics(y, z))
    return max(v["score"] for v in report.values()), report


def selected_weights(net):
    return {k: p.detach().cpu().clone() for k, p in net.named_parameters() if p.requires_grad}


def load_selected(net, values):
    if set(values) != {k for k, p in net.named_parameters() if p.requires_grad}:
        raise ValueError("Incompatible selected parameter set")
    net.load_state_dict(values, strict=False)


def train(args):
    table, pilot_id, mix_id, init_path = read_data(args)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_id = fingerprint(table.to_csv(index=False, lineterminator="\n"))
    out = args.output
    last = out / "resume.pt"
    recipe = dict(version=1, data_id=data_id, mix_id=mix_id, seed=args.seed, batch=args.batch,
                  torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  pillow=PIL.__version__, workers=args.workers)
    # A resumed run contains the complete backbone and needs no weights download.
    warm = init_path is not None
    net = models.convnext_tiny(weights=None if warm or last.exists() else models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    net.requires_grad_(False)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    net.features[5:].requires_grad_(True)
    if warm and not last.is_file():
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        identity = init["identity"]
        if (identity["train_hash"] != mix_id or identity["v2_recipe"]["data_id"] != pilot_id
                or init["epoch"] != identity["epochs"]):
            raise ValueError("Generator-mix weights and staged manifest do not match")
        net.load_state_dict(init["weights"])
        del init
    net.to(device)
    optimizer = torch.optim.AdamW([
        {"params": net.classifier[2].parameters(), "lr": 8e-5},
        {"params": net.features[-1].parameters(), "lr": 1e-5},
        {"params": net.features[5:7].parameters(), "lr": 2e-6},
    ], weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=1, threshold=0.001, threshold_mode="abs")
    train_batches = make_batches(args, table, "train")
    val_views = {"clean": make_batches(args, table, "val"),
                 "jpeg50": make_batches(args, table, "val", True)}
    history, best_epoch, start = [], 0, 0
    origin = "generator-mix-v3" if warm else "imagenet"
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("Output contains a different run. Use --output for a separate one.")
        net.load_state_dict(state["current"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, best_score, best_epoch = state["best"], state["best_score"], state["best_epoch"]
        origin, history, start = state["origin"], state["history"], state["epoch"]
        del state
    else:
        best_score, initial = validation(net, val_views, device)
        history.append(dict(epoch=0, objective=best_score, validation=initial))
        best = selected_weights(net)
    print(f"Device {device}; initialized from {origin}; resume epoch {start}; "
          f"best validation loss {best_score:.4f}", flush=True)

    for epoch in range(start+1, args.max_epochs+1):
        if epoch - 1 - best_epoch >= 5:
            print("Early stop: five completed epochs without a lower validation loss.")
            break
        seed_all(args.seed + epoch)
        net.eval()
        net.features[5:].train()
        net.classifier.train()
        loss_sum = 0.0
        for x, y, weight in train_batches:
            optimizer.zero_grad(set_to_none=True)
            z = net(x.to(device)).flatten()
            terms = nn.functional.binary_cross_entropy_with_logits(
                z, y.to(device).float()*0.98 + 0.01, reduction="none")
            loss = (terms * weight.to(device)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(y)
        score, scores = validation(net, val_views, device)
        if score < best_score:
            best_score, best_epoch, best = score, epoch, selected_weights(net)
        scheduler.step(score)
        head_lr = optimizer.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, objective=score, validation=scores,
                            train_loss=loss_sum / len(train_batches.dataset), next_head_lr=head_lr))
        save_atomic(last, dict(recipe=recipe, origin=origin, current=net.state_dict(),
                               optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                               best=best, best_score=best_score, best_epoch=best_epoch, history=history,
                               epoch=epoch))
        print(f"Epoch {epoch}/{args.max_epochs} | val {score:.4f} | best {best_epoch} "
              f"| next head LR {head_lr:.2g}", flush=True)

    load_selected(net, best)
    calibration = make_batches(args, table, "cal")
    cal_z = predict(net, calibration, device)
    cal_y = calibration.dataset.rows.label.to_numpy()
    def cal_loss(log_t):
        z = cal_z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - cal_y*z))
    fit = minimize_scalar(cal_loss, bounds=(-3, 3), method="bounded")
    if not fit.success or not math.isfinite(fit.fun):
        raise ValueError("Calibration failed")
    temperature = float(np.exp(fit.x)) if fit.fun < cal_loss(0) else 1.0
    print(f"Calibration T={temperature:.4f} | NLL {cal_loss(0):.4f} -> {cal_loss(math.log(temperature)):.4f}")
    diagnostics = {"calibration": score_diagnostics(cal_y, cal_z, temperature)}
    test_report = {}
    for view in ("clean", "jpeg50"):
        test = make_batches(args, table, "test", compressed=view == "jpeg50")
        raw = predict(net, test, device)
        diagnostics[view] = score_diagnostics(test.dataset.rows.label.to_numpy(), raw, temperature)
        test_report[view] = diagnostics[view]["calibrated"]
        print(f"{view} coverage before/after calibration: "
              f"{diagnostics[view]['raw']['coverage']:.2%} / {test_report[view]['coverage']:.2%}")

    bundle = dict(schema=1, architecture="convnext_tiny", preprocess="rgb-fit224-imagenet-v1",
                  positive_class="ai_or_manipulated", state_dict=net.cpu().state_dict(),
                  temperature=temperature, data_id=data_id, selected_epoch=best_epoch)
    # Verify the serialized candidate before publishing it as detector.pt.
    candidate = out / "candidate.pt"
    save_atomic(candidate, bundle)
    reloaded = torch.load(candidate, map_location="cpu", weights_only=True)
    net.load_state_dict(reloaded["state_dict"])
    sample = test.dataset[0][0].unsqueeze(0)
    with torch.inference_mode():
        p = torch.sigmoid(net(sample).flatten() / reloaded["temperature"]).item()
    np.testing.assert_allclose(p, expit(raw[0] / temperature), atol=2e-4)
    os.replace(candidate, out / "detector.pt")
    report = dict(recipe=recipe, origin=origin, best_epoch=best_epoch, temperature=temperature,
                  selection_loss=best_score, history=history, test=test_report, diagnostics=diagnostics)
    save_atomic(out / "report.json", report)
    print(json.dumps(test_report, indent=2))
    print(f"Selected epoch {best_epoch}; exported {out / 'detector.pt'}", flush=True)


# Cross-source mode uses the staged pilot plus pinned, public image pools.
WILD = "buxtcodes/WildFake-Sample"
PAIRED = "Shanmuk4622/ai-detection-dataset-v2"
REVISIONS = {WILD: "49aca35c5bd2381a1d7001d68d298c9eba6fdbe2",
             PAIRED: "fcf133e203bb70ed3ec4c6daedf7180b426f72f8"}
# Each collection or generator has a single job. The old calibration set
# becomes additional validation data. The old test pair stays diagnostic.
EXTRA_SOURCES = {
    "afhq": ("train", 0), "church": ("train", 0), "ffhq": ("train", 0),
    "flux_schnell": ("train", 1), "pixart_sigma": ("train", 1),
    "celebahq": ("cal", 0), "laion5b": ("cal", 0),
    "DDIM": ("cal", 1), "Imagen": ("cal", 1),
}


def download_pool_file(session, repo, name, cache):
    import requests
    path = cache / REVISIONS[repo] / name
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[repo]}/{name}"
    tmp = path.with_suffix(".partial")
    for attempt in range(4):
        try:
            print(f"Fetching {name}", flush=True)
            with session.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with tmp.open("wb") as dst:
                    for chunk in response.iter_content(1024 * 1024):
                        dst.write(chunk)
            with tmp.open("rb") as stream:
                stream.seek(-4, os.SEEK_END)
                if stream.read() != b"PAR1":
                    raise requests.ConnectionError(f"Incomplete parquet file {name}")
            tmp.replace(path)
            return path
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def stage_public_sources(args, base):
    import pyarrow.parquet as pq
    import requests

    cache = args.data.parent / "cross-source-cache"
    root = args.data / "cross-source-v1"
    root.mkdir(parents=True, exist_ok=True)
    blocked = set(base.sha256)
    seen_groups = set()
    samples = {name: [] for name in EXTRA_SOURCES}

    def accept(source, group, image, upstream, expected_hash=None):
        split, label = EXTRA_SOURCES[source]
        if len(samples[source]) >= args.source_size or group in seen_groups:
            return
        if not image or len(image) > 20_000_000:
            return
        digest = hashlib.sha256(image).hexdigest()
        if expected_hash and digest != expected_hash:
            raise ValueError(f"Source checksum mismatch for {upstream}")
        if digest in blocked:
            return
        with Image.open(io.BytesIO(image)) as im:
            ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(im.format)
            if not ext or im.width * im.height > 24_000_000 or getattr(im, "n_frames", 1) != 1:
                return
            im.load()
        dest = root / source / (digest + ext)
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(image)
            tmp.replace(dest)
        blocked.add(digest)
        seen_groups.add(group)
        samples[source].append(dict(path=dest.relative_to(args.data).as_posix(), label=label,
                                    source=source, split=split, group=group, sha256=digest,
                                    upstream=upstream))

    with requests.Session() as session:
        # The pinned WildFake manifest is ordered in 3,000-row shards.
        for shard in (2, 6, 7, 8, 9):
            name = f"data/train-{shard:05d}-of-00010.parquet"
            path = download_pool_file(session, WILD, name, cache)
            columns = ["split", "group", "source_path", "image_bytes"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
                for item in batch.to_pylist():
                    source = item["group"]
                    if source not in EXTRA_SOURCES:
                        continue
                    expected = "fake" if EXTRA_SOURCES[source][1] else "real"
                    if item["split"] != expected:
                        raise ValueError(f"Unexpected WildFake label for {source}")
                    accept(source, "wild/" + item["source_path"], item["image_bytes"], item["source_path"])
            print("Staged", {k: len(v) for k, v in samples.items()}, flush=True)

        meta = pq.read_table(download_pool_file(session, PAIRED, "manifest.parquet", cache)).to_pandas()
        allowed = meta[(meta.split == "train") & (meta.label == 1)]
        allowed = allowed.set_index("image_id", verify_integrity=True)
        listing = session.get(f"https://huggingface.co/api/datasets/{PAIRED}/revision/{REVISIONS[PAIRED]}",
                              timeout=(15, 45))
        listing.raise_for_status()
        paths = sorted(item["rfilename"] for item in listing.json()["siblings"])
        for source in ("flux_schnell", "pixart_sigma"):
            files = [p for p in paths if p.startswith(f"data/{source}/") and p.endswith(".parquet")]
            random.Random(args.seed).shuffle(files)
            for name in files:
                if len(samples[source]) >= args.source_size:
                    break
                path = download_pool_file(session, PAIRED, name, cache)
                columns = ["image_id", "source_real_id", "label", "generator", "image"]
                for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
                    for item in batch.to_pylist():
                        key = item["image_id"]
                        if key not in allowed.index:
                            continue
                        record = allowed.loc[key]
                        if (item["generator"] != source or item["label"] != 1 or record.generator != source
                                or record.source_real_id != item["source_real_id"]):
                            raise ValueError(f"Unexpected paired row {key}")
                        accept(source, "paired/" + item["source_real_id"], item["image"], key, record.sha256)
                print(f"{source}: {len(samples[source])}/{args.source_size}", flush=True)
    counts = {name: len(rows) for name, rows in samples.items()}
    if min(counts.values()) < args.source_size:
        raise ValueError(f"Public source shortfall. Expected {args.source_size} each, found {counts}")
    return pd.DataFrame([row for group in samples.values() for row in group])


def cross_source_table(args, base):
    # Keep the staged benchmark pair out of selection and calibration.
    base = base.copy()
    base.loc[base.split == "cal", "split"] = "val"
    index = args.output / "extra_sources.csv"
    if index.exists():
        extra = pd.read_csv(index)
        if len(extra) != len(EXTRA_SOURCES) * args.source_size:
            raise ValueError("Use a fresh output folder for a different source size.")
        for row in extra.itertuples():
            path = (args.data / row.path).resolve()
            if not path.is_relative_to(args.data.resolve()):
                raise ValueError(f"Unexpected staged path {path}")
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
                extra = stage_public_sources(args, base)
                break
    else:
        extra = stage_public_sources(args, base)
    for name, (split, label) in EXTRA_SOURCES.items():
        subset = extra[extra.source == name]
        if len(subset) != args.source_size or set(subset.split) != {split} or set(subset.label) != {label}:
            raise ValueError(f"Invalid cached sample for {name}")
    combined = pd.concat([base, extra], ignore_index=True)
    if combined.sha256.duplicated().any() or combined[["group", "source", "sha256"]].isna().any().any():
        raise ValueError("Missing lineage or duplicate bytes in the expanded manifest")
    for field in ("source", "group"):
        if combined.groupby(combined[field].str.casefold()).split.nunique().max() != 1:
            raise ValueError(f"Cross-split {field} overlap")
    for split in ("train", "val", "cal"):
        if combined[combined.split == split].groupby("label").source.nunique().min() < 2:
            raise ValueError(f"Need multiple real and fake sources for {split}")
    # Persist exact rows for retries, including their upstream IDs.
    if not index.exists():
        tmp = index.with_suffix(".tmp")
        extra.to_csv(tmp, index=False)
        tmp.replace(index)
    print(combined.groupby(["split", "label", "source"]).size().to_string(), flush=True)
    return combined


def source_metrics(rows, z):
    y = rows.label.to_numpy()
    stats = decision_metrics(y, z)
    p = expit(z)
    by_source = {}
    pools = {0: {}, 1: {}}
    for (label, name), idx in rows.groupby(["label", "source"]).indices.items():
        pools[label][name] = z[idx]
        flagged = float(np.mean(p[idx] > 0.70))
        cleared = float(np.mean(p[idx] < 0.30))
        by_source[name] = dict(label=int(label), n=len(idx), coverage=flagged + cleared,
                               error=cleared if label else flagged)
    pairs = {}
    for fake, positive in pools[1].items():
        for real, negative in pools[0].items():
            classes = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
            pairs[f"{fake} vs {real}"] = float(roc_auc_score(classes, np.r_[positive, negative]))
    worst = min(pairs.values())
    worst_fp = max(v["error"] for v in by_source.values() if v["label"] == 0)
    worst_fn = max(v["error"] for v in by_source.values() if v["label"] == 1)
    coverage = min(v["coverage"] for v in by_source.values())
    # Errors cost more than the coverage benefit of issuing a verdict.
    score = 0.6 * worst + 0.4 * np.mean(list(pairs.values())) + 0.15 * coverage - 0.5 * (worst_fp + worst_fn)
    return dict(**stats, sources=by_source, pairs=pairs, worst_auc=worst, objective=float(score))


def search_trial(args, config, setup, initial, epochs, loaders, device):
    seed_all(args.seed)
    net = models.convnext_tiny(weights=None)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    net.load_state_dict(initial)
    net.requires_grad_(False)
    net.features[-1].requires_grad_(True)
    net.classifier[2].requires_grad_(True)
    net.to(device)
    opt = torch.optim.AdamW([
        {"params": net.classifier[2].parameters(), "lr": config["head_lr"]},
        {"params": net.features[-1].parameters(), "lr": config["feature_lr"]},
    ], weight_decay=config["decay"])
    path = args.output / f"trial-{config['id']}.pt"
    history, best, best_score, best_epoch = [], None, -math.inf, 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["setup"] != setup or saved["config"] != config:
            raise ValueError("Search configuration changed. Choose a fresh --output.")
        load_selected(net, saved["current"])
        opt.load_state_dict(saved["optimizer"])
        history, best, best_score, best_epoch = (saved[k] for k in ("history", "best", "score", "epoch"))
        del saved
    train_batches, validation_views = loaders
    for epoch in range(len(history) + 1, epochs + 1):
        seed_all(args.seed + epoch)
        net.eval()
        net.features[-1].train()
        net.classifier.train()
        for x, y, weights in train_batches:
            opt.zero_grad(set_to_none=True)
            z = net(x.to(device)).flatten()
            target = y.to(device).float() * (1 - config["smoothing"]) + config["smoothing"] / 2
            terms = nn.functional.binary_cross_entropy_with_logits(z, target, reduction="none")
            (terms * weights.to(device)).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        views = {name: source_metrics(batch.dataset.rows, predict(net, batch, device))
                 for name, batch in validation_views.items()}
        score = min(v["objective"] for v in views.values())
        history.append(dict(epoch=epoch, score=score, views=views))
        current = selected_weights(net)
        if score > best_score:
            best, best_score, best_epoch = current, score, epoch
        save_atomic(path, dict(setup=setup, config=config, history=history, current=current,
                               optimizer=opt.state_dict(), best=best, score=best_score, epoch=best_epoch))
        print(f"Trial {config['id']} | epoch {epoch} | score {score:.4f} | "
              f"worst AUROC {min(v['worst_auc'] for v in views.values()):.3f}", flush=True)
    return dict(config=config, score=best_score, epoch=best_epoch, history=history)


def fit_calibration(rows, logits):
    # Clean and compressed versions get equal weight. Within each class,
    # give every source equal weight under a balanced class prior.
    y = rows.label.to_numpy()
    counts = rows.groupby(["label", "source"]).path.transform("count")
    sources = rows.groupby("label").source.transform("nunique")
    w = (0.5 / (counts * sources)).to_numpy()
    def loss(params):
        scale, offset = params
        z = logits * scale + offset
        return float(np.mean((np.logaddexp(0, z) - y*z) @ w))

    fit = minimize(loss, [1., 0.], method="L-BFGS-B", bounds=[(0.05, 20.), (-8., 8.)])
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Calibration failed: {fit.message}")
    scale, offset = map(float, fit.x)
    before = loss([1., 0.])
    if fit.fun > before:
        scale, offset = 1., 0.
    return dict(temperature=1. / scale, offset=offset, nll_before=before,
                nll_after=loss([scale, offset]))


def train_cross_source(args):
    base, pilot_id, mix_id, init_path = read_data(args)
    out = args.output
    table = cross_source_table(args, base)
    manifest = table.to_csv(index=False, lineterminator="\n")
    data_id = fingerprint(manifest)
    setup = dict(version=1, data_id=data_id, seed=args.seed, batch=args.batch, workers=args.workers,
                 torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                 pillow=PIL.__version__, revisions=REVISIONS)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if init_path:
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        identity = init["identity"]
        if (identity["train_hash"] != mix_id or identity["v2_recipe"]["data_id"] != pilot_id
                or init["epoch"] != identity["epochs"]):
            raise ValueError("The four-generator checkpoint does not match the pilot.")
        initial = init["weights"]
        del init
        setup["origin"] = "generator-mix-v3"
    else:
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
        initial = model.state_dict()
        del model
        setup["origin"] = "ImageNet"
    checksum = hashlib.sha256()
    for value in initial.values():
        checksum.update(value.contiguous().numpy().tobytes())
    setup["initial_weights"] = checksum.hexdigest()
    plan_path = out / "search_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != setup:
        raise ValueError("Search inputs changed. Choose a fresh --output.")
    save_atomic(plan_path, setup)
    (out / "manifest.csv").write_text(manifest, encoding="utf-8")

    train_batches = make_batches(args, table, "train")
    val_views = {name: make_batches(args, table, "val", name == "jpeg50")
                 for name in ("clean", "jpeg50")}
    configs = [dict(id=i, head_lr=head, feature_lr=feature, decay=decay, smoothing=smooth)
               for i, (head, feature, decay, smooth) in enumerate([
                   (8e-5, 1e-5, 0.02, 0.02), (2e-4, 5e-6, 0.05, 0.04),
                   (3e-4, 2e-5, 0.01, 0.0), (1e-4, 3e-6, 0.08, 0.06)])]
    results = {}
    # A resumed bracket must use only the epochs
    # allocated to that round when it compares its candidates.
    for budget, keep in [(1, 2), (3, 1), (6, 1)]:
        ranked = []
        for config in configs:
            trial = search_trial(args, config, setup, initial, budget, (train_batches, val_views), device)
            results[config["id"]] = trial
            ranked.append((max(h["score"] for h in trial["history"][:budget]), config))
        ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
        configs = [config for _, config in ranked[:keep]]
        save_atomic(out / "search_results.json", list(results.values()))
        print(f"After {budget} epochs, keeping trials {[c['id'] for c in configs]}", flush=True)

    winner = results[configs[0]["id"]]
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
    model.load_state_dict(initial)
    model.requires_grad_(False)
    model.features[-1].requires_grad_(True)
    model.classifier[2].requires_grad_(True)
    del initial
    model.to(device)
    baseline = None
    if init_path:
        baseline = {name: source_metrics(batch.dataset.rows, predict(model, batch, device))
                    for name, batch in val_views.items()}
        initial_score = min(v["objective"] for v in baseline.values())
        if initial_score >= winner["score"]:
            winner = dict(config={"id": "starting weights"}, epoch=0, score=initial_score)
    if winner["epoch"] > 0:
        best = torch.load(out / f"trial-{winner['config']['id']}.pt", map_location="cpu", weights_only=True)
        load_selected(model, best["best"])
        del best
    views = ("clean", "jpeg50")
    cal_rows = table.loc[table.split == "cal"].reset_index(drop=True)
    cal = np.stack([predict(model, make_batches(args, table, "cal", v == "jpeg50"), device)
                    for v in views])
    calibration = fit_calibration(cal_rows, cal)
    temp, offset = calibration["temperature"], calibration["offset"]
    print(f"Selected {winner['config']['id']}, epoch {winner['epoch']}. Calibration {calibration}", flush=True)
    report = dict(setup=setup, winner=winner["config"], epoch=winner["epoch"],
                  selection_score=winner["score"], starting_validation=baseline,
                  calibration=calibration, validation={}, test={})
    for split, key in (("val", "validation"), ("test", "test")):
        for view in views:
            batches = make_batches(args, table, split, view == "jpeg50")
            raw = predict(model, batches, device)
            z = raw / temp + offset
            stats = source_metrics(batches.dataset.rows, z)
            report[key][view] = dict(raw=source_metrics(batches.dataset.rows, raw), calibrated=stats)
            print(f"{split} {view}: AUROC {stats['auroc']:.3f}, coverage {stats['coverage']:.1%}, "
                  f"review {stats['review']}, fake flagged {stats['fake_flagged']}/{stats['n_fake']}, "
                  f"real flagged {stats['real_flagged']}/{stats['n_real']}, "
                  f"fake cleared {stats['fake_cleared']}/{stats['n_fake']}", flush=True)

    # Fold the intercept into the final bias so schema 1 inference is exact.
    with torch.no_grad():
        model.classifier[2].bias.add_(offset * temp)
    bundle = dict(schema=1, architecture="convnext_tiny", preprocess="rgb-fit224-imagenet-v1",
                  positive_class="ai_or_manipulated", state_dict=model.cpu().state_dict(),
                  temperature=temp, data_id=data_id, selected_epoch=winner["epoch"],
                  calibration_offset=offset)
    candidate = out / "candidate.pt"
    save_atomic(candidate, bundle)
    saved = torch.load(candidate, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    with torch.inference_mode():
        sample = batches.dataset[0][0].unsqueeze(0)
        p = torch.sigmoid(model(sample).flatten() / saved["temperature"]).item()
    np.testing.assert_allclose(p, expit(z[0]), atol=2e-4)
    os.replace(candidate, out / "detector.pt")
    save_atomic(out / "report.json", report)
    print("Verified export:", out / "detector.pt", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("/content/drive/MyDrive/deepfake/runs/convnext-pilot-01"))
    parser.add_argument("--data", type=Path, default=Path("/content/images"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cross-source", action="store_true",
                        help="Stage additional image sources and run the four-trial search")
    parser.add_argument("--source-size", type=int, default=500, help="Samples per added source, 1-700")
    parser.add_argument("--diagnose", action="store_true",
                        help="Compare raw and calibrated decisions for the existing detector.pt without training")
    parser.add_argument("--max-epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_epochs, args.batch) < 1 or args.workers < 0:
        parser.error("Use positive epochs and batch size, and nonnegative workers")
    if args.diagnose and args.cross_source:
        parser.error("Cross-source mode writes its own diagnostics in report.json")
    if not 1 <= args.source_size <= 700:
        parser.error("Choose 1 to 700 images per additional source")
    args.output = args.output or args.pilot / ("cross-source" if args.cross_source else "auto-train")
    if args.output.resolve() in {args.pilot.resolve(), (args.pilot / "generator-mix-v3").resolve(),
                                 (args.pilot / "recall-experiment-v2").resolve()}:
        parser.error("Select an output folder separate from the earlier checkpoints")
    args.output.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        if args.cross_source:
            if (args.output / "resume.pt").exists():
                parser.error("Choose a separate output folder for cross-source training.")
            train_cross_source(args)
        elif (args.output / "search_plan.json").exists():
            parser.error("This directory contains a cross-source search. Use --cross-source to resume.")
        elif args.diagnose:
            diagnose(args)
        else:
            train(args)


if __name__ == "__main__":
    main()

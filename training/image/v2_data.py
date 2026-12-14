"""Audit the four partitions, extract repeatable views, and build online dual-view datasets."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

from detector.vision import dual_tensors, features, prepare_dual_views, resize, tensor
from training.common import fingerprint, jpeg, save_atomic
from training.image import paired


COLUMNS = ["path", "label", "source", "group", "split", "sha256"]
EVAL_VIEWS = ("original", "jpeg50", "resized")
TRAIN_VIEWS = ("original", "augmented")


def _check_one_file(args):
    root, path_str, expected_sha, cached = args
    path = (root / path_str).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f"Missing or invalid image: {path}. Restore the staged pixels or use --hybrid/--paired.")
    stat = path.stat()
    if stat.st_size > 20_000_000:
        raise ValueError(f"Image exceeds 20 MB: {path}")
    if cached is not None:
        fmt, width, height, size, sha = cached
        if size == stat.st_size and sha == expected_sha:
            return fmt, width, height
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Image changed or hash mismatch: {path}")
    with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as im:
        if im.width * im.height > 24_000_000 or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Supply a still image up to 24 MP: {path}")
        return im.format, im.width, im.height


def audit(table, root, paired_mode=False, *, mode=None, verified_meta=None):
    if mode is None:
        mode = "paired" if paired_mode else "manifest"
    if mode not in ("manifest", "paired", "hybrid"):
        raise ValueError(f"Unknown audit mode: {mode}")
    root = Path(root).resolve()
    rows = table[COLUMNS].reset_index(drop=True).copy()
    if rows.isna().any().any() or set(rows.split) != set(paired.ALLOWED):
        raise ValueError("Expected complete train, val, cal and test partitions")
    for col in ("path", "source", "group", "sha256"):
        rows[col] = rows[col].astype(str).str.strip()
        if rows[col].eq("").any():
            raise ValueError(f"Blank {col}")
    for col in ("source", "group", "sha256"):
        rows[col] = rows[col].str.casefold()
    if (rows.sha256.duplicated().any() or rows.path.duplicated().any()
            or not rows.sha256.str.fullmatch("[0-9a-f]{64}").all()):
        raise ValueError("Duplicate image paths, repeated bytes or invalid SHA-256")
    if rows.groupby("group").split.nunique().max() != 1:
        raise ValueError("Lineage group crosses a split")
    if rows.groupby("source").label.nunique().max() != 1:
        raise ValueError("Use distinct source names for real and synthetic sets")
    if mode == "manifest" and rows.groupby("source").split.nunique().max() != 1:
        raise ValueError("A source crosses splits in the source-disjoint manifest")
    for split, part in rows.groupby("split"):
        if set(part.label) != {0, 1}:
            raise ValueError(f"Both classes required in {split}")
        if mode == "paired":
            expected = paired.ALLOWED[split] - {"real"}
            if (set(part[part.label == 1].source) != expected or
                    not part[part.label == 0].source.str.startswith("camera/").all() or
                    not part.groupby("group").label.sum().eq(len(expected)).all() or
                    not part.groupby("group").size().eq(len(expected) + 1).all() or
                    part.duplicated(["group", "source"]).any()):
                raise ValueError(f"Paired scene policy mismatch in {split}")
    rows["label"] = rows.label.astype(int)
    print(f"Checking {len(rows):,} images under {root}", flush=True)
    meta_map = verified_meta or {}
    tasks = [(root, row.path, row.sha256, meta_map.get(row.path)) for row in rows.itertuples()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        inventory = list(pool.map(_check_one_file, tasks))
    info = pd.DataFrame(inventory, columns=["format", "width", "height"])
    summary = pd.concat([rows, info], axis=1).groupby(["split", "label", "source", "format"]).agg(
        count=("path", "count"), median_width=("width", "median"), median_height=("height", "median"))
    print(summary.to_string(), flush=True)
    return rows, summary.reset_index()


def open_rgb(path):
    with Image.open(path) as src:
        return ImageOps.exif_transpose(src).convert("RGB")


def render_view(image, view, seed):
    if view == "original":
        return image
    if view == "jpeg50":
        return jpeg(image, 50)
    if view == "resized":
        rgb = image.copy()
        rgb.thumbnail((320, 320), Image.Resampling.LANCZOS)
        return jpeg(rgb, 75)
    if view != "augmented":
        raise ValueError(view)
    # A photo and its synthetic counterparts receive the same degradation parameters.
    rng = random.Random(seed)
    rgb = ImageOps.mirror(image) if rng.random() < 0.5 else image.copy()
    side = rng.choice([256, 320, 384, 512, 768, 1024])
    rgb.thumbnail((side, side), rng.choice([Image.Resampling.BILINEAR, Image.Resampling.LANCZOS]))
    return jpeg(rgb, rng.randint(47, 96))


class Pictures(Dataset):
    def __init__(self, root, rows, key, views, seed):
        self.root, self.key, self.views, self.seed = root, key, views, seed
        self.records = list(zip(rows.path, rows.group))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, group = self.records[index]
        im = open_rgb(self.root / path)
        return torch.stack([tensor(resize(render_view(im, view, f"{self.seed}/{group}"), self.key), self.key)
                            for view in self.views])


def encoder_hash(net):
    checksum = hashlib.sha256()
    for name, value in net.state_dict().items():
        checksum.update(name.encode())
        checksum.update(value.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


@torch.no_grad()
def extract(args, rows, split, key, net, device, cache_key):
    views = TRAIN_VIEWS if split == "train" else EVAL_VIEWS
    directory = args.output / "cache" / key / split
    directory.mkdir(parents=True, exist_ok=True)
    paths = rows.to_csv(index=False, lineterminator="\n")
    identity = fingerprint(cache_key + paths + repr(views))
    # Each block can be resumed after a Colab runtime restart.
    blocks = []
    for start in range(0, len(rows), 512):
        end = min(len(rows), start + 512)
        file = directory / f"{start:06}.pt"
        if file.exists():
            saved = torch.load(file, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError(f"Stale features in {file}. Choose another output directory.")
            block = saved["features"]
        else:
            ds = Pictures(args.data, rows.iloc[start:end], key, views, args.seed)
            batches = DataLoader(ds, batch_size=max(1, args.batch // len(views)),
                                 num_workers=args.workers, pin_memory=device.type == "cuda")
            values = []
            for images in batches:
                # Keep original and degraded versions adjacent. Bound the number of
                # simultaneous images even with --batch 1 and multiple views.
                flat = images.flatten(0, 1)
                batch = torch.cat([features(net, chunk.to(device, non_blocking=True)).cpu()
                                   for chunk in flat.split(args.batch)])
                values.append(batch.reshape(len(images), len(views), -1))
            block = torch.cat(values)
            if not block.isfinite().all():
                raise ValueError(f"Non-finite features for {key}")
            save_atomic(file, dict(identity=identity, features=block))
        if block.shape != (end - start, len(views), net.num_features * 4):
            raise ValueError(f"Unexpected feature shape in {file}")
        blocks.append(block)
        print(f"{key} {split} {end}/{len(rows)}", flush=True)
    return torch.cat(blocks)


def weights(rows):
    counts = rows.groupby(["label", "source"]).path.transform("count")
    sources = rows.groupby("label").source.transform("nunique")
    return torch.tensor((len(rows) / (2 * counts * sources)).to_numpy(dtype=np.float32))


def _encode_codec(image, fmt, quality, subsampling=2):
    buf = io.BytesIO()
    if fmt == "JPEG":
        image.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    else:
        image.save(buf, format="WEBP", quality=quality)
    buf.seek(0)
    with Image.open(buf) as src:
        return src.convert("RGB")


def apply_eval_view(image, view):
    if view == "original":
        return image
    if view == "jpeg50":
        return _encode_codec(image, "JPEG", 50, subsampling=2)
    if view == "resized":
        rgb = image.copy()
        rgb.thumbnail((384, 384), Image.Resampling.LANCZOS)
        return _encode_codec(rgb, "JPEG", 75, subsampling=2)
    raise ValueError(f"Unknown eval view: {view}")


def augment_training_image(image, rng):
    im = image
    if rng.random() < 0.50:
        im = ImageOps.mirror(im)
    if rng.random() >= 0.85:
        return im
    w, h = im.size
    if rng.random() < 0.75:
        max_side = rng.choice([320, 384, 512, 640, 768, 1024, 1280])
        scale = max_side / max(w, h)
        nw = int(round(w * scale))
        nh = int(round(h * scale))
        if min(nw, nh) < 256:
            bump = 256.0 / max(1, min(nw, nh))
            nw = max(256, int(round(nw * bump)))
            nh = max(256, int(round(nh * bump)))
        resample = rng.choice([
            Image.Resampling.LANCZOS, Image.Resampling.BICUBIC,
            Image.Resampling.BILINEAR, Image.Resampling.BOX,
        ])
        im = im.resize((nw, nh), resample)
    if rng.random() < 0.12:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    elif rng.random() < 0.12:
        im = im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=rng.randint(40, 100), threshold=2))
    if rng.random() < 0.20:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.92, 1.08))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.92, 1.08))
    codec_roll = rng.random()
    if codec_roll < 0.65:
        im = _encode_codec(im, "JPEG", rng.randint(42, 98), subsampling=rng.choice([0, 2]))
    elif codec_roll < 0.85:
        im = _encode_codec(im, "WEBP", rng.randint(50, 98))
    return im


class ForensicDataset(Dataset):
    """Online dual-view dataset for end-to-end Schema-3 training and evaluation."""

    def __init__(self, root, rows, key, *, training=False, view="original"):
        self.root = Path(root)
        self.key = key
        self.training = training
        self.view = view
        self.records = list(zip(rows.path, rows.label))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        im = open_rgb(self.root / path)
        rng = random.Random(int(torch.randint(0, 2**31 - 1, (1,)).item())) if self.training else None
        if self.training:
            im = augment_training_image(im, rng)
        else:
            im = apply_eval_view(im, self.view)
        global_pil, native_pil = prepare_dual_views(im, self.key, training=self.training, rng=rng)
        xg_norm, xn_norm, xg_raw, xn_raw = dual_tensors(global_pil, native_pil, self.key)
        return xg_norm, xn_norm, xg_raw, xn_raw, int(label)

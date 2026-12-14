"""Parallel hybrid stager combining Paired-v2, >=256px WildFake, and high-res real camera photos."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time
import zipfile

import pandas as pd
from PIL import Image
import requests
from requests.adapters import HTTPAdapter

from training.train_auto import PAIRED, REVISIONS, WILD, download_pool_file, save_atomic


PAIRED_DEV = {"real", "sd15", "sdxl", "kandinsky22", "pixart_sigma", "flux_schnell"}
PAIRED_UNSEEN = {"wuerstchen"}

# WildFake groups < 256px (afhq, celebahq, church, ffhq, imagenet, BigGAN, styleGAN, GALIP, VQVAE, starGAN, MAE)
# are excluded to eliminate upsampling resolution shortcuts.
WILD_UNSEEN_REAL = set()
WILD_TRAIN_REAL = {"laion5b"}
WILD_TRAIN_FAKE = {
    "Midjourney_v4", "Midjourney_v5", "DALLE2", "OriginalSD", "SDXL",
    "SD_ControlNet", "SD_LoRA", "PersonalizedSD_Dreambooth", "ADM", "DDPM",
    "DF-GAN", "VQGAN", "MAGE",
}
WILD_VAL_CAL_FAKE = {
    "DDIM", "VQDM", "SD_LyCORIS", "PersonalizedSD_Finetune",
}
WILD_UNSEEN_FAKE = {"DALLE3", "Imagen", "GigaGAN"}

UNSEEN_TEST = PAIRED_UNSEEN | {f"wild_{name.lower()}" for name in WILD_UNSEEN_FAKE}

ALLOWED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}

COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"
DIV2K_TRAIN_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
DIV2K_VALID_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
UNSPLASH_LITE_URL = "https://unsplash-datasets.s3.amazonaws.com/lite/latest/unsplash-research-dataset-lite-latest.zip"


def _session(pool_size=24):
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    token = os.environ.get("HF_TOKEN")
    if token:
        sess.headers["Authorization"] = f"Bearer {token}"
    return sess


def split_for_wild(group_name, digest):
    bucket = int(digest[:8], 16) % 100
    if group_name in WILD_UNSEEN_REAL:
        if bucket < 30:
            return "val"
        return "cal" if bucket < 60 else "test"
    if group_name in WILD_TRAIN_REAL:
        if bucket < 70:
            return "train"
        if bucket < 80:
            return "val"
        return "cal" if bucket < 90 else "test"
    if group_name in WILD_TRAIN_FAKE:
        return "train" if bucket < 80 else "test"
    if group_name in WILD_VAL_CAL_FAKE:
        return "val" if bucket < 50 else "cal"
    if group_name in WILD_UNSEEN_FAKE:
        return "test"
    raise ValueError(f"Unknown WildFake group: {group_name}")


def _split_70_10_10_10(digest):
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 80:
        return "val"
    return "cal" if bucket < 90 else "test"


def plan_paired(frame, paired_scenes=2400):
    """Build deterministic scene-locked splits from Paired-v2 manifest."""
    expected_gens = PAIRED_DEV | PAIRED_UNSEEN
    if (frame.groupby("source_real_id").split.nunique().max() != 1
            or frame.sha256.duplicated().any() or frame.image_id.duplicated().any()
            or frame.isna().any().any() or set(frame.split) != {"train", "val", "test"}
            or set(frame.generator) != expected_gens
            or not frame.label.eq(frame.generator.ne("real").astype(int)).all()):
        raise ValueError("Unexpected Paired-v2 split, class or ID")
    if not frame.groupby("source_real_id").generator.nunique().eq(7).all():
        raise ValueError("Missing generator pairing in Paired-v2")

    work = frame.copy()
    if paired_scenes is not None:
        if work.source_real_id.str.match(r"^real_\d{6}$").all():
            cutoff = f"real_{int(paired_scenes):06d}"
            work = work[work.source_real_id <= cutoff].copy()
        else:
            keep_ids = sorted(work.source_real_id.unique())[:int(paired_scenes)]
            work = work[work.source_real_id.isin(keep_ids)].copy()

    val_ids = work.loc[work.split == "val", "source_real_id"].unique()
    ordered = sorted(val_ids, key=lambda key: hashlib.sha256(key.encode()).digest())
    work.loc[work.source_real_id.isin(ordered[::2]), "split"] = "cal"

    parts = []
    for split in ("train", "val", "cal", "test"):
        allowed = expected_gens if split == "test" else PAIRED_DEV
        parts.append(work[(work.split == split) & work.generator.isin(allowed)])
    work = pd.concat(parts, ignore_index=True)
    work["group"] = "pair/" + work.source_real_id
    work["path"] = "paired-v2/" + work.sha256 + ".png"
    return work.set_index("image_id")


def _validate_image_bytes(raw, min_side=256):
    if not raw or len(raw) > 20_000_000:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as im:
            ext = ALLOWED_FORMATS.get(im.format)
            if (not ext or min(im.width, im.height) < min_side
                    or im.width * im.height > 24_000_000 or getattr(im, "n_frames", 1) != 1):
                return None
            return im.format, im.width, im.height, ext
    except Exception:
        return None


class _RangeFile(io.RawIOBase):
    def __init__(self, session, url, size):
        self.session, self.url, self.size, self.pos = session, url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        if pos < 0:
            raise OSError("Seek before start")
        self.pos = pos
        return pos

    def readinto(self, target):
        n = min(len(target), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(2):
            resp = self.session.get(
                self.url,
                headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"},
                timeout=(10, 30),
            )
            if resp.status_code == 429 and attempt == 0:
                time.sleep(1.5)
                continue
            resp.raise_for_status()
            data = resp.content
            target[:len(data)] = data
            self.pos += len(data)
            return len(data)
        return 0


def _shard_overlaps_scenes(session, repo, name, min_scene, max_scene):
    """Fast Range-request Parquet footer check to skip out-of-range shards."""
    import pyarrow.parquet as pq

    url = f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[repo]}/{name}"
    try:
        head = None
        for attempt in range(2):
            head = session.head(url, allow_redirects=True, timeout=(10, 20))
            if head.status_code == 429 and attempt == 0:
                time.sleep(1.5)
                continue
            break
        if head is None or head.status_code >= 400 or head.headers.get("Accept-Ranges") != "bytes":
            return True
        size = int(head.headers.get("Content-Length", "0"))
        if size <= 0:
            return True
        pf = pq.ParquetFile(io.BufferedReader(_RangeFile(session, head.url, size), buffer_size=65536))
        for rg_idx in range(pf.num_row_groups):
            rg = pf.metadata.row_group(rg_idx)
            for col_idx in range(rg.num_columns):
                col = rg.column(col_idx)
                if col.path_in_schema == "source_real_id" and col.statistics and col.statistics.has_min_max:
                    lo = str(col.statistics.min)
                    hi = str(col.statistics.max)
                    if hi < min_scene or lo > max_scene:
                        return False
                    return True
    except Exception:
        return True
    return True


def _write_atomic_bytes(dest, raw):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(raw)
    part.replace(dest)


def _stage_paired_shard(session, data, cache, plan_subset, name, min_scene, max_scene, skip_range_check=False):
    import pyarrow.parquet as pq

    receipt = cache / "receipts" / (Path(name).name + ".json")
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if not saved.get("skipped") and all((data / rec["path"]).is_file() for rec in saved.get("rows", {}).values()):
            return saved
        if saved.get("skipped") and not skip_range_check:
            return saved

    if not skip_range_check and not _shard_overlaps_scenes(session, PAIRED, name, min_scene, max_scene):
        out = dict(skipped=True, rows={})
        receipt.parent.mkdir(parents=True, exist_ok=True)
        save_atomic(receipt, out)
        return out

    rows = {}
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        path = download_pool_file(session, PAIRED, name, Path(scratch))
        columns = ["image_id", "source_real_id", "generator", "source_dataset", "label", "image"]
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=columns):
                for item in batch.to_pylist():
                    key = item["image_id"]
                    if key not in plan_subset.index:
                        continue
                    expected = plan_subset.loc[key]
                    raw = item["image"]
                    digest = hashlib.sha256(raw).hexdigest()
                    if (item["source_real_id"] != expected.source_real_id
                            or item["generator"] != expected.generator
                            or int(item["label"]) != int(expected.label)
                            or digest != expected.sha256):
                        raise ValueError(f"Shard mismatch for {key}")
                    meta = _validate_image_bytes(raw, min_side=256)
                    if meta is None:
                        continue
                    fmt, width, height, ext = meta
                    target = data / expected.path
                    if not target.is_file() or target.stat().st_size != len(raw):
                        _write_atomic_bytes(target, raw)
                    source_name = (
                        "camera/paired_" + str(item["source_dataset"]).strip().lower()
                        if expected.generator == "real"
                        else str(expected.generator).lower()
                    )
                    rows[key] = dict(
                        path=expected.path,
                        label=int(expected.label),
                        source=source_name,
                        group=expected.group,
                        split=expected.split,
                        sha256=digest,
                        format=fmt,
                        width=width,
                        height=height,
                        size=len(raw),
                    )
    out = dict(skipped=False, rows=rows)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(receipt, out)
    return out


def _download_wild_manifest(session, cache):
    path = cache / REVISIONS[WILD] / "manifest.csv"
    if path.is_file():
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{WILD}/resolve/{REVISIONS[WILD]}/manifest.csv"
    for attempt in range(4):
        try:
            resp = session.get(url, timeout=(15, 60))
            resp.raise_for_status()
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
            return pd.read_csv(path)
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def _stage_wild_shard(session, data, cache, shard_idx, wanted_paths, min_needed_by_group):
    import pyarrow.parquet as pq

    name = f"data/train-{shard_idx:05d}-of-00010.parquet"
    receipt = cache / "receipts" / f"wild-{shard_idx:05d}.json"
    wanted_groups = {g for g, _ in wanted_paths}
    wanted_hash = hashlib.sha256(json.dumps(sorted(wanted_paths)).encode()).hexdigest()

    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        cached = [
            rec for rec in saved.get("rows", [])
            if rec.get("wild_group") in wanted_groups
            and min(rec.get("width", 0), rec.get("height", 0)) >= 256
            and (data / rec["path"]).is_file()
        ]
        counts = {}
        for rec in cached:
            counts[rec["wild_group"]] = counts.get(rec["wild_group"], 0) + 1
        if saved.get("wanted_hash") == wanted_hash and all(
            (data / rec["path"]).is_file() for rec in saved.get("rows", [])
        ):
            return cached
        if cached and all(counts.get(grp, 0) >= min_needed_by_group.get(grp, 0) for grp in wanted_groups):
            return cached

    rows = []
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        path = download_pool_file(session, WILD, name, Path(scratch))
        columns = ["split", "group", "source_path", "image_bytes"]
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=columns):
                for item in batch.to_pylist():
                    sp = str(item["source_path"])
                    grp = str(item["group"])
                    if (grp, sp) not in wanted_paths:
                        continue
                    raw = item["image_bytes"]
                    meta = _validate_image_bytes(raw, min_side=256)
                    if meta is None:
                        continue
                    fmt, width, height, ext = meta
                    digest = hashlib.sha256(raw).hexdigest()
                    is_fake = item["split"] == "fake"
                    label = 1 if is_fake else 0
                    rel_path = f"wildfake-v1/{grp}/{digest}{ext}"
                    target = data / rel_path
                    if not target.is_file() or target.stat().st_size != len(raw):
                        _write_atomic_bytes(target, raw)
                    source_name = f"wild_{grp.lower()}" if is_fake else f"camera/wild_{grp.lower()}"
                    rows.append(dict(
                        path=rel_path,
                        label=label,
                        source=source_name,
                        wild_group=grp,
                        group=f"wild/{digest}",
                        sha256=digest,
                        format=fmt,
                        width=width,
                        height=height,
                        size=len(raw),
                    ))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(receipt, dict(wanted_hash=wanted_hash, rows=rows))
    return rows


def _fetch_archive(session, url, dest_zip):
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    part = dest_zip.with_suffix(dest_zip.suffix + ".part")
    if shutil.which("wget") is not None:
        try:
            subprocess.run(["wget", "-q", "-c", "-O", str(part), url], check=True)
            part.replace(dest_zip)
            return dest_zip
        except subprocess.SubprocessError:
            pass
    for attempt in range(4):
        try:
            with session.get(url, stream=True, timeout=(15, 120)) as resp:
                resp.raise_for_status()
                with part.open("wb") as dst:
                    for chunk in resp.iter_content(1024 * 1024):
                        dst.write(chunk)
            part.replace(dest_zip)
            return dest_zip
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def _stage_zip_real_pool(session, data, cam_root, name, url, source_name, limit, split_fn):
    receipt = cam_root / "receipts" / f"{name}.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        rows = saved.get("rows", [])
        if rows and all((data / rec["path"]).is_file() for rec in rows):
            return rows

    print(f"Staging {source_name}...", flush=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=cam_root) as scratch:
        zpath = _fetch_archive(session, url, Path(scratch) / f"{name}.zip")
        with zipfile.ZipFile(zpath) as zf:
            members = [
                m for m in zf.infolist()
                if not m.is_dir() and Path(m.filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            ]
            members.sort(key=lambda m: hashlib.sha256(m.filename.encode()).hexdigest())
            for m in members:
                if limit is not None and len(rows) >= limit:
                    break
                raw = zf.read(m)
                meta = _validate_image_bytes(raw, min_side=320)
                if meta is None:
                    continue
                fmt, width, height, ext = meta
                digest = hashlib.sha256(raw).hexdigest()
                rel_path = f"real-camera-v1/{name}/{digest}{ext}"
                target = data / rel_path
                if not target.is_file() or target.stat().st_size != len(raw):
                    _write_atomic_bytes(target, raw)
                rows.append(dict(
                    path=rel_path,
                    label=0,
                    source=source_name,
                    group=f"cam/{digest}",
                    split=split_fn(digest),
                    sha256=digest,
                    format=fmt,
                    width=width,
                    height=height,
                    size=len(raw),
                ))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(receipt, dict(rows=rows))
    print(f"Staged {source_name}: {len(rows):,} images", flush=True)
    return rows


def _stage_unsplash_pool(session, data, cam_root, limit=1000, workers=24):
    receipt = cam_root / "receipts" / "unsplash_jpg.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        rows = saved.get("rows", [])
        if len(rows) >= min(500, limit) and all((data / rec["path"]).is_file() for rec in rows):
            return rows

    print("Staging camera/unsplash_jpg...", flush=True)
    with tempfile.TemporaryDirectory(dir=cam_root) as scratch:
        zpath = _fetch_archive(session, UNSPLASH_LITE_URL, Path(scratch) / "unsplash-lite.zip")
        with zipfile.ZipFile(zpath) as zf:
            tsv = next(n for n in zf.namelist() if n.endswith("photos.tsv000") or n.endswith("photos.csv000"))
            photos = pd.read_csv(
                zf.open(tsv),
                sep="\t" if tsv.endswith("tsv000") else ",",
                dtype=str,
                keep_default_na=False,
                quoting=csv.QUOTE_NONE,
                on_bad_lines="skip",
            )
    if "exif_camera_make" in photos.columns:
        photos = photos[photos.exif_camera_make.str.strip() != ""]
    photos = photos[photos.photo_image_url.str.startswith("http")].sample(frac=1.0, random_state=42)
    urls = [
        f"{u}{'&' if '?' in u else '?'}w=1280&q=90&fm=jpg"
        for u in photos.photo_image_url.tolist()[:limit + 500]
    ]

    def fetch_one(url):
        try:
            resp = session.get(url, headers={"User-Agent": "verity-research/1.0"}, timeout=(10, 25))
            if resp.status_code != 200:
                return None
            raw = resp.content
            meta = _validate_image_bytes(raw, min_side=512)
            if meta is None or meta[0] != "JPEG":
                return None
            fmt, width, height, ext = meta
            digest = hashlib.sha256(raw).hexdigest()
            rel_path = f"real-camera-v1/unsplash_jpg/{digest}{ext}"
            target = data / rel_path
            if not target.is_file() or target.stat().st_size != len(raw):
                _write_atomic_bytes(target, raw)
            return dict(
                path=rel_path,
                label=0,
                source="camera/unsplash_jpg",
                group=f"cam/{digest}",
                split=_split_70_10_10_10(digest),
                sha256=digest,
                format=fmt,
                width=width,
                height=height,
                size=len(raw),
            )
        except Exception:
            return None

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_start in range(0, len(urls), 200):
            if len(rows) >= limit:
                break
            batch = urls[batch_start:batch_start + 200]
            for rec in pool.map(fetch_one, batch):
                if rec is not None:
                    rows.append(rec)
                    if len(rows) >= limit:
                        break
    if len(rows) < min(200, limit):
        print(f"Warning: Unsplash returned only {len(rows)} valid JPEGs; continuing with other camera pools.", flush=True)
        if not rows:
            return rows
    receipt.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(receipt, dict(rows=rows))
    print(f"Staged camera/unsplash_jpg: {len(rows):,} images", flush=True)
    return rows


def _stage_real_cameras(session, data, workers=6):
    cam_root = data / "real-camera-v1"
    cam_root.mkdir(parents=True, exist_ok=True)

    def div2k_train_split(digest):
        b = int(digest[:8], 16) % 8
        if b < 6:
            return "train"
        return "val" if b == 6 else "cal"

    rows = []
    rows.extend(_stage_zip_real_pool(
        session, data, cam_root, "coco_val_jpg", COCO_VAL_URL,
        "camera/coco_val_jpg", limit=1800, split_fn=_split_70_10_10_10,
    ))
    rows.extend(_stage_zip_real_pool(
        session, data, cam_root, "div2k_hr", DIV2K_TRAIN_URL,
        "camera/div2k_hr", limit=None, split_fn=div2k_train_split,
    ))
    rows.extend(_stage_zip_real_pool(
        session, data, cam_root, "div2k_valid_hr", DIV2K_VALID_URL,
        "camera/div2k_valid_hr", limit=None, split_fn=lambda _: "test",
    ))
    rows.extend(_stage_unsplash_pool(
        session, data, cam_root, limit=1000, workers=max(16, workers * 4),
    ))
    return rows


def stage(data, paired_scenes=2400, wild_real=700, wild_fake=350, workers=6, stage_cameras=True):
    """Download, verify, deduplicate, and index Paired-v2, >=256px WildFake, and real camera photos."""
    data = Path(data)
    paired_cache = data / "paired-v2"
    wild_cache = data / "wildfake-v1"
    paired_cache.mkdir(parents=True, exist_ok=True)
    wild_cache.mkdir(parents=True, exist_ok=True)

    verified_meta = {}
    all_rows = []
    seen_hashes = set()

    with _session(pool_size=max(24, workers * 4)) as session:
        # 1. Plan & stage Paired-v2 in parallel
        index_file = download_pool_file(session, PAIRED, "manifest.parquet", paired_cache)
        plan = plan_paired(pd.read_parquet(index_file), paired_scenes=paired_scenes)
        min_scene = str(plan.source_real_id.min())
        max_scene = str(plan.source_real_id.max())
        rev = REVISIONS[PAIRED]
        listing = session.get(f"https://huggingface.co/api/datasets/{PAIRED}/revision/{rev}", timeout=(15, 60))
        listing.raise_for_status()
        all_files = sorted(item["rfilename"] for item in listing.json()["siblings"])

        paired_tasks = []
        for source in sorted(PAIRED_DEV | PAIRED_UNSEEN):
            prefix = "real/" if source == "real" else f"data/{source}/"
            shards = [f for f in all_files if f.startswith(prefix) and f.endswith(".parquet")]
            sub_plan = plan[plan.generator == source]
            for name in shards:
                paired_tasks.append((source, name, sub_plan))

        print(f"Staging Paired-v2 ({len(plan):,} rows across {len(paired_tasks)} shards)...", flush=True)
        paired_collected = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_stage_paired_shard, session, data, paired_cache, sub_plan, name, min_scene, max_scene):
                (source, name)
                for source, name, sub_plan in paired_tasks
            }
            for done_count, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                for key, rec in res.get("rows", {}).items():
                    paired_collected[key] = rec
                if done_count % 50 == 0 or done_count == len(futures):
                    print(f"Paired shards checked {done_count}/{len(futures)} ({len(paired_collected):,} rows)", flush=True)

        missing = set(plan.index) - set(paired_collected)
        if missing:
            print(f"Retrying {len(missing)} remaining Paired-v2 rows without range filter...", flush=True)
            for source, name, sub_plan in paired_tasks:
                needed = set(sub_plan.index) & missing
                if not needed:
                    continue
                res = _stage_paired_shard(session, data, paired_cache, sub_plan, name, min_scene, max_scene,
                                          skip_range_check=True)
                for key, rec in res.get("rows", {}).items():
                    paired_collected[key] = rec
                missing = set(plan.index) - set(paired_collected)
                if not missing:
                    break
        if missing:
            raise ValueError(f"Missing {len(missing)} Paired-v2 rows after fallback")

        for key in plan.index:
            rec = paired_collected[key]
            seen_hashes.add(rec["sha256"])
            verified_meta[rec["path"]] = (rec["format"], rec["width"], rec["height"], rec["size"], rec["sha256"])
            all_rows.append({k: rec[k] for k in ("path", "label", "source", "group", "split", "sha256")})

        # 2. Plan & stage >=256px WildFake-Sample in parallel (reusing cached receipts/files)
        if wild_real > 0 or wild_fake > 0:
            wild_df = _download_wild_manifest(session, wild_cache)
            wild_df = wild_df.reset_index(drop=True)
            wild_df["shard"] = wild_df.index // 3000
            all_wild_groups = (
                WILD_UNSEEN_REAL | WILD_TRAIN_REAL | WILD_TRAIN_FAKE | WILD_VAL_CAL_FAKE | WILD_UNSEEN_FAKE
            )
            shard_targets = {s: set() for s in range(10)}
            shard_mins = {s: {} for s in range(10)}
            for grp, sub in wild_df[wild_df.group.isin(all_wild_groups)].groupby("group"):
                is_real = grp in (WILD_UNSEEN_REAL | WILD_TRAIN_REAL)
                quota = int(wild_real if is_real else wild_fake)
                if quota <= 0:
                    continue
                # Filter manifest rows with known width/height >= 256 when available
                eligible = sub[(sub.width >= 256) & (sub.height >= 256)] if {"width", "height"}.issubset(sub.columns) else sub
                take = min(len(eligible), quota + 40)
                ordered = eligible.assign(
                    _ord=eligible.source_path.map(lambda sp: hashlib.sha256(f"{grp}/{sp}".encode()).hexdigest())
                ).sort_values("_ord").head(take)
                for row in ordered.itertuples():
                    s_idx = int(row.shard)
                    shard_targets[s_idx].add((grp, str(row.source_path)))
                for s_idx in ordered.shard.astype(int).unique():
                    n_in_shard = int((ordered.shard.astype(int) == s_idx).sum())
                    shard_mins[s_idx][grp] = max(1, int(min(n_in_shard, quota) * 0.85))

            active_shards = [(s, pts) for s, pts in shard_targets.items() if pts]
            print(f"Staging >=256px WildFake-Sample across {len(active_shards)} shards...", flush=True)
            wild_by_group = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_stage_wild_shard, session, data, wild_cache, s, pts, shard_mins[s]): s
                    for s, pts in active_shards
                }
                for fut in as_completed(futures):
                    for rec in fut.result():
                        wild_by_group.setdefault(rec["wild_group"], []).append(rec)

            for grp in sorted(all_wild_groups):
                is_real = grp in (WILD_UNSEEN_REAL | WILD_TRAIN_REAL)
                quota = int(wild_real if is_real else wild_fake)
                if quota <= 0:
                    continue
                candidates = sorted(wild_by_group.get(grp, []), key=lambda r: r["sha256"])
                kept = 0
                for rec in candidates:
                    if kept >= quota:
                        break
                    if rec["sha256"] in seen_hashes:
                        continue
                    seen_hashes.add(rec["sha256"])
                    split = split_for_wild(grp, rec["sha256"])
                    verified_meta[rec["path"]] = (
                        rec["format"], rec["width"], rec["height"], rec["size"], rec["sha256"]
                    )
                    all_rows.append(dict(
                        path=rec["path"],
                        label=rec["label"],
                        source=rec["source"],
                        group=rec["group"],
                        split=split,
                        sha256=rec["sha256"],
                    ))
                    kept += 1
                if kept < int(quota * 0.85):
                    raise ValueError(f"WildFake shortfall for {grp}: wanted {quota}, got {kept}")

        # 3. Stage high-res native real camera JPEGs and DSLR PNGs
        if stage_cameras:
            for rec in _stage_real_cameras(session, data, workers=workers):
                if rec["sha256"] in seen_hashes:
                    continue
                seen_hashes.add(rec["sha256"])
                verified_meta[rec["path"]] = (
                    rec["format"], rec["width"], rec["height"], rec["size"], rec["sha256"]
                )
                all_rows.append({k: rec[k] for k in ("path", "label", "source", "group", "split", "sha256")})

    table = pd.DataFrame(all_rows)
    return table, verified_meta

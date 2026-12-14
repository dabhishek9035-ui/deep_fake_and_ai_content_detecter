"""Stage the pinned, noncommercial research corpus without keeping duplicate shards."""
import hashlib
import json
from pathlib import Path
import tempfile

import pandas as pd

from training.train_auto import PAIRED, REVISIONS, download_pool_file, save_atomic


TRAIN = {"real", "sd15", "kandinsky22", "pixart_sigma"}
DEVELOPMENT = TRAIN | {"sdxl"}
UNSEEN = {"flux_schnell", "wuerstchen"}
ALLOWED = dict(train=TRAIN, val=DEVELOPMENT, cal=DEVELOPMENT, test=DEVELOPMENT | UNSEEN)


def plan_index(frame):
    """Set aside half of the provided validation scenes for calibration."""
    if (frame.groupby("source_real_id").split.nunique().max() != 1
            or frame.sha256.duplicated().any() or frame.image_id.duplicated().any()
            or frame.isna().any().any() or set(frame.split) != {"train", "val", "test"}
            or set(frame.generator) != ALLOWED["test"]
            or not frame.label.eq(frame.generator.ne("real").astype(int)).all()):
        raise ValueError("Unexpected upstream split, class or ID")
    if not frame.groupby("source_real_id").generator.nunique().eq(7).all():
        raise ValueError("Missing generator pairing")
    frame = frame.copy()
    val_ids = frame.loc[frame.split == "val", "source_real_id"].unique()
    ordered = sorted(val_ids, key=lambda key: hashlib.sha256(key.encode()).digest())
    frame.loc[frame.source_real_id.isin(ordered[::2]), "split"] = "cal"
    frame = pd.concat([frame[(frame.split == split) & frame.generator.isin(allowed)]
                       for split, allowed in ALLOWED.items()], ignore_index=True)
    frame["group"] = "pair/" + frame.source_real_id
    frame["path"] = "paired-v2/" + frame.sha256 + ".png"
    return frame.set_index("image_id")


def stage(data):
    import pyarrow.parquet as pq
    import requests

    data = Path(data)
    cache = data / "paired-v2"
    cache.mkdir(parents=True, exist_ok=True)
    rev = REVISIONS[PAIRED]
    with requests.Session() as session:
        index = download_pool_file(session, PAIRED, "manifest.parquet", cache)
        plan = plan_index(pd.read_parquet(index))
        response = session.get(f"https://huggingface.co/api/datasets/{PAIRED}/revision/{rev}",
                               timeout=(15, 60))
        response.raise_for_status()
        files = sorted(item["rfilename"] for item in response.json()["siblings"])
        real_sources = {}
        for source in sorted(ALLOWED["test"]):
            prefix = "real/" if source == "real" else f"data/{source}/"
            paths = [name for name in files if name.startswith(prefix) and name.endswith(".parquet")]
            remaining = set(plan.index[plan.generator == source])
            for i, name in enumerate(paths, 1):
                if not remaining:
                    break
                if Path(name).name != name[len(prefix):] or "\\" in name:
                    raise ValueError("Unexpected shard path")
                receipt = index.parent / (Path(name).name + ".json")
                done = json.loads(receipt.read_text()) if receipt.exists() else {}
                if not receipt.exists() or not all((data / plan.at[key, "path"]).is_file() for key in done):
                    done = {}
                    # Only one downloaded parquet file is needed at a time.
                    with tempfile.TemporaryDirectory(dir=cache) as scratch:
                        path = download_pool_file(session, PAIRED, name, Path(scratch))
                        columns = ["image_id", "source_real_id", "generator", "source_dataset", "label", "image"]
                        with pq.ParquetFile(path) as parquet:
                            for batch in parquet.iter_batches(batch_size=16, columns=columns):
                                for item in batch.to_pylist():
                                    key = item["image_id"]
                                    if key not in remaining:
                                        continue
                                    row = plan.loc[key]
                                    if (item["source_real_id"] != row.source_real_id or
                                            item["generator"] != row.generator or item["label"] != row.label or
                                            hashlib.sha256(item["image"]).hexdigest() != row.sha256):
                                        raise ValueError(f"Shard mismatch for {key}")
                                    target = data / row.path
                                    part = target.with_suffix(".part")
                                    part.write_bytes(item["image"])
                                    part.replace(target)
                                    done[key] = item["source_dataset"] if source == "real" else source
                    save_atomic(receipt, done)
                remaining.difference_update(done)
                if source == "real":
                    real_sources.update(done)
                if i % 10 == 0:
                    print(f"{source} {i}/{len(paths)}, {len(remaining)} remaining", flush=True)
            if remaining:
                raise ValueError(f"Missing {len(remaining)} expected rows for {source}")
        plan["source"] = plan.generator
        for key, name in real_sources.items():
            plan.at[key, "source"] = "camera/" + name
        return plan.reset_index()

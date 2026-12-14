"""Stage and deduplicate MAGE + RAID text datasets for AI-text detection."""
import csv
import hashlib
import io
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from training.common import download_pool_file, save_atomic


MAGE = "yaful/MAGE"
MAGE_REV = "342663f0a2b775455c023f5d36a1341ff0ec5402"
RAID = "liamdugan/raid"
RAID_REV = "865cac74188466cb0c3b7574a10204007b57a459"
TEXT_REVISIONS = {MAGE: MAGE_REV, RAID: RAID_REV}

RAID_TRAIN_MODELS = {"gpt4", "chatgpt", "llama-chat", "mistral", "mistral-chat", "mpt", "mpt-chat"}
RAID_UNSEEN_MODELS = {"cohere", "cohere-chat"}
RAID_ATTACKS = {"none", "paraphrase", "whitespace", "synonym", "homoglyph"}

_UUID_ROW_RE = re.compile(rb"\n[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12},")


def normalize_text_hash(text: str) -> str:
    norm = " ".join(str(text).split()).strip()
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()


def invert_mage_dataframe(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Invert MAGE labels (upstream 1=human, 0=AI -> Verity 0=human, 1=AI) and verify polarity."""
    work = df[["text", "label", "src"]].dropna().copy()
    work["text"] = work["text"].astype(str).str.strip()
    work = work[work["text"].str.len() >= 40].reset_index(drop=True)
    work["src"] = work["src"].astype(str).str.strip().str.lower()
    raw_label = work["label"].astype(int)
    if not set(raw_label.unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected MAGE labels in {split_name}: {raw_label.unique().tolist()}")
    work["label"] = 1 - raw_label

    human_mask = work["src"].str.endswith("human") | work["src"].eq("human")
    if human_mask.any() and not (work.loc[human_mask, "label"] == 0).all():
        raise ValueError(f"MAGE label polarity mismatch for human rows in {split_name}")
    non_human = ~human_mask
    if non_human.any() and not (work.loc[non_human, "label"] == 1).all():
        raise ValueError(f"MAGE label polarity mismatch for AI rows in {split_name}")

    work["source"] = "mage/" + work["src"]
    work["sha256"] = work["text"].map(normalize_text_hash)
    work["group"] = "mage/" + work["sha256"]
    work["split"] = split_name
    return work[["text", "label", "source", "group", "split", "sha256"]]


def _balanced_sample(df: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
    if target_n is None or len(df) <= target_n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        sub = df[df["label"] == label]
        if sub.empty:
            continue
        per_class = max(1, target_n // 2)
        sources = sorted(sub["source"].unique())
        per_src = max(1, per_class // len(sources))
        taken = []
        leftover = []
        for src in sources:
            grp = sub[sub["source"] == src]
            idx = grp.index.to_numpy()
            perm = rng.permutation(idx)
            k = min(len(perm), per_src)
            taken.append(grp.loc[perm[:k]])
            if len(perm) > k:
                leftover.append(grp.loc[perm[k:]])
        picked = pd.concat(taken, ignore_index=False) if taken else sub.iloc[:0]
        need = per_class - len(picked)
        if need > 0 and leftover:
            pool = pd.concat(leftover, ignore_index=False)
            extra_idx = rng.permutation(pool.index.to_numpy())[:need]
            picked = pd.concat([picked, pool.loc[extra_idx]], ignore_index=False)
        parts.append(picked)
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[:0]
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _session():
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    token = os.environ.get("HF_TOKEN")
    if token:
        sess.headers["Authorization"] = f"Bearer {token}"
    return sess


def _stage_raid_slices(session, cache: Path, per_group_quota: int = 450, seed: int = 42) -> pd.DataFrame:
    """Sample diverse RAID models/attacks across byte offsets without downloading 11.8 GB."""
    out_file = cache / "raid" / f"raid_slice_{per_group_quota}_{seed}.parquet"
    if out_file.is_file():
        return pd.read_parquet(out_file)

    url = f"https://huggingface.co/datasets/{RAID}/resolve/{RAID_REV}/train.csv"
    head = session.head(url, allow_redirects=True, timeout=(15, 20))
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])
    header_bytes = session.get(head.url, headers={"Range": "bytes=0-2048"}, timeout=(15, 20)).content
    header_line = header_bytes.splitlines()[0].decode("utf-8", errors="replace")

    offsets = [0.00, 0.02, 0.04, 0.07, 0.10, 0.14, 0.22, 0.45, 0.72, 0.85, 0.91, 0.96]
    chunk_bytes = 5_000_000
    buckets = {}
    wanted_models = RAID_TRAIN_MODELS | RAID_UNSEEN_MODELS | {"human"}

    print("Sampling liamdugan/raid across byte offsets...", flush=True)
    for frac in offsets:
        start = int(total_size * frac)
        end = min(total_size - 1, start + chunk_bytes - 1)
        resp = session.get(head.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 45))
        if resp.status_code not in (200, 206):
            continue
        raw = resp.content
        if start > 0:
            m = _UUID_ROW_RE.search(raw)
            if m is None:
                continue
            raw = raw[m.start() + 1:]
        else:
            nl = raw.find(b"\n")
            if nl == -1:
                continue
            raw = raw[nl + 1:]
        text_buf = header_line + "\n" + raw.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text_buf))
        for item in reader:
            model = str(item.get("model", "")).strip().lower()
            attack = str(item.get("attack", "")).strip().lower()
            gen = str(item.get("generation", "")).strip()
            if model not in wanted_models or attack not in RAID_ATTACKS or len(gen) < 80:
                continue
            key = (model, attack)
            lst = buckets.setdefault(key, [])
            if len(lst) >= per_group_quota:
                continue
            is_human = model == "human"
            label = 0 if is_human else 1
            if model in RAID_UNSEEN_MODELS:
                split = "unseen_raid"
            elif is_human:
                h = int(normalize_text_hash(gen)[:8], 16) % 100
                split = "train" if h < 70 else ("val" if h < 80 else ("cal" if h < 90 else "test"))
            else:
                h = int(normalize_text_hash(gen)[:8], 16) % 100
                split = "train" if h < 80 else "test"
            src_id = str(item.get("source_id") or normalize_text_hash(gen))
            lst.append(dict(
                text=gen,
                label=label,
                source=f"raid/{model}" if is_human else f"raid/{model}_{attack}",
                group=f"raid/{src_id}",
                split=split,
                sha256=normalize_text_hash(gen),
            ))

    rows = [r for grp_rows in buckets.values() for r in grp_rows]
    df = pd.DataFrame(rows)
    if not df.empty:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_file, index=False)
    print(f"Sampled {len(df):,} RAID texts across {len(buckets)} (model, attack) buckets", flush=True)
    return df


def stage(
    data_dir: Path,
    *,
    train_samples: int = 36000,
    val_samples: int = 4000,
    cal_samples: int = 4000,
    test_samples: int = 6000,
    include_raid: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Download, invert labels, deduplicate, and balance MAGE + RAID splits."""
    data_dir = Path(data_dir)
    mage_dir = data_dir / "mage"
    mage_dir.mkdir(parents=True, exist_ok=True)

    with _session() as session:
        files = {}
        for name in ("train.csv", "valid.csv", "test.csv", "test_ood_set_gpt.csv", "test_ood_set_gpt_para.csv"):
            files[name] = download_pool_file(session, MAGE, name, mage_dir, revisions=TEXT_REVISIONS)

        train_df = invert_mage_dataframe(pd.read_csv(files["train.csv"]), "train")
        valid_raw = invert_mage_dataframe(pd.read_csv(files["valid.csv"]), "val")
        is_cal = valid_raw["sha256"].map(lambda h: int(h[:8], 16) % 2 == 1)
        val_df = valid_raw[~is_cal].copy()
        cal_df = valid_raw[is_cal].copy()
        cal_df["split"] = "cal"

        test_df = invert_mage_dataframe(pd.read_csv(files["test.csv"]), "test")
        ood_gpt4 = invert_mage_dataframe(pd.read_csv(files["test_ood_set_gpt.csv"]), "ood_gpt4")
        ood_para = invert_mage_dataframe(pd.read_csv(files["test_ood_set_gpt_para.csv"]), "ood_gpt4_para")

        raid_df = pd.DataFrame()
        if include_raid:
            try:
                raid_df = _stage_raid_slices(session, data_dir, per_group_quota=450, seed=seed)
            except Exception as exc:
                print(f"Warning: RAID sampling skipped due to {exc}", flush=True)

    # Sample MAGE to target budgets while preserving RAID diversity
    raid_train = raid_df[raid_df.split == "train"] if not raid_df.empty else raid_df
    raid_val = raid_df[raid_df.split == "val"] if not raid_df.empty else raid_df
    raid_cal = raid_df[raid_df.split == "cal"] if not raid_df.empty else raid_df
    raid_test = raid_df[raid_df.split == "test"] if not raid_df.empty else raid_df
    raid_unseen = raid_df[raid_df.split == "unseen_raid"] if not raid_df.empty else raid_df

    mage_train = _balanced_sample(train_df, max(1000, train_samples - len(raid_train)), seed)
    mage_val = _balanced_sample(val_df, max(400, val_samples - len(raid_val)), seed + 1)
    mage_cal = _balanced_sample(cal_df, max(400, cal_samples - len(raid_cal)), seed + 2)
    mage_test = _balanced_sample(test_df, max(600, test_samples - len(raid_test)), seed + 3)

    combined = pd.concat(
        [mage_train, raid_train, mage_val, raid_val, mage_cal, raid_cal, mage_test, raid_test, ood_gpt4, ood_para, raid_unseen],
        ignore_index=True,
    )

    # Global deduplication by normalized SHA-256 and source-group isolation
    combined = combined.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
    # Remove any group that accidentally spans multiple splits (e.g. RAID source_id shared across attacks)
    group_splits = combined.groupby("group")["split"].nunique()
    crossing = set(group_splits[group_splits > 1].index)
    if crossing:
        # Keep each crossing group exclusively in its first observed split
        first_split = combined.groupby("group")["split"].first().to_dict()
        keep_mask = [row.split == first_split[row.group] for row in combined.itertuples()]
        combined = combined[keep_mask].reset_index(drop=True)

    print("Staged text corpus summary:", flush=True)
    print(combined.groupby(["split", "label"]).size().to_string(), flush=True)
    return combined

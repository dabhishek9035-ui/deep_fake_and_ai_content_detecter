"""Shared utilities, metrics, and pinned dataset helpers for Verity training."""
import hashlib
import io
import json
import os
import random
import time

import numpy as np
from PIL import Image
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch


WILD = "buxtcodes/WildFake-Sample"
PAIRED = "Shanmuk4622/ai-detection-dataset-v2"
REVISIONS = {
    WILD: "49aca35c5bd2381a1d7001d68d298c9eba6fdbe2",
    PAIRED: "fcf133e203bb70ed3ec4c6daedf7180b426f72f8",
}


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


def jpeg(image, quality):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as src:
        return src.convert("RGB")


def decision_metrics(y, z):
    p = expit(z)
    automated = (p < 0.30) | (p > 0.70)
    binary_correct = (z >= 0) == y
    return dict(
        auroc=float(roc_auc_score(y, z)),
        nll=float(np.mean(np.logaddexp(0, z) - y * z)),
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
        n_real=int((y == 0).sum()),
        n_fake=int((y == 1).sum()),
    )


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
        by_source[name] = dict(
            label=int(label),
            n=len(idx),
            coverage=flagged + cleared,
            error=cleared if label else flagged,
        )
    pairs = {}
    for fake, positive in pools[1].items():
        for real, negative in pools[0].items():
            classes = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
            pairs[f"{fake} vs {real}"] = float(roc_auc_score(classes, np.r_[positive, negative]))
    worst = min(pairs.values())
    worst_fp = max(v["error"] for v in by_source.values() if v["label"] == 0)
    worst_fn = max(v["error"] for v in by_source.values() if v["label"] == 1)
    coverage = min(v["coverage"] for v in by_source.values())
    score = 0.6 * worst + 0.4 * np.mean(list(pairs.values())) + 0.15 * coverage - 0.5 * (worst_fp + worst_fn)
    return dict(**stats, sources=by_source, pairs=pairs, worst_auc=worst, objective=float(score))


def download_pool_file(session, repo, name, cache, revisions=None):
    import requests
    rev = (revisions or REVISIONS)[repo]
    path = cache / rev / name
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
    tmp = path.with_suffix(".partial")
    for attempt in range(4):
        try:
            print(f"Fetching {name}", flush=True)
            with session.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with tmp.open("wb") as dst:
                    for chunk in response.iter_content(1024 * 1024):
                        dst.write(chunk)
            if name.endswith(".parquet"):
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

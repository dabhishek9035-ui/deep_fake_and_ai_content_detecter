"""Text datasets, symmetric extraction-noise augmentations, and chunk batching."""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from detector.text_extract import extract_stylometrics
from detector.text_model import standardize_style


TEXT_EVAL_VIEWS = ("clean", "pdf_wrap", "short_excerpt")


def _wrap_pdf_lines(text: str, width: int, rng: random.Random, hyphenate: bool = True) -> str:
    lines = []
    for para in text.split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            if not cur:
                cur = w
            elif len(cur) + 1 + len(w) <= width:
                cur = cur + " " + w
            else:
                if hyphenate and len(w) >= 8 and rng.random() < 0.12:
                    cut = len(w) // 2
                    lines.append(cur + " " + w[:cut] + "-")
                    cur = w[cut:]
                else:
                    lines.append(cur)
                    cur = w
        if cur:
            lines.append(cur)
    return "\n".join(lines)


def _normalize_typography(text: str) -> str:
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
    )


def apply_text_eval_view(text: str, view: str) -> str:
    clean = str(text).strip()
    if view == "clean":
        return clean
    if view == "pdf_wrap":
        return _wrap_pdf_lines(clean, 76, random.Random(42), hyphenate=False)
    if view == "short_excerpt":
        words = clean.split()
        if len(words) <= 160:
            return clean
        start = max(0, (len(words) - 160) // 2)
        return " ".join(words[start:start + 160])
    raise ValueError(f"Unknown text evaluation view: {view}")


def augment_text(text: str, rng: random.Random) -> str:
    """Symmetric document-extraction noise applied identically to human and AI texts."""
    out = str(text).strip()
    if rng.random() >= 0.55:
        return out
    words = out.split()
    if len(words) > 140 and rng.random() < 0.50:
        span = rng.randint(80, min(len(words), 420))
        start = rng.randint(0, len(words) - span)
        out = " ".join(words[start:start + span])
    if rng.random() < 0.45:
        out = _normalize_typography(out)
    roll = rng.random()
    if roll < 0.40:
        out = _wrap_pdf_lines(out, rng.randint(65, 86), rng, hyphenate=True)
    elif roll < 0.65:
        # Simulate PPTX/DOCX bulleted/slide formatting
        sents = [s.strip() for s in out.split(". ") if s.strip()]
        if len(sents) >= 3:
            out = "\n".join(f"- {s}." if not s.endswith((".", "!", "?")) else f"- {s}" for s in sents)
    return out


class TextChunkDataset(Dataset):
    """Dataset returning raw text, standardized stylometric features, and binary label."""

    def __init__(self, rows, style_center, style_scale, *, training=False, view="clean", seed=42):
        self.texts = rows["text"].astype(str).tolist()
        self.labels = rows["label"].astype(int).tolist()
        self.style_center = style_center.float()
        self.style_scale = style_scale.float()
        self.training = training
        self.view = view
        self.seed = seed

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        raw = self.texts[index]
        if self.training:
            rng = random.Random(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            text = augment_text(raw, rng)
        else:
            text = apply_text_eval_view(raw, self.view)
        vec, _ = extract_stylometrics(text)
        style_std = standardize_style(torch.from_numpy(vec), self.style_center, self.style_scale)
        return text, style_std, int(self.labels[index])


def make_collate_fn(tokenizer, max_length=512):
    def collate(batch):
        texts, styles, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        return (
            enc["input_ids"],
            enc["attention_mask"],
            torch.stack(styles),
            torch.tensor(labels, dtype=torch.long),
        )
    return collate


def compute_style_stats(rows, weights_tensor):
    vecs = np.stack([extract_stylometrics(str(t))[0] for t in rows["text"].tolist()], axis=0)
    x = torch.from_numpy(vecs).double()
    w = weights_tensor.double()
    w = w / w.sum()
    center = (x.T @ w).float()
    var = (((x - center.double()).square()).T @ w).float()
    scale = var.sqrt().clamp_min(1e-3)
    return center, scale


def text_weights(rows):
    counts = rows.groupby(["label", "source"])["text"].transform("count")
    sources = rows.groupby("label")["source"].transform("nunique")
    return torch.tensor((len(rows) / (2.0 * counts * sources)).to_numpy(dtype=np.float32))

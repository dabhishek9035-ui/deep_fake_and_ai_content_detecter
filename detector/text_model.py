"""Offline-loadable DeBERTa-v3 + stylometric AI text detector."""
import atexit
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch import nn

from .text_extract import MIN_WORDS, extract_stylometrics


TEXT_BACKBONE = "microsoft/deberta-v3-base"
TEXT_PREPROCESS = "deberta-v3-chunk-attn-style-v1"


def standardize_style(x, center, scale):
    return ((x - center) / scale).clamp(-8.0, 8.0)


def _cast_state_float32(state):
    return {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in state.items()}


class TextForensicNet(nn.Module):
    """DeBERTa-v3 transformer with masked attention pooling and stylometric fusion."""

    def __init__(self, config_dict=None, *, pretrained_name=None):
        super().__init__()
        from transformers import AutoModel
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        if pretrained_name is not None:
            self.encoder = AutoModel.from_pretrained(pretrained_name).float()
        elif config_dict is not None:
            cfg_dict = dict(config_dict)
            cfg_cls = CONFIG_MAPPING[cfg_dict["model_type"]]
            config = cfg_cls.from_dict(cfg_dict)
            self.encoder = AutoModel.from_config(config).float()
        else:
            raise ValueError("Provide either config_dict or pretrained_name")

        dim = int(self.encoder.config.hidden_size)
        self.token_attn = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.text_proj = nn.Sequential(nn.Linear(dim * 2, 256), nn.LayerNorm(256), nn.GELU())
        self.style_proj = nn.Sequential(nn.Linear(16, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.30))
        self.classifier = nn.Sequential(
            nn.LayerNorm(304),
            nn.Dropout(0.25),
            nn.Linear(304, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )
        self.aux_text = nn.Linear(256, 1)
        self.aux_style = nn.Linear(48, 1)

    def head_modules(self):
        return (self.token_attn, self.text_proj, self.style_proj, self.classifier, self.aux_text, self.aux_style)

    def forward(self, input_ids, attention_mask, style_feats, *, return_aux=False):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        attn_logits = self.token_attn(hidden).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        attn_pool = (hidden * attn_weights).sum(dim=1)
        t_emb = self.text_proj(torch.cat([mean_pool, attn_pool], dim=1))
        s_emb = self.style_proj(style_feats.float())
        logit = self.classifier(torch.cat([t_emb, s_emb], dim=1)).flatten()
        if return_aux:
            return logit, self.aux_text(t_emb).flatten(), self.aux_style(s_emb).flatten()
        return logit


def pack_tokenizer_files(tokenizer) -> dict[str, bytes]:
    """Serialize all tokenizer assets into a weights_only-safe dict[str, bytes]."""
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.save_pretrained(tmp)
        out = {}
        for path in sorted(Path(tmp).iterdir()):
            if path.is_file():
                out[path.name] = path.read_bytes()
        return out


class TextDetector:
    """Offline single-file AI document/text detector."""

    def __init__(self, path=None, *, bundle=None):
        if bundle is None:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
        if (bundle.get("schema") != 1 or bundle.get("format") != "verity_text"
                or bundle.get("preprocess") != TEXT_PREPROCESS
                or bundle.get("positive_class") != "ai_generated"):
            raise ValueError("Unsupported text detector bundle contract")

        self.backbone = str(bundle.get("backbone", TEXT_BACKBONE))
        self.architecture = f"{self.backbone} + Stylometrics"
        self.data_id = bundle["data_id"]
        self.epoch = bundle.get("selected_epoch")
        self.temperature = float(bundle["temperature"])
        self.offset = float(bundle["offset"])
        if not math.isfinite(self.offset) or not 0.0 < self.temperature < math.inf:
            raise ValueError("Invalid text detector calibration")

        self.style_center = bundle["style_center"].float()
        self.style_scale = bundle["style_scale"].float()
        if (self.style_center.shape != (16,) or self.style_scale.shape != (16,)
                or not self.style_center.isfinite().all() or not self.style_scale.isfinite().all()
                or (self.style_scale <= 0).any()):
            raise ValueError("Invalid stylometric normalization statistics")

        from transformers import AutoTokenizer

        self._tmp_dir = Path(tempfile.mkdtemp(prefix="verity-tok-"))
        atexit.register(shutil.rmtree, self._tmp_dir, True)
        for name, raw in bundle["tokenizer_files"].items():
            target = (self._tmp_dir / Path(name).name).resolve()
            target.write_bytes(raw)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(self._tmp_dir), local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self._tmp_dir), local_files_only=True, use_fast=False
            )

        self.net = TextForensicNet(config_dict=bundle["backbone_config"])
        self.net.encoder.load_state_dict(_cast_state_float32(bundle["encoder_state"]))
        missing, unexpected = self.net.load_state_dict(_cast_state_float32(bundle["head_state"]), strict=False)
        if unexpected or any(not k.startswith("encoder.") for k in missing):
            raise ValueError("Incompatible text detector head state")
        self.net.eval()

    def _build_chunks(self, text: str, max_chunks: int):
        # For very long documents (>50k chars), sample evenly distributed windows so CPU inference stays fast.
        if len(text) > 50_000:
            step = max(1, (len(text) - 3_000) // max(1, max_chunks - 1))
            windows = [text[i:i + 3_000] for i in range(0, len(text), step)][:max_chunks]
            enc = self.tokenizer(
                windows, truncation=True, max_length=512, padding=True, return_tensors="pt"
            )
            return enc["input_ids"], enc["attention_mask"]

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=512,
            stride=64,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        return enc["input_ids"][:max_chunks], enc["attention_mask"][:max_chunks]

    @torch.inference_mode()
    def predict_document(self, text: str, max_chunks: int = 16) -> dict:
        clean = (text or "").strip()
        style_vec, style_diag = extract_stylometrics(clean)
        style_std = standardize_style(torch.from_numpy(style_vec), self.style_center, self.style_scale)

        input_ids, attention_mask = self._build_chunks(clean, max_chunks=max_chunks)
        n_chunks = int(input_ids.shape[0])
        style_batch = style_std.unsqueeze(0).expand(n_chunks, -1)

        logits_t = self.net(input_ids, attention_mask, style_batch)
        chunk_logits = logits_t.cpu().double().numpy()
        if not np.isfinite(chunk_logits).all():
            raise ValueError("Text detector produced non-finite logits")

        chunk_lens = attention_mask.sum(dim=1).cpu().double().numpy().clip(min=1.0)
        weights = chunk_lens / chunk_lens.sum()
        weighted_mean = float((chunk_logits * weights).sum())
        k = max(1, math.ceil(n_chunks * 0.25))
        top_q_mean = float(np.mean(np.sort(chunk_logits)[-k:]))
        doc_logit = 0.65 * weighted_mean + 0.35 * top_q_mean
        doc_prob = float(torch.sigmoid(torch.tensor(doc_logit / self.temperature + self.offset)).item())

        if style_diag["word_count"] < MIN_WORDS:
            verdict = "INCONCLUSIVE_MANUAL_REVIEW"
        elif doc_prob < 0.30:
            verdict = "LIKELY_HUMAN"
        elif doc_prob > 0.70:
            verdict = "LIKELY_AI_GENERATED"
        else:
            verdict = "INCONCLUSIVE_MANUAL_REVIEW"

        chunks = []
        for idx in range(n_chunks):
            c_logit = float(chunk_logits[idx])
            c_prob = float(torch.sigmoid(torch.tensor(c_logit / self.temperature + self.offset)).item())
            preview = self.tokenizer.decode(input_ids[idx], skip_special_tokens=True)[:180].strip()
            chunks.append(dict(
                index=idx + 1,
                token_count=int(chunk_lens[idx]),
                logit=c_logit,
                score=c_prob,
                preview=preview,
            ))

        return dict(
            logit=doc_logit,
            score=doc_prob,
            verdict=verdict,
            chunks=chunks,
            stylometrics=style_diag,
        )

"""Tests for document extraction, stylometrics, /analyze-text API, and DeBERTa text detector."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import docx
import httpx
import numpy as np
from pptx import Presentation
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import DebertaV2Config, PreTrainedTokenizerFast

from detector import api
from detector.text_extract import MIN_WORDS, extract_document, extract_stylometrics
from detector.text_model import TEXT_PREPROCESS, TextDetector, TextForensicNet, pack_tokenizer_files
from training.text import datasets as text_datasets
from training.text.data import TEXT_EVAL_VIEWS, apply_text_eval_view, augment_text


def _minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF with an uncompressed text stream."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _make_docx(paragraphs: list[str]) -> bytes:
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Author"
    table.cell(0, 1).text = "Verified"
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx(slides: list[str]) -> bytes:
    prs = Presentation()
    layout = prs.slide_layouts[1]
    for idx, text in enumerate(slides, 1):
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = f"Slide {idx}"
        slide.placeholders[1].text = text
        slide.notes_slide.notes_text_frame.text = f"Speaker notes for slide {idx}."
    buf = BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    sample_words = (
        "this is a real human written essay about climate science experiments and field observations "
        "carefully measured in laboratory notebooks over many years with clear examples"
    ).split()
    for w in sample_words:
        if w not in vocab:
            vocab[w] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


def _save_tiny_text_bundle(path: Path):
    cfg = DebertaV2Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    net = TextForensicNet(config_dict=cfg.to_dict())
    tokenizer = _tiny_tokenizer()
    full_state = net.state_dict()
    bundle = dict(
        schema=1,
        format="verity_text",
        backbone="tiny-deberta-test",
        backbone_config=cfg.to_dict(),
        tokenizer_files=pack_tokenizer_files(tokenizer),
        preprocess=TEXT_PREPROCESS,
        positive_class="ai_generated",
        selected_epoch=1,
        data_id="test-text-01",
        temperature=1.0,
        offset=0.0,
        style_center=torch.zeros(16, dtype=torch.float32),
        style_scale=torch.ones(16, dtype=torch.float32),
        encoder_state={
            k[len("encoder."):]: v.half() for k, v in full_state.items() if k.startswith("encoder.")
        },
        head_state={
            k: v.float() for k, v in full_state.items() if not k.startswith("encoder.")
        },
    )
    torch.save(bundle, path)


class DocumentExtractionTests(unittest.TestCase):
    def test_extract_formats_and_stylometrics(self):
        sample = (
            "This detailed report summarizes experimental measurements from multiple weather stations across the valley. "
            "Each sensor recorded ambient temperature, wind velocity, relative humidity, and barometric pressure every "
            "ten minutes throughout the winter season for careful verification."
        )
        txt_out, txt_ctx = extract_document(sample.encode("utf-8"), "notes.txt")
        self.assertEqual(txt_ctx["format"], "TXT")
        self.assertGreaterEqual(txt_ctx["word_count"], MIN_WORDS)

        docx_out, docx_ctx = extract_document(_make_docx([sample]), "report.docx")
        self.assertIn("experimental measurements", docx_out)
        self.assertIn("Author | Verified", docx_out)
        self.assertEqual(docx_ctx["format"], "DOCX")

        pptx_out, pptx_ctx = extract_document(_make_pptx([sample]), "deck.pptx")
        self.assertIn("Speaker notes", pptx_out)
        self.assertEqual(pptx_ctx["format"], "PPTX")
        self.assertEqual(pptx_ctx["page_or_slide_count"], 1)

        pdf_out, pdf_ctx = extract_document(_minimal_pdf("Experimental station summary report."), "scan.pdf")
        self.assertIn("Experimental station summary", pdf_out)
        self.assertEqual(pdf_ctx["format"], "PDF")

        vec, diag = extract_stylometrics(txt_out)
        self.assertEqual(vec.shape, (16,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.isfinite(vec).all())
        self.assertEqual(diag["word_count"], txt_ctx["word_count"])

    def test_reject_invalid_and_empty_documents(self):
        with self.assertRaises(ValueError):
            extract_document(b"hello\x00world", "bad.txt")
        with self.assertRaises(ValueError):
            extract_document(_minimal_pdf(""), "empty.pdf")
        with self.assertRaises(ValueError):
            extract_document(b"not an ole2 ppt file", "legacy.ppt")
        with self.assertRaises(ValueError):
            extract_document(b"abc", "archive.zip")


class TextTrainingAndModelTests(unittest.TestCase):
    def test_mage_label_inversion_and_dedup(self):
        import pandas as pd

        df = pd.DataFrame([
            dict(text="Human written paragraph with enough characters to pass length checks easily.", label=1, src="cnn_human"),
            dict(text="AI generated paragraph with enough characters to pass length checks easily.", label=0, src="cnn_gpt4"),
        ])
        out = text_datasets.invert_mage_dataframe(df, "test")
        self.assertEqual(out.loc[out["source"] == "mage/cnn_human", "label"].iloc[0], 0)
        self.assertEqual(out.loc[out["source"] == "mage/cnn_gpt4", "label"].iloc[0], 1)

        bad = pd.DataFrame([
            dict(text="Mislabeled human text long enough for the forty character threshold check.", label=0, src="cnn_human"),
        ])
        with self.assertRaises(ValueError):
            text_datasets.invert_mage_dataframe(bad, "test")

        h1 = text_datasets.normalize_text_hash("Hello   world\n\t!")
        h2 = text_datasets.normalize_text_hash("Hello world !")
        self.assertEqual(h1, h2)

    def test_text_augment_and_offline_reload(self):
        import random

        sample = (
            "This is a real human written essay about climate science experiments and field observations. "
            "Carefully measured in laboratory notebooks over many years with clear examples and details."
        )
        aug = augment_text(sample, random.Random(3))
        self.assertTrue(len(aug) > 20)
        for v in TEXT_EVAL_VIEWS:
            self.assertTrue(len(apply_text_eval_view(sample, v)) > 20)

        with tempfile.TemporaryDirectory() as tmp:
            bundle_path = Path(tmp) / "text_detector.pt"
            _save_tiny_text_bundle(bundle_path)
            det = TextDetector(bundle_path)
            res = det.predict_document(sample)
            self.assertIn("score", res)
            self.assertGreaterEqual(res["score"], 0.0)
            self.assertLessEqual(res["score"], 1.0)
            self.assertGreaterEqual(len(res["chunks"]), 1)
            self.assertIn(res["verdict"], {"LIKELY_HUMAN", "LIKELY_AI_GENERATED", "INCONCLUSIVE_MANUAL_REVIEW"})

            # Check backward gradient flow on TextForensicNet
            tok = det.tokenizer(sample, return_tensors="pt")
            det.net.train()
            logit, aux_t, aux_s = det.net(
                tok["input_ids"], tok["attention_mask"], torch.zeros(1, 16), return_aux=True
            )
            (logit.sum() + aux_t.sum() + aux_s.sum()).backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in det.net.classifier.parameters()))


class TextApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_analyze_text_without_and_with_model(self):
        long_text = (
            "this is a real human written essay about climate science experiments and field observations "
            "carefully measured in laboratory notebooks over many years with clear examples and field notes "
        ) * 3

        with patch.object(api, "bundle_paths", return_value=[]), \
                patch.object(api, "text_bundle_path", return_value=None):
            async with api.lifespan(api.app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api.app), base_url="http://test"
            ) as client:
                h = (await client.get("/health")).json()
                self.assertFalse(h["text_model_loaded"])
                r = (await client.post("/analyze-text", data={"text": long_text})).raise_for_status().json()
                self.assertEqual(r["fusion_mode"], "NO_CALIBRATED_MODULE")
                self.assertEqual(r["verdict"], api.REVIEW)
                self.assertIsNone(r["final_score"])

        with tempfile.TemporaryDirectory() as tmp:
            bundle_path = Path(tmp) / "text_detector.pt"
            _save_tiny_text_bundle(bundle_path)
            with patch.object(api, "bundle_paths", return_value=[]), \
                    patch.object(api, "text_bundle_path", return_value=bundle_path):
                async with api.lifespan(api.app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=api.app), base_url="http://test"
                ) as client:
                    h = (await client.get("/health")).json()
                    self.assertTrue(h["text_model_loaded"])
                    docx_bytes = _make_docx([long_text])
                    res = (
                        await client.post(
                            "/analyze-text",
                            files={"file": ("essay.docx", docx_bytes, "application/octet-stream")},
                        )
                    ).raise_for_status().json()
                    self.assertEqual(res["fusion_mode"], "NEURAL_TEXT")
                    self.assertEqual(res["file_context"]["format"], "DOCX")
                    self.assertEqual(len(res["model_results"]), 1)
                    self.assertEqual(res["document_hash"], hashlib.sha256(docx_bytes).hexdigest())

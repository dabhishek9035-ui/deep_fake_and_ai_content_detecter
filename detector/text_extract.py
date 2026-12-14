"""Document text extraction (.txt, .docx, .pdf, .pptx, .ppt) and stylometric measurements."""
from collections import Counter
from io import BytesIO
import math
from pathlib import Path
import re
import struct

import numpy as np


MAX_TEXT_BYTES = 20_000_000
MAX_TEXT_CHARS = 500_000
MIN_WORDS = 30
TEXT_FORMATS = (".txt", ".docx", ".pdf", ".pptx", ".ppt")

_FUNCTION_WORDS = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her",
    "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up",
    "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time",
    "no", "just", "him", "know", "take", "into", "your", "good", "some", "could", "them", "see",
    "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back",
    "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want",
    "because", "any", "these", "give", "day", "most", "us", "is", "are", "was", "were", "been",
    "has", "had", "does", "did", "while", "where", "however", "moreover", "furthermore", "therefore",
    "although", "though", "since", "through", "between", "such", "each", "many", "much", "very",
})

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")


def _decode_txt(data: bytes) -> tuple[str, int]:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            if "\x00" in text:
                raise ValueError("Text file contains null bytes and appears binary.")
            return text, 1
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode text file.")


def _extract_docx(data: bytes) -> tuple[str, int]:
    import docx

    try:
        document = docx.Document(BytesIO(data))
    except Exception as exc:
        raise ValueError("Invalid or unreadable DOCX file.") from exc
    parts = []
    for para in document.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)
    for table in document.tables:
        for row in table.rows:
            cells = []
            prev = None
            for cell in row.cells:
                val = cell.text.strip()
                if val and val != prev:
                    cells.append(val)
                prev = val
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts), max(1, len(document.paragraphs))


def _extract_pdf(data: bytes) -> tuple[str, int]:
    import pypdf

    try:
        reader = pypdf.PdfReader(BytesIO(data))
    except Exception as exc:
        raise ValueError("Invalid or unreadable PDF file.") from exc
    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise ValueError("Encrypted PDF cannot be inspected without unlocking.")
        except Exception as exc:
            raise ValueError("Encrypted PDF cannot be inspected without unlocking.") from exc
    pages = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(txt)
    if not pages:
        raise ValueError("No extractable text found in PDF (it may be scanned or image-only).")
    return "\n\n".join(pages), len(reader.pages)


def _extract_pptx(data: bytes) -> tuple[str, int]:
    from pptx import Presentation

    try:
        prs = Presentation(BytesIO(data))
    except Exception as exc:
        raise ValueError("Invalid or unreadable PPTX presentation.") from exc
    slides_text = []
    for slide in prs.slides:
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(notes)
        if parts:
            slides_text.append("\n".join(parts))
    return "\n\n".join(slides_text), len(prs.slides)


def _read_ole_stream(data: bytes, target_name: str) -> bytes | None:
    """Minimal pure-Python OLE2 Compound File reader for legacy .ppt streams."""
    if len(data) < 512 or data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return None
    sector_shift = struct.unpack_from("<H", data, 30)[0]
    sector_size = 1 << sector_shift
    if sector_size not in (512, 4096):
        return None
    first_dir_sec = struct.unpack_from("<I", data, 48)[0]
    difat = list(struct.unpack_from("<109I", data, 76))
    fat_sectors = [s for s in difat if s < 0xFFFFFFFC]
    fat = []
    for s in fat_sectors:
        off = (s + 1) * sector_size
        if off + sector_size <= len(data):
            fat.extend(struct.unpack_from(f"<{sector_size // 4}I", data, off))

    def read_chain(start_sec: int, max_bytes: int | None = None) -> bytes:
        out = bytearray()
        sec = start_sec
        visited = set()
        while sec < 0xFFFFFFFC and sec not in visited:
            visited.add(sec)
            off = (sec + 1) * sector_size
            if off + sector_size > len(data):
                break
            out.extend(data[off:off + sector_size])
            if max_bytes is not None and len(out) >= max_bytes:
                break
            if sec >= len(fat):
                break
            sec = fat[sec]
        return bytes(out[:max_bytes]) if max_bytes is not None else bytes(out)

    dir_bytes = read_chain(first_dir_sec)
    for pos in range(0, len(dir_bytes) - 127, 128):
        name_len = struct.unpack_from("<H", dir_bytes, pos + 64)[0]
        if name_len < 2 or name_len > 64:
            continue
        name = dir_bytes[pos:pos + name_len - 2].decode("utf-16-le", errors="ignore")
        obj_type = dir_bytes[pos + 66]
        if obj_type == 2 and name == target_name:
            start_sec = struct.unpack_from("<I", dir_bytes, pos + 116)[0]
            stream_size = struct.unpack_from("<Q", dir_bytes, pos + 120)[0]
            if stream_size > len(data) * 2:
                return None
            return read_chain(start_sec, int(stream_size))
    return None


def _extract_ppt(data: bytes) -> tuple[str, int]:
    if data[:2] == b"PK":
        return _extract_pptx(data)
    stream = _read_ole_stream(data, "PowerPoint Document")
    if stream is None:
        raise ValueError(
            "Could not extract text from legacy .ppt file (it may be encrypted or invalid). "
            "Please convert to .pptx and try again."
        )
    parts = []
    pos = 0
    end = len(stream)
    while pos + 8 <= end:
        ver_inst, rec_type, rec_len = struct.unpack_from("<HHI", stream, pos)
        rec_ver = ver_inst & 0x000F
        if rec_type == 0x0FA0 and pos + 8 + rec_len <= end:
            txt = stream[pos + 8:pos + 8 + rec_len].decode("utf-16-le", errors="ignore").strip()
            if txt:
                parts.append(txt.replace("\r", "\n"))
        elif rec_type == 0x0FA8 and pos + 8 + rec_len <= end:
            txt = stream[pos + 8:pos + 8 + rec_len].decode("cp1252", errors="ignore").strip()
            if txt:
                parts.append(txt.replace("\r", "\n"))
        if rec_ver == 0x000F:
            pos += 8
        else:
            pos += 8 + max(0, rec_len)
    if not parts:
        raise ValueError(
            "No extractable text found in legacy .ppt file (it may be encrypted or image-only). "
            "Please convert to .pptx and try again."
        )
    return "\n\n".join(parts), 1


def extract_document(data: bytes, filename: str) -> tuple[str, dict]:
    """Extract normalized text and context metadata from .txt, .docx, .pdf, .pptx, or .ppt."""
    if not data:
        raise ValueError("Empty document.")
    if len(data) > MAX_TEXT_BYTES:
        raise ValueError("Document exceeds the 20 MB limit.")
    ext = Path(filename or "pasted.txt").suffix.lower()
    if ext not in TEXT_FORMATS:
        raise ValueError(f"Unsupported document format '{ext or 'none'}'. Use {', '.join(TEXT_FORMATS)}.")

    if ext == ".txt":
        raw_text, page_count = _decode_txt(data)
    elif ext == ".docx":
        raw_text, page_count = _extract_docx(data)
    elif ext == ".pdf":
        raw_text, page_count = _extract_pdf(data)
    elif ext == ".pptx":
        raw_text, page_count = _extract_pptx(data)
    else:
        raw_text, page_count = _extract_ppt(data)

    clean = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    if not clean:
        raise ValueError("No readable text found in document.")

    truncated = len(clean) > MAX_TEXT_CHARS
    if truncated:
        clean = clean[:MAX_TEXT_CHARS]

    words = _WORD_RE.findall(clean)
    sentences = [s for s in _SENT_SPLIT_RE.split(clean) if _WORD_RE.search(s)]
    context = dict(
        format=ext.lstrip(".").upper(),
        word_count=len(words),
        char_count=len(clean),
        sentence_count=max(1, len(sentences)) if words else 0,
        page_or_slide_count=int(page_count),
        truncated=bool(truncated),
    )
    return clean, context


def extract_stylometrics(text: str) -> tuple[np.ndarray, dict]:
    """Compute a 16-dimensional stylometric feature vector and readable summary."""
    clean = (text or "").strip()
    words = _WORD_RE.findall(clean)
    n_words = len(words)
    n_chars = max(1, len(clean))

    if n_words == 0:
        vec = np.zeros(16, dtype=np.float32)
        diag = dict(
            word_count=0,
            sentence_count=0,
            avg_word_length=0.0,
            avg_sentence_length=0.0,
            sentence_length_std=0.0,
            lexical_diversity_rttr=0.0,
            bigram_repeat_ratio=0.0,
            punctuation_density=0.0,
        )
        return vec, diag

    word_lens = np.array([len(w) for w in words], dtype=np.float32)
    word_len_mean = float(word_lens.mean())
    word_len_std = float(word_lens.std())

    raw_sents = [s for s in _SENT_SPLIT_RE.split(clean) if _WORD_RE.search(s)]
    if not raw_sents:
        raw_sents = [clean]
    sent_lens = np.array([max(1, len(_WORD_RE.findall(s))) for s in raw_sents], dtype=np.float32)
    n_sents = len(sent_lens)
    sent_len_mean = float(sent_lens.mean())
    sent_len_std = float(sent_lens.std())
    sent_burstiness = float((sent_len_std - sent_len_mean) / (sent_len_std + sent_len_mean + 1e-6))

    lower_words = [w.lower() for w in words]
    counts = Counter(lower_words)
    root_ttr = float(len(counts) / math.sqrt(n_words))
    hapax_ratio = float(sum(1 for c in counts.values() if c == 1) / n_words)

    if n_words >= 2:
        bigrams = list(zip(lower_words[:-1], lower_words[1:]))
        bigram_repeat_ratio = float(1.0 - len(set(bigrams)) / len(bigrams))
    else:
        bigram_repeat_ratio = 0.0

    func_ratio = float(sum(1 for w in lower_words if w in _FUNCTION_WORDS) / n_words)
    punct_count = sum(1 for ch in clean if ch in ".,;:!?\"'()-—–")
    punct_ratio = float(punct_count / n_chars)
    comma_per_sent = float(clean.count(",") / max(1, n_sents))
    formal_punct_ratio = float(sum(clean.count(c) for c in ";:—–-") / n_words)
    digit_ratio = float(sum(1 for ch in clean if ch.isdigit()) / n_chars)
    upper_word_ratio = float(sum(1 for w in words[1:] if any(c.isupper() for c in w)) / max(1, n_words - 1))
    newline_ratio = float(clean.count("\n") / n_chars)
    log_words = float(math.log1p(n_words))

    vec = np.array([
        word_len_mean,
        word_len_std,
        sent_len_mean,
        sent_len_std,
        sent_burstiness,
        root_ttr,
        hapax_ratio,
        bigram_repeat_ratio,
        func_ratio,
        punct_ratio,
        comma_per_sent,
        formal_punct_ratio,
        digit_ratio,
        upper_word_ratio,
        newline_ratio,
        log_words,
    ], dtype=np.float32)

    diag = dict(
        word_count=int(n_words),
        sentence_count=int(n_sents),
        avg_word_length=round(word_len_mean, 3),
        avg_sentence_length=round(sent_len_mean, 2),
        sentence_length_std=round(sent_len_std, 2),
        lexical_diversity_rttr=round(root_ttr, 3),
        bigram_repeat_ratio=round(bigram_repeat_ratio, 4),
        punctuation_density=round(punct_ratio, 4),
    )
    return vec, diag

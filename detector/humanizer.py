"""One optional, offline V2 editor per server process."""
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
import threading
import time

from training.humanizer.rewrite import load_model, rewrite


ROOT = Path(__file__).resolve().parents[1] / "runs" / "humanizer"
MAX_CHARS = 6000
LOG = logging.getLogger("uvicorn.error")


class EditorUnavailable(Exception):
    pass


class EditorBusy(Exception):
    pass


def installed(base, adapter):
    files = ("adapter_config.json", "adapter_model.safetensors", "report.json")
    if not all((adapter / name).is_file() for name in files):
        return "Install the V2 adapter and restart Verity."
    try:
        index = json.loads((base / "model.safetensors.index.json").read_text("utf-8"))
        weights = set(index["weight_map"].values())
        if not weights or not all((base / name).is_file() for name in
                                  (*weights, "config.json", "tokenizer.json", "tokenizer_config.json")):
            raise ValueError
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return "The local Qwen base model is missing or incomplete."
    if any(find_spec(name) is None for name in ("peft", "accelerate", "transformers", "torch")):
        return "Install the humanizer dependencies and restart Verity."
    return None


class Humanizer:
    def __init__(self):
        self.adapter = Path(os.getenv("HUMANIZER_ADAPTER", ROOT / "v2" / "verity-humanizer"))
        self.base = Path(os.getenv("HUMANIZER_BASE", ROOT / "qwen-base"))
        self.lock = threading.Lock()
        self.pipeline = None
        self.problem = installed(self.base, self.adapter)
        self.state = "unavailable" if self.problem else "installed"
        self.runtime = None

    def status(self):
        # Pick up a completed local download without interrupting either detector.
        if self.state == "unavailable" and installed(self.base, self.adapter) is None:
            self.state, self.problem = "installed", None
        return dict(state=self.state, message=self.problem, runtime=self.runtime,
                    version="V2", max_tokens=650, max_chars=MAX_CHARS)

    def _load(self):
        import torch
        cuda = torch.cuda.is_available()
        quantized = cuda and torch.cuda.get_device_properties(0).total_memory < 12 * 1024**3
        if quantized and not find_spec("bitsandbytes"):
            raise EditorUnavailable("Install bitsandbytes to run V2 on this GPU.")
        self.runtime = "CUDA · 4-bit" if quantized else ("CUDA" if cuda else "CPU")
        pipeline = load_model(self.adapter, quantized=quantized, offline=True, base_directory=self.base)
        if pipeline[0].verity_version != 2:
            raise EditorUnavailable("The selected adapter is not a V2 export.")
        return pipeline

    def run(self, text):
        if len(text) > MAX_CHARS:
            raise ValueError("Please use a shorter passage of up to 650 tokens.")
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text or "<|" in text or "\x00" in text:
            raise ValueError("Enter English text without chat control tokens or null characters.")
        if self.status()["state"] == "unavailable":
            raise EditorUnavailable(self.problem)
        # Serialize generation to prevent parallel loads or GPU overcommit.
        if not self.lock.acquire(blocking=False):
            raise EditorBusy("Another rewrite is running. Try again in a moment.")
        started = time.perf_counter()
        try:
            if self.pipeline is None:
                self.state, self.problem = "loading", None
                try:
                    self.pipeline = self._load()
                except Exception as error:
                    LOG.exception("V2 initialization failed")
                    self.state = "failed"
                    self.problem = (str(error) if isinstance(error, EditorUnavailable) else
                                    "The local editor could not load. Check model files and available memory.")
                    raise EditorUnavailable(self.problem) from error
                self.state = "ready"
            try:
                result = rewrite(*self.pipeline, text)
            except ValueError:
                raise
            except Exception as error:
                LOG.error("V2 generation failed (%s)", type(error).__name__)
                raise EditorUnavailable("Rewrite failed. Try a shorter passage.") from error
            return dict(**result, version="V2", total_latency_ms=round((time.perf_counter()-started)*1000))
        finally:
            self.lock.release()

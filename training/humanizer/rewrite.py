"""Run a saved editing adapter locally. Reads a passage from standard input."""
import argparse
import json
from pathlib import Path
import sys

from .data import MODEL, REVISION, SYSTEM, anchors
from .guard import guarded

DEFAULT_STRENGTH = 0.65


def audit(source, candidate):
    """Conservative post-checks. Exact string matches alone cannot certify meaning."""
    warnings = []
    a, b = anchors(source), anchors(candidate)
    warnings += [k for k in a if a[k] != b[k]]
    ratio = len(candidate.split()) / max(1, len(source.split()))
    if not 0.58 <= ratio <= 1.45:
        warnings.append("length")
    if source.count("\n\n") != candidate.count("\n\n"):
        warnings.append("paragraphs")
    return warnings


def load_model(directory, quantized=False, offline=False, strength=None, base_directory=None):
    if strength is not None and not 0 <= strength <= 1:
        raise ValueError("Strength must be between 0 and 1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from .strength import apply_strength
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if (report["model"], report["revision"], report["prompt"]) != (MODEL, REVISION, SYSTEM):
        raise ValueError("This adapter requires a different model or prompt")
    standard = float(report.get("strength", DEFAULT_STRENGTH))
    if not 0 <= standard <= 1:
        raise ValueError("Invalid default strength in adapter report")
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else (torch.float16 if cuda else torch.float32)
    kwargs = {}
    if offline:
        # Hub kernels have their own cache and can require extra downloads even
        # with local model weights. Use PyTorch's built-in operations offline.
        kwargs["use_kernels"] = False
        kwargs["attn_implementation"] = "sdpa"
    if quantized:
        if not cuda:
            raise RuntimeError("The 4-bit option requires CUDA")
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dtype)
    source = base_directory or MODEL
    tok = AutoTokenizer.from_pretrained(source, revision=REVISION, local_files_only=offline, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(source, revision=REVISION, local_files_only=offline,
        device_map={"": 0 if cuda else "cpu"}, dtype=dtype, use_safetensors=True, **kwargs)
    model = PeftModel.from_pretrained(base, str(directory), is_trainable=False).eval()
    model.verity_strength = standard
    model.verity_version = 2 if report.get("parent_sha256") else 1
    apply_strength(model, standard if strength is None else strength)
    return model, tok


def rewrite(model, tokenizer, text):
    from .train import generate
    text = text.strip()
    if not text or "<|" in text:
        raise ValueError("Please supply a nonempty passage without chat control tokens")
    n = len(tokenizer.encode(text, add_special_tokens=False))
    if n > 650:
        raise ValueError("Passage exceeds 650 tokens. Edit one paragraph at a time.")
    candidate = generate(model, tokenizer, [text], max_tokens=min(1024, 2*n+48))[0]
    if getattr(model, "verity_version", 1) >= 2:
        result, issues = guarded(text, candidate)
    else:
        issues = audit(text, candidate)
        result = text if issues else candidate
    return {"text": result, "warnings": issues, "changed": result != text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path("runs/humanizer/verity-humanizer"))
    parser.add_argument("--base", type=Path, help="Local Qwen directory, e.g. runs/humanizer/qwen-base")
    parser.add_argument("--four-bit", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--strength", type=float,
                        help="LoRA scale from 0 to 1. Default 0.65 for V1 and 1.0 for V2.")
    args = parser.parse_args()
    if args.strength is not None and not 0 <= args.strength <= 1:
        parser.error("--strength must be between 0 and 1")
    content = sys.stdin.read().strip()
    if not content:
        parser.error("Provide a passage on standard input")
    result = rewrite(*load_model(args.adapter, args.four_bit, args.offline or bool(args.base),
                                 args.strength, base_directory=args.base), content)
    if result["warnings"]:
        print("Kept original text where checks failed for " + ", ".join(result["warnings"]), file=sys.stderr)
    print(result["text"])


if __name__ == "__main__":
    main()

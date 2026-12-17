"""Check an unpacked adapter and identify generated passages that deserve a closer read."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .data import MODEL, REVISION, SYSTEM
from .rewrite import audit
from .guard import guarded


def inspect(directory):
    from safetensors import safe_open
    import torch
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if not (config["base_model_name_or_path"] == report["model"] == MODEL and
            report["revision"] == REVISION and report["prompt"] == SYSTEM):
        raise ValueError("Adapter, model revision and instructions must match")
    tensors, count = 0, 0
    with safe_open(str(directory / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for key in keys:
            value = f.get_tensor(key)
            if value.ndim != 2 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid weights in {key}")
            if ".lora_A." in key:
                if value.size(0) != config["r"] or key.replace(".lora_A.", ".lora_B.") not in keys:
                    raise ValueError(f"Invalid rank or missing B weights for {key}")
            elif ".lora_B." in key:
                if value.size(1) != config["r"] or not torch.count_nonzero(value):
                    raise ValueError(f"Missing update to {key}")
            else:
                raise ValueError(f"Unexpected tensor {key}")
            count += value.numel()
            tensors += 1
    if not count:
        raise ValueError("Empty adapter")
    return {"tensors": tensors, "parameters": count, "selected_step": report["selected_step"]}


def embeddings(texts, offline):
    import torch
    from transformers import AutoTokenizer, AutoModel
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=offline)
    model = AutoModel.from_pretrained(name, local_files_only=offline, use_safetensors=True).eval()
    rows = []
    with torch.inference_mode():
        for i in range(0, len(texts), 12):
            encoded = tok(texts[i:i+12], padding=True, truncation=True, max_length=256, return_tensors="pt")
            hidden = model(**encoded).last_hidden_state.float()
            mask = encoded.attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            rows.append(torch.nn.functional.normalize(pooled, dim=1))
    return torch.cat(rows)


def review(directory, semantic=False, offline=False):
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    summary = {"adapter_check": inspect(directory)}
    cases = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    v2 = "v2" in cases[0]
    columns = ["v1_default", "v1_full", "v2"] if v2 else ["base", "adapter"]
    sources = [r["src"] for r in cases]
    values = {k: [r[k]["output"] for r in cases] for k in columns}
    if semantic:
        vectors = embeddings(sources + [s for name in columns for s in values[name]], offline)
        baseline, *groups = vectors.chunk(1 + len(columns))
        similarities = {k: (baseline * g).sum(1).tolist() for k,g in zip(columns,groups)}
    for name in columns:
        flags = []
        for i, (src, out) in enumerate(zip(sources, values[name])):
            if v2:
                record = cases[i][name]
                checked, reasons = guarded(src, record["raw"])
                if out != checked or reasons != record["issues"]:
                    raise ValueError("Guard mismatch at case " + str(i))
                if record.get("nli_min",1) < 0.5:
                    reasons.append("low bidirectional entailment")
                if cases[i].get("target","").lower() in out.lower() and "target" in cases[i]:
                    reasons.append("wordy phrase retained")
            else:
                reasons = audit(src, out)
            if semantic and (not math.isfinite(similarities[name][i]) or similarities[name][i] < 0.82):
                reasons.append("review meaning")
            if not out.strip() or out == src and cases[i]["task"] == "edit":
                reasons.append("missed edit")
            if out != src and cases[i]["task"] == "keep":
                reasons.append("unnecessary edit")
            if reasons:
                flags.append({"case": i, "checks": reasons})
        summary[name] = {"review": flags, "examples": len(cases)}
        if semantic:
            changed = [s for s, a, b in zip(similarities[name], sources, values[name]) if a != b]
            summary[name].update(mean_cosine=round(mean(similarities[name]), 4),
                                 mean_cosine_changed=round(mean(changed), 4) if changed else None,
                                 changed=len(changed))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--semantic", action="store_true", help="Also compare MiniLM sentence embeddings.")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(review(args.directory, args.semantic, args.offline), indent=2))

"""Single-GPU LoRA fine-tuning and paired evaluation. No private data or API key needed."""
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import transformers
import peft
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model

if __package__:
    from .data import MODEL, REVISION, SEED, ATTRIBUTION, SOURCES, SYSTEM, anchors, build, canonical, digest
else:
    from data import MODEL, REVISION, SEED, ATTRIBUTION, SOURCES, SYSTEM, anchors, build, canonical, digest

# Handwritten challenge cases are independent of training and checkpoint selection.
PROBES = [
    ("keep", "I left my keys on the counter. Can you bring them when you come over?"),
    ("keep", "The last train leaves at 9:15. If we miss it, we'll have to take the bus."),
    ("keep", "I liked the first draft better. The joke landed, and the ending surprised me."),
    ("keep", "Mira said, “Keep the receipt.” I put it in my coat pocket."),
    ("edit", "In the event that you have any questions regarding the invoice, please do not hesitate to reach out to me."),
    ("edit", "It is important to note that the review may take up to 12 days. Approval is not guaranteed."),
    ("edit", "Due to the fact that the weather was bad, we made the decision to postpone our hike until Friday."),
    ("edit", "At the present time, we are not in a position to confirm whether the 16 samples will arrive by June 2."),
    ("edit", "I would like to take this opportunity to express my appreciation for all of your help with the move."),
    ("edit", "The following is a brief update regarding the repairs. The team has completed the work on Level 3. "
             "However, it is worth mentioning that the west lift will remain closed until 4 p.m.\n\n"
             "In the event that you need help with deliveries, please contact Aruna at the front desk."),
    ("edit", "In the course of our conversation, Sam said, “Leave it as it is.” As a result, I made no changes."),
    ("edit", "For the purpose of reviewing the proposal, please visit https://example.org/draft and refer to section 7."),
]


def prompt(tok, text):
    chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def encode(tok, row, limit=1280):
    prefix = tok.encode(prompt(tok, row["src"]), add_special_tokens=False)
    answer = tok.encode(row["tgt"], add_special_tokens=False) + [tok.eos_token_id]
    if len(prefix) + len(answer) > limit:
        return None  # Never truncate a target and teach omissions.
    return prefix + answer, [-100] * len(prefix) + answer


def collate(items, pad, device):
    n = max(len(x) for x, _ in items)
    ids = [x + [pad] * (n - len(x)) for x, _ in items]
    labels = [y + [-100] * (n - len(y)) for _, y in items]
    masks = [[1] * len(x) + [0] * (n - len(x)) for x, _ in items]
    return {k: torch.tensor(v, dtype=torch.long, device=device)
            for k, v in [("input_ids", ids), ("labels", labels), ("attention_mask", masks)]}


def batches(items, budget, rng):
    items = sorted(items, key=lambda pair: len(pair[0]))
    result, packet = [], []
    for pair in items:
        if packet and (len(packet) >= 16 or (len(packet)+1)*len(pair[0]) > budget):
            result.append(packet)
            packet = []
        packet.append(pair)
    if packet:
        result.append(packet)
    rng.shuffle(result)
    return result


def with_adapter(base):
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return get_peft_model(base, cfg)


@torch.inference_mode()
def loss_on(model, batch_list, tok):
    model.eval()
    total = count = 0
    for packet in batch_list:
        inputs = collate(packet, tok.pad_token_id, model.device)
        n = int((inputs["labels"] != -100).sum())
        total += float(model(**inputs, use_cache=False).loss) * n
        count += n
    return total / count


@torch.inference_mode()
def generate(model, tok, texts, max_tokens=196):
    model.eval()
    batch = tok([prompt(tok, t) for t in texts], return_tensors="pt",
                padding=True, add_special_tokens=False).to(model.device)
    result = model.generate(**batch, do_sample=False, use_cache=True,
                            pad_token_id=tok.pad_token_id, max_new_tokens=max_tokens)
    outputs = result[:, batch["input_ids"].size(1):]
    return [s.strip() for s in tok.batch_decode(outputs, skip_special_tokens=True)]


def evaluate_edit(src, output, reference=None):
    mismatch = [k for k, v in anchors(src).items() if anchors(output)[k] != v]
    ratio = len(output.split()) / max(1, len(src.split()))
    value = {"changed": src.strip() != output.strip(), "anchor_changes": mismatch,
             "length_ratio": round(ratio, 3), "nonempty": bool(output.strip())}
    if reference:
        # Score edits, excluding words shared with the input. A pure copy gets 0.
        def diff(text):
            a, b = Counter(canonical(src).split()), Counter(canonical(text).split())
            return Counter({(k, word): n for k, counts in [("+", b-a), ("-", a-b)]
                            for word, n in counts.items()})
        a, b = diff(reference), diff(output)
        value["edit_f1"] = round(2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values())), 4)
    return value


def compare(model, tok, test):
    cases = [{"task": kind, "src": text} for kind, text in PROBES]
    for task in ("modern", "clarity", "coherence", "gec"):
        cases += [r for r in test if r["task"] == task and len(r["tgt"].split()) < 85][:6]
    cases.sort(key=lambda row: len(row["src"]))
    stats = {}
    for name in ("base", "adapter"):
        print("Evaluating", name, len(cases), flush=True)
        with model.disable_adapter() if name == "base" else nullcontext():
            for i in range(0, len(cases), 6):
                group = cases[i:i+6]
                outputs = generate(model, tok, [r["src"] for r in group])
                for row, result in zip(group, outputs):
                    row[name] = {"output": result, **evaluate_edit(row["src"], result, row.get("tgt"))}
        def mean(values):
            return round(sum(values) / max(1, len(values)), 5)
        stats[name] = {
            "n": len(cases),
            "anchors_preserved": mean([bool(r[name]["nonempty"] and not r[name]["anchor_changes"]) for r in cases]),
            "false_edit_rate": mean([r[name]["changed"] for r in cases if r["task"] == "keep"]),
            "unedited_stiff_rate": mean([not r[name]["changed"] for r in cases if r["task"] == "edit"]),
            "reference_edit_f1": mean([r[name]["edit_f1"] for r in cases if "tgt" in r]),
        }
        print(name, stats[name], flush=True)
    return stats, cases


def train(root):
    started = time.monotonic()
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    if not re.search(r"\b(A100|L4)\b", gpu):
        raise RuntimeError(f"Select an A100 or L4 GPU in Colab. Received {gpu}.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "verity-humanizer"
    if out.exists():
        raise FileExistsError("Choose a new output folder to keep the previous run.")
    print("GPU", gpu, "torch", torch.__version__, "transformers", transformers.__version__,
          "peft", peft.__version__, flush=True)
    transformers.set_seed(SEED)
    rng = random.Random(SEED)
    parts = build(root / "data")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    def tokenize(rows):
        return [ex for row in rows if (ex := encode(tok, row)) is not None]
    train_rows, val_rows, test_rows = [tokenize(parts[k]) for k in ("train", "val", "test")]
    budget = 3200 if "A100" in gpu else 1500
    packets = batches(train_rows, budget, rng)
    val_batches = batches(val_rows, budget, rng)
    test_batches = batches(test_rows, budget, rng)
    print(f"{len(train_rows)} train, {len(val_rows)} validation, {len(test_rows)} test. "
          f"{len(packets)} updates. Loading {MODEL}.", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0},
        use_safetensors=True, attn_implementation="sdpa",
    )
    model = with_adapter(base)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    learning_rate = 7e-5
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01, fused=True)
    schedule = transformers.get_cosine_schedule_with_warmup(opt, max(2, len(packets)//12), len(packets))
    report = {
        "model": MODEL, "revision": REVISION, "gpu": gpu, "seed": SEED, "sources": SOURCES,
        "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__, "peft": peft.__version__},
        "prompt": SYSTEM, "lr": learning_rate, "updates": len(packets), "token_budget": budget,
        "splits": {k: dict(Counter(r["task"] for r in v)) for k, v in parts.items()},
        "split_hash": digest(json.dumps(parts, sort_keys=True)), "encoded_rows": [len(train_rows), len(val_rows), len(test_rows)],
        "validation_loss": {},
    }
    out.mkdir()
    (out / "SOURCES.txt").write_text(ATTRIBUTION, encoding="utf-8")
    def save_report():
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    val_base = loss_on(model, val_batches, tok)
    report["validation_loss"]["base"] = val_base
    print("Base validation loss", val_base, flush=True)
    best = math.inf
    for step, packet in enumerate(packets, 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(**collate(packet, tok.pad_token_id, model.device), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 10 == 0:
            print(f"Step {step}/{len(packets)} loss {float(loss.detach()):.4f} "
                  f"elapsed {time.monotonic()-started:.0f}s", flush=True)
        if step in (len(packets)//2, len(packets)):
            val = loss_on(model, val_batches, tok)
            report["validation_loss"][step] = val
            if val < best:
                best = val
                report["selected_step"] = step
                model.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
            save_report()
            print("Validation", step, val, "best", best, flush=True)
    del opt, schedule, loss
    # Reload the actual exported weights before scoring the untouched test examples.
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
    state = load_peft_weights(str(out), device="cpu")
    loaded = set_peft_model_state_dict(model, state)
    if loaded.unexpected_keys or any("lora_" in k for k in loaded.missing_keys):
        raise RuntimeError("Adapter failed to reload")
    model.gradient_checkpointing_disable()
    with model.disable_adapter():
        report["test_loss_base"] = loss_on(model, test_batches, tok)
    report["test_loss_adapter"] = loss_on(model, test_batches, tok)
    report["metrics"], cases = compare(model, tok, parts["test"])
    report["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated()/2**30, 2)
    report["elapsed_s"] = round(time.monotonic()-started, 1)
    report["status"] = "candidate for review, not deployed"
    save_report()
    (out / "comparison.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = shutil.make_archive(str(out), "zip", root, out.name)
    print("Exported", archive, Path(archive).stat().st_size, "bytes", flush=True)
    return archive


if __name__ == "__main__":
    train("runs/humanizer")

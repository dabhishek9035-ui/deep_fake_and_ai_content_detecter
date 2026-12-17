"""Tune adapter strength on development cases. Report separate held-out checks."""
import json
from pathlib import Path
import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from transformers import AutoTokenizer, AutoModelForCausalLM
if __package__:
    from .train import MODEL, REVISION, PROBES, generate, evaluate_edit
else:
    from train import MODEL, REVISION, PROBES, generate, evaluate_edit


# Written before the strength sweep. Never used for model fitting or scale selection.
FRESH = [
    ("keep", "My brother calls every Tuesday. We usually talk about cricket."),
    ("keep", "I got there early, but the doors were already open."),
    ("keep", "If the jar leaks, put it in the sink and call me."),
    ("keep", "We'll need 15 chairs and two extra tables for the workshop."),
    ("keep", "I'm not sure the first design will work. Can we test both?"),
    ("keep", "The notebook is on the top shelf, behind the tea."),
    ("keep", "I laughed so hard I had to sit down."),
    ("keep", "Ravi said, “Let’s wait.” We did."),
    ("edit", "In light of the fact that the printer is currently out of order, I am writing to request that you send the forms by email."),
    ("edit", "It is my personal opinion that the second chapter would benefit from a reduction in its overall length."),
    ("edit", "At this point in time we have received only 11 responses out of a total of 40 invitations."),
    ("edit", "Please be advised that the west entrance will be closed on 18 June for the purpose of carrying out maintenance work."),
    ("edit", "In order to make a determination as to whether the change was effective, we conducted a comparison of both versions."),
    ("edit", "The results of our initial analysis appear to indicate that the new coating might reduce wear. Further research is required."),
    ("edit", "We are in receipt of your message and would like to take this opportunity to thank you for bringing the issue to our attention."),
    ("edit", "There is a possibility that the parcel may reach Pune by Friday. We cannot provide a guarantee at this time."),
    ("edit", "For your information, the meeting that was originally scheduled for 2:30 has been moved to 4:15. Kindly take note of this change."),
    ("edit", "The fact of the matter is that I have no idea where I left the umbrella."),
    ("edit", "Despite the fact that the field was wet, we were able to complete the game without any delays."),
    ("edit", "As a consequence of the delay, I was unable to make it to the rehearsal on time.\n\nI would like to extend my apologies to everyone who waited for me."),
]


def apply_strength(model, strength):
    for module in model.modules():
        if isinstance(module, LoraLayer):
            module.set_scale("default", strength)


def run_sweep(folder):
    folder = Path(folder)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, device_map={"": 0},
        dtype=torch.bfloat16, use_safetensors=True, attn_implementation="sdpa", local_files_only=True)
    model = PeftModel.from_pretrained(base, str(folder)).eval()

    def check(cases, scale):
        apply_strength(model, scale)
        records = []
        ordered = sorted(cases, key=lambda r: len(r[1]))
        for i in range(0, len(ordered), 8):
            chunk = ordered[i:i+8]
            outputs = generate(model, tokenizer, [t for _, t in chunk])
            for (kind, src), out in zip(chunk, outputs):
                row = evaluate_edit(src, out)
                row.update(kind=kind, source=src, candidate=out)
                row["invalid"] = bool(row["anchor_changes"] or not 0.58 <= row["length_ratio"] <= 1.45
                                      or src.count("\n\n") != out.count("\n\n"))
                records.append(row)
        errors = sum(r["invalid"] for r in records)
        extra = sum(r["changed"] and r["kind"] == "keep" for r in records)
        skipped = sum(not r["changed"] and r["kind"] == "edit" for r in records)
        summary = dict(invalid=errors, unnecessary=extra, skipped=skipped, penalty=3*errors+2*extra+skipped)
        print(scale, summary, flush=True)
        return {"summary": summary, "cases": records}

    dev = {s: check(PROBES, s) for s in [1.0, 0.65, 0.4]}
    best = min(dev, key=lambda s: dev[s]["summary"]["penalty"])
    print("Selected", best, flush=True)
    held = {s: check(FRESH, s) for s in dict.fromkeys([0.0, best, 1.0])}
    path = folder.parent / "verity-strength.json"
    path.write_text(json.dumps(dict(selected=best, dev=dev, held=held), indent=2, ensure_ascii=False), encoding="utf-8")
    return path

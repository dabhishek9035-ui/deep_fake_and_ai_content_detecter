"""Second-stage supervised training on a verified V1 adapter. Colab GPU entry point."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import time
import zipfile

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer
import peft
from peft import PeftModel
from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
if __package__:
    from . import challenge, practice, train
    from .data import MODEL, REVISION, SYSTEM, SEED, SOURCES, ATTRIBUTION, digest
    from .guard import guarded
    from .strength import apply_strength
else:
    import challenge, practice, train
    from data import MODEL, REVISION, SYSTEM, SEED, SOURCES, ATTRIBUTION, digest
    from guard import guarded
    from strength import apply_strength


PARENT = "fffc8d67ba7c2b38fb8770e16adb3e14be3874508b588d634b2140655313fc37"
NLI = "cross-encoder/nli-deberta-v3-small"
NLI_SHA = "fa2804872c3b4bd748f38c0185cc85775361e735"
LR = 2.5e-5


def parent_folder(root, path):
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != PARENT:
            raise ValueError("Select the original verified V1 ZIP")
    folder = root / "parent"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for name in ("adapter_model.safetensors","adapter_config.json","report.json"):
            (folder / name).write_bytes(z.read("verity-humanizer/" + name))
    info = json.loads((folder / "report.json").read_text())
    if (info["model"],info["revision"],info["prompt"]) != (MODEL,REVISION,SYSTEM):
        raise ValueError("Parent model mismatch")
    return folder


class NLIReviewer:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(NLI, revision=NLI_SHA)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            NLI, revision=NLI_SHA, use_safetensors=True).to("cuda").eval()
        assert self.model.config.id2label[1].lower() == "entailment"

    @torch.inference_mode()
    def __call__(self, pairs):
        result = []
        for i in range(0,len(pairs),24):
            both = [(x,y) for a,b in pairs[i:i+24] for x,y in ((a,b),(b,a))]
            batch = self.tok([x for x,_ in both],[y for _,y in both], padding=True,
                             truncation=True,max_length=512,return_tensors="pt").to("cuda")
            scores = self.model(**batch).logits.float().softmax(-1)[:,1]
            result.extend(scores.view(-1,2).amin(dim=1).cpu().tolist())
        return result


def compare(model, tok, cases, name, scale, judge):
    apply_strength(model, scale)
    order = sorted(cases,key=lambda r:len(r["src"]))
    for i in range(0,len(order),12):
        batch = order[i:i+12]
        raw = train.generate(model,tok,[row["src"] for row in batch],max_tokens=220)
        for r, proposed in zip(batch,raw):
            text, issues = guarded(r["src"],proposed)
            result = train.evaluate_edit(r["src"],text,r["tgt"])
            result.update(raw=proposed,output=text,issues=issues)
            if "target" in r:
                result["removed"] = r["target"].lower() not in text.lower()
            r[name] = result
        print(name, min(i+12,len(order)), "/", len(order),flush=True)
    changed = [r for r in cases if r[name]["changed"]]
    probs = judge([(r["src"],r[name]["output"]) for r in changed])
    for row,score in zip(changed,probs):
        row[name]["nli_min"] = round(score,4)
    return summarize(cases,name)


def summarize(rows,name):
    def group(task):
        return [row[name] for row in rows if row["task"]==task]
    def avg(items):
        return round(sum(v["edit_f1"] for v in items)/max(1,len(items)),5)
    def structural(v):
        return v["removed"] and not v["issues"] and v["edit_f1"] >= 0.25
    edits, clean = group("edit"), group("keep")
    all_outputs = [r[name] for r in rows]
    return dict(n=len(rows),edits=len(edits),clean=len(clean),
                unnecessary=sum(v["changed"] for v in clean),
                raw_unnecessary=sum(r[name]["raw"]!=r["src"] for r in rows if r["task"]=="keep"),
                edited=sum(v["changed"] for v in edits),
                removed=sum(v["removed"] for v in edits),
                structural=sum(structural(v) for v in edits),
                supported=sum(structural(v) and v.get("nli_min",0)>=0.5 for v in edits),
                flagged=sum(bool(v["issues"]) for v in all_outputs),
                low_nli=sum(v.get("nli_min",1)<0.5 for v in all_outputs),
                edit_f1=avg(edits),external_f1=avg(group("external")),legacy_f1=avg(group("legacy")))


def run(root, archive):
    started = time.monotonic()
    root = Path(root)
    root.mkdir(exist_ok=True,parents=True)
    gpu = torch.cuda.get_device_name()
    assert re.search(r"\b(A100|L4)\b",gpu), "Select L4 or A100"
    print("Starting V2",gpu,flush=True)
    folder = parent_folder(root,archive)
    out = root / "verity-humanizer"
    out.mkdir(exist_ok=False)
    transformers.set_seed(SEED+2)
    rng = random.Random(SEED+2)
    seed, replay, new, val, gold, legacy = practice.collect(root/"data")
    judge = NLIReviewer()
    rows = practice.select(seed, replay, new, judge)
    gold = [dict(r) for r in challenge.TEST]+gold+[dict(r,task="legacy") for r in legacy]
    dev = [dict(r) for r in challenge.DEVELOPMENT]
    challenge.validate_splits(rows, dev+val, gold)
    print("Rows",len(rows),"dev",len(dev)+len(val),"test",len(gold),flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    def encode(items):
        values = [train.encode(tok,r) for r in items]
        if any(x is None for x in values):
            raise ValueError("Overlength example, never truncate")
        return values
    budget = 1550
    packets = train.batches(encode(rows),budget,rng)
    valid = train.batches(encode(val),budget,rng)
    test = train.batches(encode(legacy),budget,rng)
    print("Loading parent",len(packets),"updates",flush=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, device_map={"":0},
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base,str(folder),is_trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==33030144
    print("Parent weights loaded",flush=True)
    model.print_trainable_parameters()
    report = dict(model=MODEL,revision=REVISION,prompt=SYSTEM,parent_sha256=PARENT,seed=SEED+2,
                  sources=SOURCES,gpu=gpu,lr=LR,updates=len(packets),token_budget=budget,
                  review_model=NLI,review_revision=NLI_SHA,
                  versions=dict(torch=str(torch.__version__),transformers=transformers.__version__,peft=peft.__version__),
                  mix=dict(Counter(r["task"] for r in rows)),encoded_rows=[len(rows),len(val)+len(dev),len(gold)],
                  split_hash=digest(json.dumps([rows,dev,val,gold],sort_keys=True)),validation={},metrics={})
    def save(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False,indent=2),encoding="utf-8")
    def evaluate(key, scale):
        report["metrics"][key]=compare(model,tok,gold,key,scale,judge)
        report["metrics"][key]["legacy_nll"]=train.loss_on(model,test,tok)
        save("comparison.json",gold)
        save("report.json",report)
        print("TEST",key,report["metrics"][key],flush=True)
    # Locked final test protocol. Never use gold metrics in selection.
    evaluate("v1_default",0.65)
    evaluate("v1_full",1.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    opt = torch.optim.AdamW(params,lr=LR,weight_decay=0.01,fused=True)
    scheduler = transformers.get_cosine_schedule_with_warmup(opt,max(2,len(packets)//10),len(packets))
    best = -math.inf
    for step,packet in enumerate(packets,1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(**train.collate(packet,tok.pad_token_id,model.device),use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step%10==0 or step in (1,len(packets)):
            print("Step",step,"/",len(packets),"loss",round(float(loss.detach()),4),
                  "elapsed",round(time.monotonic()-started),flush=True)
        if step in (len(packets)//2,len(packets)):
            model.gradient_checkpointing_disable()
            val_loss = train.loss_on(model,valid,tok)
            key = "step_"+str(step)
            d = compare(model,tok,dev,key,1.0,judge)
            # Prefer reference-supported structural edits, penalize regressions on clean text.
            score = (d["structural"]+0.5*d["supported"]+3*d["edit_f1"]
                     -1.5*d["unnecessary"]-d["flagged"]-2*val_loss)
            report["validation"][key] = dict(**d,loss=val_loss,score=score)
            print("DEV",step,report["validation"][key],flush=True)
            if score > best:
                best=score
                report["selected_step"]=step
                model.save_pretrained(out,safe_serialization=True,save_embedding_layers=False)
            save("development.json",dev)
            save("report.json",report)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    del opt,scheduler,loss
    model.gradient_checkpointing_disable()
    state = load_peft_weights(str(out),device="cpu")
    loaded = set_peft_model_state_dict(model,state)
    if loaded.unexpected_keys or any("lora_" in k for k in loaded.missing_keys):
        raise ValueError("Reload mismatch")
    evaluate("v2",1.0)
    report["peak_gpu_gib"]=round(torch.cuda.max_memory_allocated()/2**30,2)
    report["elapsed_s"]=round(time.monotonic()-started,1)
    report["strength"]=1.0
    report["status"]="candidate for review"
    save("report.json",report)
    (out/"SOURCES.txt").write_text(ATTRIBUTION+"\nV2 continues V1 with original synthetic practice and "
        "selected CoEdIT and GoHumanize pairs. Bidirectional NLI screening by https://huggingface.co/"+NLI+
        " (Apache-2.0). No reviewer weights included.\n",encoding="utf-8")
    result=shutil.make_archive(str(root/"verity-humanizer-v2"),"zip",root,out.name)
    print("Exported",result,"best update",report["selected_step"],flush=True)


if __name__=="__main__":
    import sys
    run(sys.argv[1],sys.argv[2])

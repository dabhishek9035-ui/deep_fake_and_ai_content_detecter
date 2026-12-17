"""Offline paired comparisons and a blinded worksheet for the V2 archive."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean

from .guard import guarded
from .challenge import TEST


def passed(row):
    return row["removed"] and not row["issues"] and row["edit_f1"] >= 0.25


def paired_interval(diffs, seed=835):
    """Paired example bootstrap. The interval describes this sample, not all writing."""
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(diffs, k=len(diffs)))/len(diffs) for _ in range(4000))
    return dict(delta=round(mean(diffs), 4), low=round(draws[99],4), high=round(draws[3899],4))


def analyze(rows):
    expected = {x["src"]: x for x in TEST}
    if len({r["src"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation rows")
    if not set(expected) <= {r["src"] for r in rows}:
        raise ValueError("Missing evaluation prompts")
    for row in rows:
        if row["src"] in expected and any(row.get(k)!=v for k,v in expected[row["src"]].items()):
            raise ValueError("Changed challenge criteria")
        for name in ("v1_default","v1_full","v2"):
            r = row[name]
            if guarded(row["src"], r["raw"]) != (r["output"],r["issues"]):
                raise ValueError("Guard or candidate mismatch")
            if row["task"]=="edit" and r["removed"] != (row["target"].casefold() not in r["output"].casefold()):
                raise ValueError("Target scoring mismatch")

    def compare(before):
        out = {}
        for task, metric, func in [
            ("edit","target_removed_with_reference_overlap",passed),
            ("edit","above_with_nli",lambda v: passed(v) and v.get("nli_min",0) >= 0.5),
            ("keep","clean_unchanged",lambda v: not v["changed"]),
            ("edit","edit_f1",lambda v: v["edit_f1"]),
            ("external","new_coedit_f1",lambda v: v["edit_f1"]),
            ("legacy","prior_test_f1",lambda v: v["edit_f1"]),
        ]:
            a,b = zip(*[(func(r[before]),func(r["v2"])) for r in rows if r["task"]==task])
            diffs = [y-x for x,y in zip(a,b)]
            out[metric] = dict(n=len(diffs),v1=round(mean(a),4),v2=round(mean(b),4),
                               improved=sum(d>0 for d in diffs),declined=sum(d<0 for d in diffs),
                               **paired_interval(diffs))
        return out
    return {k:compare(k) for k in ("v1_default","v1_full")}


def blind(rows, destination):
    """Randomize A/B order and keep answers in a separate file."""
    rng = random.Random(5627)
    order = list(range(len(rows)))
    rng.shuffle(order)
    labels = {}
    def safe(value):
        return "'" + value if value.lstrip().startswith(("=","+","-","@")) else value
    with (destination/"blind-review.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID","Original","A","B","Preferred (A, B, tie, neither)","Meaning changed?","Notes"])
        for i in order:
            row = rows[i]
            left,right = rng.sample(["v1_default","v2"],2)
            if row[left]["output"] == row[right]["output"]:
                continue
            idx = len(labels)+1
            writer.writerow([idx,safe(row["src"]),safe(row[left]["output"]),safe(row[right]["output"]),"","",""])
            labels[idx] = dict(A=left,B=right,case=i)
    (destination/"blind-key.json").write_text(json.dumps(labels,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    cases = json.loads((directory/"comparison.json").read_text(encoding="utf-8"))
    result = analyze(cases)
    (directory.parent/"paired.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    if not (directory.parent/"blind-review.csv").exists():
        blind(cases,directory.parent)
    print(json.dumps(result, indent=2))

"""Shared V2 guardrails. Evaluate each version with the exact same rules."""
import re
if __package__:
    from .data import anchors
else:
    from data import anchors


def protected(text):
    a = anchors(re.sub(r"\bwith the exception of\b", "except", text, flags=re.I))
    a["hedges"] = sorted(re.findall(
        r"\b(?:roughly|unlikely|likely|probably|potentially|apparently|under this assumption|"
        r"in all likelihood|appears?|seems?|estimated|suggests? that)\b",
        text.lower().replace("in all likelihood", "probably")))
    a["years_months"] = sorted(re.findall(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",text))
    return a


def inspect_edit(src, tgt):
    if src == tgt:
        return []
    issues = []
    n, m = len(src.split()), len(tgt.split())
    lo = 0.42 + 0.23 * min(1, max(0, (n-30)/70))
    if not m or m < min(n, max(4, int(n*lo))) or m > max(n+3, n*1.3):
        issues.append("length")
    if re.findall(r"\n+",src) != re.findall(r"\n+",tgt):
        issues.append("layout")
    if re.search(r'[.!?]["”]?\s*$', src) and not re.search(r'[.!?]["”]?\s*$', tgt):
        issues.append("ending")
    a, b = protected(src), protected(tgt)
    issues.extend(k for k in a if a[k] != b[k])
    return issues


def guarded(src, tgt):
    a, b = src.split("\n\n"), tgt.split("\n\n")
    if len(a) != len(b):
        return src, ["layout"]
    warnings, output = [], []
    for x, y in zip(a, b):
        flags = inspect_edit(x, y)
        warnings += flags
        output.append(x if flags else y)
    return "\n\n".join(output), sorted(set(warnings))

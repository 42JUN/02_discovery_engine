"""Golden set: compare hand labels with the engine's labels."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .analysis import split_list

FIELDS_SINGLE = ["stance", "category", "nothing_went_wrong", "trigger", "alternative"]


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _norm(v):
    s = str(v).strip().lower()
    return {"1": "true", "0": "false", "yes": "true", "no": "false"}.get(s, s)


def compare(human: pd.DataFrame, engine: pd.DataFrame) -> dict:
    """human / engine: DataFrames with id + coded fields. Returns metrics + disagreements."""
    m = human.merge(engine, on="id", suffixes=("_h", "_e"))
    out = {"n": int(len(m)), "fields": {}, "reasons": {}, "disagreements": []}
    for f in FIELDS_SINGLE:
        if f"{f}_h" not in m or f"{f}_e" not in m:
            continue
        a = [_norm(x) for x in m[f"{f}_h"]]
        b = [_norm(x) for x in m[f"{f}_e"]]
        acc = sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")
        out["fields"][f] = {"accuracy": acc, "kappa": cohen_kappa(a, b)}
    if "reasons_h" in m and "reasons_e" in m:
        hs = m["reasons_h"].apply(lambda v: set(split_list(v)))
        es = m["reasons_e"].apply(lambda v: set(split_list(v)))
        out["reasons"]["mean_jaccard"] = float(sum(jaccard(x, y) for x, y in zip(hs, es)) / len(m)) if len(m) else float("nan")
        codes = set().union(*hs, *es) if len(m) else set()
        per = {}
        for c in sorted(codes):
            tp = sum((c in x) and (c in y) for x, y in zip(hs, es))
            fp = sum((c not in x) and (c in y) for x, y in zip(hs, es))
            fn = sum((c in x) and (c not in y) for x, y in zip(hs, es))
            per[c] = {"precision": tp / (tp + fp) if tp + fp else None,
                      "recall": tp / (tp + fn) if tp + fn else None, "support": tp + fn}
        out["reasons"]["per_code"] = per
    for _, r in m.iterrows():
        diffs = [f for f in FIELDS_SINGLE if f"{f}_h" in m and _norm(r[f"{f}_h"]) != _norm(r[f"{f}_e"])]
        if "reasons_h" in m and set(split_list(r["reasons_h"])) != set(split_list(r["reasons_e"])):
            diffs.append("reasons")
        if diffs:
            out["disagreements"].append({
                "id": r["id"], "fields": diffs,
                **{f"{f}_human": r.get(f"{f}_h") for f in diffs},
                **{f"{f}_engine": r.get(f"{f}_e") for f in diffs},
            })
    return out

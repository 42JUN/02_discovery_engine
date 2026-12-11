"""Theme quantification, bias correction and opportunity scoring."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .codebook import METRIC_NODES, REASON_CODES

DATA = Path(__file__).resolve().parent.parent / "data"


# ---------- loading ----------

def split_list(v) -> list[str]:
    if isinstance(v, list):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
        return []
    return [x.strip() for x in str(v).split(";") if x.strip()]


def load_items(path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA / "seed_items.csv")
    return normalise(df)


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["reasons"] = df["reasons"].apply(split_list)
    df["household"] = df.get("household", "").apply(split_list) if "household" in df else [[]] * len(df)
    for col in ("is_customer_voice", "nothing_went_wrong"):
        df[col] = df[col].astype(str).str.lower().isin(["1", "true", "yes"])
    return df


def voice(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["is_customer_voice"]].copy()


# ---------- bias correction ----------

def platform_band_mix(path: str | Path | None = None) -> dict[str, float]:
    """Share of positive (4-5*), neutral (3*) and negative (1-2*) reviews on the
    platform itself, pooled from public star histograms on UC service pages."""
    raw = json.loads(Path(path or DATA / "star_distributions.json").read_text())
    tot = {"pos": 0, "neu": 0, "neg": 0}
    for k, h in raw.items():
        if k.startswith("_"):
            continue
        tot["pos"] += h["5"] + h["4"]
        tot["neu"] += h["3"]
        tot["neg"] += h["2"] + h["1"]
    s = sum(tot.values())
    return {k: v / s for k, v in tot.items()}


def band_weights(df: pd.DataFrame, target: dict[str, float]) -> pd.Series:
    """Post-stratification weight per item so the sample's sentiment mix matches
    the platform's. Public posts over-represent unhappy customers; this pulls
    failure-driven themes back to their real share of customers."""
    sample = df["sentiment_band"].value_counts(normalize=True).to_dict()
    w = df["sentiment_band"].map(lambda b: target.get(b, 0) / sample[b] if sample.get(b) else 0.0)
    # normalise so weights sum to n (keeps 'effective n' readable)
    if w.sum() > 0:
        w = w * len(df) / w.sum()
    return w


def kish_effective_n(w: pd.Series) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() else 0.0


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


# Two lenses. Reviews are written about a specific UC job, so their star mix
# is known and can be corrected. Community posts (forums, Reddit, YouTube)
# are written by people deciding where to go, including people who left
# quietly or never used UC; they are kept separate and not star-weighted.
REVIEW_SOURCES = {"uc_listing_review", "app_store", "play_store", "trustpilot", "complaint_forum"}
COMMUNITY_SOURCES = {"forum", "reddit", "youtube", "social", "interview"}
OUTCOME_CODES = {"prior_good_experience"}  # describes a return, not a lever


def lens_of(source_type: str) -> str:
    if source_type in REVIEW_SOURCES:
        return "review"
    if source_type in COMMUNITY_SOURCES:
        return "community"
    return "context"


# ---------- themes ----------

def theme_table(df: pd.DataFrame, target: dict[str, float] | None = None) -> pd.DataFrame:
    v = voice(df)
    if v.empty:
        return pd.DataFrame()
    v["lens"] = v["source_type"].map(lens_of)
    target = target or platform_band_mix()
    rev = v[v["lens"] == "review"]
    com = v[v["lens"] == "community"]
    w = band_weights(rev, target) if len(rev) else pd.Series(dtype=float)
    n, n_eff = len(v), (kish_effective_n(w) if len(w) else 0.0)
    rows = []
    for code, (label, node, addr, failure) in REASON_CODES.items():
        has = v["reasons"].apply(lambda r: code in r)
        k = int(has.sum())
        if k == 0:
            continue
        has_rev = rev["reasons"].apply(lambda r: code in r) if len(rev) else pd.Series(dtype=bool)
        has_com = com["reasons"].apply(lambda r: code in r) if len(com) else pd.Series(dtype=bool)
        rev_w = float(w[has_rev].sum() / w.sum()) if len(rev) and w.sum() else None
        com_s = float(has_com.mean()) if len(com) else None
        shares = [s for s in (rev_w, com_s) if s is not None]
        blended = sum(shares) / len(shares) if shares else 0.0
        lo, hi = wilson(rev_w * n_eff, n_eff) if rev_w is not None else (None, None)
        rows.append({
            "code": code, "theme": label, "node": node, "metric_node": METRIC_NODES[node],
            "addressable": addr, "failure_driven": failure,
            "items": k, "raw_share": k / n,
            "review_raw_share": float(has_rev.mean()) if len(rev) else None,
            "review_weighted_share": rev_w, "review_ci_low": lo, "review_ci_high": hi,
            "community_share": com_s, "blended_reach": blended,
            "nothing_went_wrong_share": float(v.loc[has, "nothing_went_wrong"].mean()),
            "source_types": int(v.loc[has, "source_type"].nunique()),
            "context_support": int(df.loc[~df["is_customer_voice"], "reasons"].apply(lambda r: code in r).sum()),
        })
    out = pd.DataFrame(rows).sort_values("blended_reach", ascending=False)
    out.attrs.update({"n": n, "n_review": len(rev), "n_community": len(com),
                      "n_eff_review": n_eff, "target": target})
    return out


def node_rollup(themes: pd.DataFrame) -> pd.DataFrame:
    """Weighted share of voice items touching each metric node (an item can touch several)."""
    if themes.empty:
        return themes
    g = themes.groupby(["node", "metric_node"]).agg(
        themes=("code", "count"), raw_share_sum=("raw_share", "sum"),
        blended_reach_sum=("blended_reach", "sum"),
    ).reset_index()
    return g.sort_values("blended_reach_sum", ascending=False)


def opportunity_scores(themes: pd.DataFrame, n_source_types: int = 6) -> pd.DataFrame:
    """Score = reach x in-scope x confidence.

    reach      blended reach: star-weighted review share and community share
    in_scope   1.0 if a customer-side product can act on it (no price, offers,
               or professional management), else 0.2; then scaled up by the
               share of posts where nothing went wrong, because those are the
               customers who could have come back and did not
    confidence diversity of source types (cap 1.0) plus company/analyst support
    Outcome codes (a return that already happened) are dropped: they are not levers.
    """
    if themes.empty:
        return themes
    t = themes[~themes["code"].isin(OUTCOME_CODES)].copy()
    t["in_scope"] = t["addressable"].map({True: 1.0, False: 0.2}) * (0.5 + 0.5 * t["nothing_went_wrong_share"])
    t["confidence"] = (t["source_types"] / n_source_types).clip(upper=1.0) * 0.8 + (t["context_support"] > 0) * 0.2
    t["score"] = t["blended_reach"] * t["in_scope"] * t["confidence"]
    t["score_index"] = (100 * t["score"] / t["score"].max()).round(0)
    return t.sort_values("score", ascending=False)


def crosstab(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Reason-code counts broken down by category / city / trigger / alternative."""
    v = voice(df).explode("reasons").reset_index(drop=True)
    v = v[v["reasons"].notna() & (v["reasons"] != "")]
    if v.empty:
        return pd.DataFrame()
    return pd.crosstab(v["reasons"], v[by])


def silent_churn_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Posts by people who left or hedged although nothing went wrong.
    They stand in for the customers who never come back and never post."""
    v = voice(df)
    m = v["nothing_went_wrong"] & v["stance"].isin(["switched_local", "switched_other", "conditional", "undecided", "na"])
    return v.loc[m, ["id", "source", "category", "stance", "reasons", "alternative", "text", "url"]]


def summary_numbers(df: pd.DataFrame) -> dict:
    v = voice(df)
    t = platform_band_mix()
    return {
        "items_total": int(len(df)),
        "customer_voice": int(len(v)),
        "context_items": int((~df["is_customer_voice"]).sum()),
        "distinct_sources": int(df["source"].nunique()),
        "source_types": int(df["source_type"].nunique()),
        "sample_negative_share": float((v["sentiment_band"] == "neg").mean()) if len(v) else 0.0,
        "platform_negative_share": t["neg"],
        "nothing_went_wrong_share": float(v["nothing_went_wrong"].mean()) if len(v) else 0.0,
    }

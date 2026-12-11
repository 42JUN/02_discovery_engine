"""LLM coding of raw items into the codebook."""
from __future__ import annotations

import hashlib
import re
import time

import pandas as pd

from .codebook import CODING_SCHEMA, REASON_CODES
from .llm import CODING_MODEL, tool_call
from .pii import scrub
from .sources import stars_to_band

RELEVANCE = re.compile(
    r"urban ?(?:company|clap)|\buc\b|plumber|electrician|carpenter|ac (?:service|repair)|deep clean|"
    r"pest control|salon at home|maid|house ?help|ro (?:service|filter)|water purifier|technician",
    re.I,
)

SYSTEM = """You code customer posts about home services in India (Urban Company and its alternatives)
for a product team studying why customers do or do not book again within 90 days.
Rules:
- Code only what the post says. Do not infer a reason the writer did not give.
- 'nothing_went_wrong' is true when the post describes no failed, poor or disputed job,
  even if the writer is not coming back.
- 'local_default' = the writer's usual route is a local provider, building/society staff or a neighbour's contact.
- 'category_unaware' = the writer did not know or think UC offers that service.
- 'need_unnoticed' = a need existed but was missed, forgotten or postponed until urgent.
- Company statements, marketing copy and analyst notes: is_customer_voice=false.
- Hinglish and Hindi are fine; reason in English.
Reason codes:
""" + "\n".join(f"- {k}: {v[0]}" for k, v in REASON_CODES.items())


def item_hash(text: str) -> str:
    norm = re.sub(r"\W+", " ", str(text).lower()).strip()
    return hashlib.sha1(norm.encode()).hexdigest()[:12]


def prefilter(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and obviously unrelated posts before paying for model calls."""
    df = df.copy()
    df["text"] = df["text"].astype(str).map(scrub)
    df["hash"] = df["text"].map(item_hash)
    df = df.drop_duplicates("hash")
    is_interview = df["source_type"].eq("interview") if "source_type" in df else False
    keep = df["text"].str.contains(RELEVANCE) | is_interview
    return df[keep & (df["text"].str.len() > 25)]


def code_item(client, text: str, source: str = "", model: str = CODING_MODEL) -> dict:
    user = f"Source: {source}\nPost:\n\"\"\"{text[:4000]}\"\"\""
    out = tool_call(client, model, SYSTEM, user, CODING_SCHEMA)
    out["reasons"] = [r for r in out.get("reasons", []) if r in REASON_CODES]
    return out


def code_frame(client, df: pd.DataFrame, model: str = CODING_MODEL, progress=None, retries: int = 2) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        rec = r._asdict()
        for attempt in range(retries + 1):
            try:
                c = code_item(client, rec["text"], rec.get("source", ""), model)
                break
            except Exception as e:  # network / rate limit / malformed
                if attempt == retries:
                    c = {"relevant": False, "error": str(e)[:200]}
                else:
                    time.sleep(2 * (attempt + 1))
        rec.update({k: v for k, v in c.items() if k not in ("text",)})
        rec["reasons"] = ";".join(c.get("reasons", []))
        rec["household"] = ";".join(c.get("household", []))
        rec["coded_by"] = model
        band = stars_to_band(rec.get("stars"))
        if band:  # a star rating beats the model's sentiment guess
            rec["sentiment_band"] = band
        rows.append(rec)
        if progress:
            progress((i + 1) / len(df))
    out = pd.DataFrame(rows)
    if "relevant" in out:
        out = out[out["relevant"].astype(str).str.lower().isin(["true", "1"])]
    return out

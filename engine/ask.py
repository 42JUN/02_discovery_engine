"""Ask the evidence: retrieve coded items and answer with item citations."""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .llm import SYNTH_MODEL, text_call

BRIEF_QUESTIONS = [
    "What do customers expect once a booking is complete?",
    "How do they decide that a home service is needed, and when?",
    "Who or what do they turn to when they need the same kind of service again, or a different one?",
    "How do customers describe why they did or did not book again, in their own words?",
    "What do they do outside the app: local providers, neighbours, family, WhatsApp groups?",
    "What separates customers who return from customers who do not, in their own accounts?",
    "How do these patterns differ by service category, city, household type and acquisition channel?",
    "What unmet needs emerge consistently across conversations?",
]

SYSTEM = """You answer a product team's research question using ONLY the evidence items given.
Cite item ids in square brackets after each claim, e.g. [V14]. Say plainly when evidence is thin,
one-sided (e.g. only complaint sites) or absent, and what source would fill the gap.
Separate what customers say from what the company or analysts say. Keep it under 250 words."""


def _doc(r) -> str:
    reasons = r["reasons"] if isinstance(r["reasons"], str) else ";".join(r["reasons"])
    return f'{r["text"]} | {r["category"]} | {r["stance"]} | {reasons} | {r.get("alternative", "")} | {r["source_type"]}'


def retrieve(df: pd.DataFrame, question: str, k: int = 15) -> pd.DataFrame:
    docs = df.apply(_doc, axis=1).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit(docs + [question])
    sims = cosine_similarity(vec.transform([question]), vec.transform(docs)).ravel()
    return df.assign(score=sims).sort_values("score", ascending=False).head(k)


def answer(client, df: pd.DataFrame, question: str, k: int = 15) -> tuple[str, pd.DataFrame]:
    hits = retrieve(df, question, k)
    if client is None:
        return ("No API key set, so here are the most relevant coded items. Add a key to get a written answer.", hits)
    ctx = "\n".join(f'[{r["id"]}] ({r["source"]}) {_doc(r)}' for _, r in hits.iterrows())
    return text_call(client, SYNTH_MODEL, SYSTEM, f"Question: {question}\n\nEvidence:\n{ctx}"), hits

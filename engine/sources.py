"""Collectors. Each returns a DataFrame with: source_type, source, url, date, stars, text.

Only public, permitted routes are used:
- App Store: Apple's public customer-review RSS feed.
- Reddit: the official API (needs your own free API app credentials; respect Reddit's API terms).
- YouTube: the official Data API v3 (needs your own API key).
- Google Play: OFF by default. The google-play-scraper package reads public pages but Google's
  terms restrict automated access; use only if you are comfortable with that, or paste/export instead.
- Trustpilot, consumer-complaint sites, WhatsApp-style notes, interview notes: paste or upload CSV.
- Shareholder letters / earnings-call transcripts: upload the public PDFs.
Nothing here logs in to, or scrapes, Urban Company's own app or logged-in pages.
"""
from __future__ import annotations

import io
import re

import pandas as pd
import requests

COLS = ["source_type", "source", "url", "date", "stars", "text"]
UC_IOS_ID = "1032480595"
UC_ANDROID_ID = "com.urbanclap.urbanclap"

DEFAULT_SUBREDDITS = ["bangalore", "mumbai", "delhi", "hyderabad", "pune", "chennai", "gurgaon", "india"]
DEFAULT_QUERIES = ['"urban company"', "urbanclap", "plumber recommendation", "electrician recommendation",
                   "deep cleaning service", "AC service technician", "pest control service"]


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLS) if rows else pd.DataFrame(columns=COLS)


def app_store(country: str = "in", app_id: str = UC_IOS_ID, pages: int = 10, session=None) -> pd.DataFrame:
    s = session or requests
    rows = []
    for p in range(1, pages + 1):
        url = f"https://itunes.apple.com/{country}/rss/customerreviews/page={p}/id={app_id}/sortby=mostrecent/json"
        r = s.get(url, timeout=20)
        if r.status_code != 200:
            break
        entries = r.json().get("feed", {}).get("entry", [])
        if isinstance(entries, dict):
            entries = [entries]
        got = 0
        for e in entries:
            if "im:rating" not in e:
                continue  # first entry can be app metadata
            got += 1
            rows.append({
                "source_type": "app_store", "source": f"App Store {country.upper()}",
                "url": e.get("id", {}).get("label", ""), "date": e.get("updated", {}).get("label", "")[:10],
                "stars": float(e["im:rating"]["label"]),
                "text": f'{e.get("title", {}).get("label", "")}. {e.get("content", {}).get("label", "")}',
            })
        if got == 0:
            break
    return _frame(rows)


def play_store(count: int = 500, country: str = "in") -> pd.DataFrame:
    from google_play_scraper import Sort, reviews  # optional dependency
    res, _ = reviews(UC_ANDROID_ID, lang="en", country=country, sort=Sort.NEWEST, count=count)
    return _frame([{
        "source_type": "play_store", "source": f"Google Play {country.upper()}", "url": "",
        "date": str(r.get("at", ""))[:10], "stars": float(r.get("score") or 0), "text": r.get("content", ""),
    } for r in res])


def reddit(client_id: str, client_secret: str, user_agent: str,
           subreddits=DEFAULT_SUBREDDITS, queries=DEFAULT_QUERIES,
           per_query: int = 25, comments_per_post: int = 15, time_filter: str = "year") -> pd.DataFrame:
    import praw  # official API wrapper
    api = praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)
    rows, seen = [], set()
    for sub in subreddits:
        for q in queries:
            for post in api.subreddit(sub).search(q, limit=per_query, time_filter=time_filter):
                if post.id in seen:
                    continue
                seen.add(post.id)
                url = f"https://www.reddit.com{post.permalink}"
                rows.append({"source_type": "reddit", "source": f"r/{sub}", "url": url,
                             "date": pd.to_datetime(post.created_utc, unit="s").strftime("%Y-%m-%d"),
                             "stars": None, "text": f"{post.title}. {post.selftext}"})
                post.comments.replace_more(limit=0)
                for c in post.comments.list()[:comments_per_post]:
                    rows.append({"source_type": "reddit", "source": f"r/{sub} comment", "url": url,
                                 "date": pd.to_datetime(c.created_utc, unit="s").strftime("%Y-%m-%d"),
                                 "stars": None, "text": c.body})
    return _frame(rows)


def youtube(api_key: str, query: str = "urban company review", max_videos: int = 10,
            comments_per_video: int = 100, session=None) -> pd.DataFrame:
    s = session or requests
    base = "https://www.googleapis.com/youtube/v3"
    vids = s.get(f"{base}/search", params={"part": "snippet", "q": query, "type": "video",
                                           "regionCode": "IN", "maxResults": max_videos, "key": api_key},
                 timeout=20).json().get("items", [])
    rows = []
    for v in vids:
        vid = v["id"]["videoId"]
        r = s.get(f"{base}/commentThreads", params={"part": "snippet", "videoId": vid, "maxResults": min(comments_per_video, 100),
                                                    "textFormat": "plainText", "key": api_key}, timeout=20).json()
        for it in r.get("items", []):
            sn = it["snippet"]["topLevelComment"]["snippet"]
            rows.append({"source_type": "youtube", "source": f"YouTube: {v['snippet']['title'][:60]}",
                         "url": f"https://www.youtube.com/watch?v={vid}", "date": sn.get("publishedAt", "")[:10],
                         "stars": None, "text": sn.get("textDisplay", "")})
    return _frame(rows)


def from_csv(file, default_source_type: str = "manual") -> pd.DataFrame:
    df = pd.read_csv(file)
    if "text" not in df:
        raise ValueError("CSV needs a 'text' column")
    for c in COLS:
        if c not in df:
            df[c] = default_source_type if c == "source_type" else None
    return df[COLS]


def from_paste(text: str, source_type: str, source: str) -> pd.DataFrame:
    """One item per blank-line-separated block."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    return _frame([{"source_type": source_type, "source": source, "url": "", "date": "", "stars": None, "text": b}
                   for b in blocks])


KEY_PARAS = re.compile(r"repeat|retention|cohort|frequency|categor|habit|word of mouth|penetration|trust", re.I)


def from_pdf(file, source: str) -> pd.DataFrame:
    """Company documents: keep only paragraphs that talk about repeat behaviour."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(file.read()) if hasattr(file, "read") else file)
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    paras = [p.strip() for p in re.split(r"\n\s*\n|\.\s*\n", text) if len(p.strip()) > 80]
    return _frame([{"source_type": "company_disclosure", "source": source, "url": "", "date": "", "stars": None,
                    "text": p[:1500]} for p in paras if KEY_PARAS.search(p)])


def stars_to_band(stars) -> str | None:
    try:
        s = float(stars)
    except (TypeError, ValueError):
        return None
    if s != s:  # NaN
        return None
    return "pos" if s >= 4 else ("neu" if s >= 3 else "neg")

# Repeat-booking discovery engine

An AI pipeline that works out why Urban Company customers do or don't book again within 90 days, using only public conversations.

**Pipeline:** collect → strip personal details, dedupe, drop off-topic posts → code each post with Claude against a codebook tied to the metric tree → correct for who posts → quantify themes with intervals → score opportunity areas → check against a hand-labelled golden set → ask questions with item-level citations.

The app opens on the pilot dataset (`data/seed_items.csv`: 71 items, 59 of them customer voice, coded during discovery). Anyone can explore it without an API key.

## Deploy (Streamlit Community Cloud, free, about 10 minutes)
1. Create a new **public** GitHub repo and push this folder to it (it must contain `app.py` and `requirements.txt` at the root).
2. Go to share.streamlit.io → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings → Secrets**: paste the contents of `.streamlit/secrets.toml.example` with your real key(s).
   - `ANTHROPIC_API_KEY` turns on coding and the written Q&A answers.
   - `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET`: create a "script" app at reddit.com/prefs/apps (official API).
   - `YOUTUBE_API_KEY`: Google Cloud console → enable YouTube Data API v3 → create an API key.
4. Deploy. Put the app URL in the deck and the evidence log.

Run locally: `pip install -r requirements.txt && streamlit run app.py`. Tests: `pytest -q`.

## Sources and permissions
| Source | Route | Notes |
|---|---|---|
| App Store (India) | Apple's public customer-review RSS feed | Up to 500 most recent reviews |
| Reddit city subreddits | Official API (PRAW) | Respect Reddit's API terms; read-only |
| YouTube comments | YouTube Data API v3 | Searches videos, reads top-level comments |
| Trustpilot, complaint forums, WhatsApp-group notes | Paste or CSV upload | Copy what you are allowed to view; no scraping |
| Shareholder letters, earnings calls | Upload public PDFs | Coded as company voice, not customer voice |
| Google Play | `google-play-scraper` (optional, **off by default**) | Google's terms restrict automated access; export or paste instead |
| Interview notes | Paste with source type `interview` | Lets you compare the engine with your interviews |

Nothing logs in to, or scrapes, Urban Company's app or logged-in pages. Phone numbers, emails, invoice numbers, PIN codes and flat numbers are stripped before storage or model calls (`engine/pii.py`).

## How the two biases are handled
1. **Unhappy customers post more.** Review-type posts are re-weighted to the platform's real sentiment mix, taken from the public star histograms on Urban Company service pages (`data/star_distributions.json`, about 95% 4–5★). Raw and corrected shares are shown side by side.
2. **People who drift away leave no trace.** Community posts (forums, Reddit, YouTube) form a separate lens that is not star-weighted, because they capture people choosing where to go next. Posts where someone left or hedged although nothing went wrong are pulled out as a silent-churn proxy. Themes that only show up in company or analyst data (for example low category breadth in year one) are flagged for interviews, not counted as customer voice.

## Opportunity score
`score = bias-corrected reach × in-scope × confidence`
- *reach*: average of the star-weighted review share and the community share
- *in-scope*: 1.0 if a customer-side product can act on it (no prices, offers, memberships or changes to professionals), else 0.2; scaled up by the share of posts where nothing went wrong
- *confidence*: diversity of source types, plus a bonus when company or analyst data points the same way

## Golden set
`data/golden_set_template.csv` holds 20 items. Label them by hand **without looking at the engine's codes**, upload the file in the *Golden set* tab, and the app reports accuracy, Cohen's kappa, per-code precision and recall, and every disagreement.

## Files
- `engine/codebook.py`: reason codes → metric-tree nodes, and the JSON schema the model must fill
- `engine/sources.py`: collectors
- `engine/coder.py`: pre-filter, PII scrub, Claude coding with retries
- `engine/analysis.py`: re-weighting, Wilson intervals, themes, opportunity scores, segment cross-tabs, silent-churn proxy
- `engine/golden.py`: agreement metrics
- `engine/ask.py`: retrieval plus a cited answer to each research question in the brief

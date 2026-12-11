"""Repeat-booking discovery engine: Streamlit UI.

Run locally:  streamlit run app.py
Deploy:       Streamlit Community Cloud, with ANTHROPIC_API_KEY (and optional REDDIT_*, YOUTUBE_API_KEY) in Secrets.
Without a key the app opens on the coded pilot dataset so anyone can explore the analysis.
"""
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from engine import analysis as an
from engine import ask, coder, golden, sources
from engine.codebook import ALTERNATIVES, CATEGORIES, REASON_CODES, STANCES, TRIGGERS, reason_table
from engine.llm import CODING_MODEL, get_client

st.set_page_config(page_title="Repeat-booking discovery engine", layout="wide")

# colour-blind-safe pair (blue / orange) used throughout
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#8a8a8a"


def secret(name):
    try:
        return st.secrets.get(name) or os.getenv(name)
    except Exception:
        return os.getenv(name)


if "items" not in st.session_state:
    st.session_state["items"] = an.load_items()
if "raw" not in st.session_state:
    st.session_state["raw"] = pd.DataFrame(columns=sources.COLS)

client = get_client(secret("ANTHROPIC_API_KEY"))
items = st.session_state["items"]

st.title("Why do Urban Company customers book again, or not?")
st.caption("An AI discovery engine over public conversations. It codes each post against a metric tree, "
           "corrects for who posts publicly, and ranks opportunity areas a customer-side product could move.")
if client is None:
    st.info("Running without an API key: you are exploring the coded pilot dataset. Collection and the "
            "written Q&A answers need ANTHROPIC_API_KEY in the app's secrets.")

tab_over, tab_collect, tab_code, tab_ins, tab_gold, tab_ask, tab_code_book = st.tabs(
    ["Overview", "1 Collect", "2 Code", "3 Insights", "4 Golden set", "5 Ask the evidence", "Codebook"])

# ---------------- overview ----------------
with tab_over:
    s = an.summary_numbers(items)
    c = st.columns(4)
    c[0].metric("Items analysed", s["items_total"])
    c[1].metric("Customer-voice items", s["customer_voice"])
    c[2].metric("Distinct sources", s["distinct_sources"])
    c[3].metric("Nothing went wrong", f'{s["nothing_went_wrong_share"]:.0%}')
    st.markdown(f"""
**Pipeline:** collect public posts → strip personal details, dedupe, drop off-topic → code each post with Claude
against a codebook tied to the metric tree → correct for who posts → quantify themes with intervals →
score opportunity areas → check against a hand-labelled golden set → ask questions with item-level citations.

**Two biases, handled explicitly**
1. *Unhappy customers post more.* In this dataset {s["sample_negative_share"]:.0%} of customer posts are negative, but on the platform's
   own star histograms only {s["platform_negative_share"]:.1%} of ratings are 1–2★. Review-type posts are re-weighted to the platform mix
   (post-stratification by sentiment band), and the raw versus corrected view is shown side by side.
2. *Customers who drift away leave no trace.* Community posts (forums, Reddit, YouTube) are kept as a separate lens because they
   capture people choosing where to go next, including those who never mention a bad job. Posts where someone left or hedged
   although nothing went wrong are pulled out as a "silent churn" proxy, and the gap is closed with interviews of non-returners.
""")

# ---------------- collect ----------------
with tab_collect:
    st.subheader("Collect public posts")
    st.caption("Only permitted, public routes. Nothing logs in to or scrapes Urban Company's app or logged-in pages.")
    a, b = st.columns(2)
    with a:
        st.markdown("**App Store (Apple public RSS)**")
        pages = st.slider("Pages (50 reviews each)", 1, 10, 4)
        if st.button("Fetch App Store reviews"):
            try:
                df = sources.app_store(pages=pages)
                st.session_state["raw"] = pd.concat([st.session_state["raw"], df], ignore_index=True)
                st.success(f"Fetched {len(df)} reviews")
            except Exception as e:
                st.error(f"App Store fetch failed: {e}")
        st.markdown("**Reddit (official API)**")
        rid, rsec = secret("REDDIT_CLIENT_ID"), secret("REDDIT_CLIENT_SECRET")
        subs = st.text_input("Subreddits", ", ".join(sources.DEFAULT_SUBREDDITS))
        qs = st.text_input("Queries", ", ".join(sources.DEFAULT_QUERIES))
        if st.button("Fetch Reddit", disabled=not (rid and rsec)):
            df = sources.reddit(rid, rsec, "uc-discovery/0.1",
                                [x.strip() for x in subs.split(",")], [x.strip() for x in qs.split(",")])
            st.session_state["raw"] = pd.concat([st.session_state["raw"], df], ignore_index=True)
            st.success(f"Fetched {len(df)} posts and comments")
        if not (rid and rsec):
            st.caption("Add REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET to secrets to enable.")
    with b:
        st.markdown("**YouTube comments (Data API v3)**")
        yk = secret("YOUTUBE_API_KEY")
        yq = st.text_input("Video search", "urban company deep cleaning review")
        if st.button("Fetch YouTube comments", disabled=not yk):
            df = sources.youtube(yk, yq)
            st.session_state["raw"] = pd.concat([st.session_state["raw"], df], ignore_index=True)
            st.success(f"Fetched {len(df)} comments")
        if not yk:
            st.caption("Add YOUTUBE_API_KEY to secrets to enable.")
        st.markdown("**Paste** (Trustpilot, complaint forums, WhatsApp-group notes, interview notes)")
        stype = st.selectbox("Source type", ["trustpilot", "complaint_forum", "forum", "social", "interview"])
        sname = st.text_input("Source name", "Trustpilot India")
        pasted = st.text_area("One post per paragraph", height=120)
        if st.button("Add pasted posts") and pasted.strip():
            df = sources.from_paste(pasted, stype, sname)
            st.session_state["raw"] = pd.concat([st.session_state["raw"], df], ignore_index=True)
            st.success(f"Added {len(df)} posts")
        up = st.file_uploader("CSV (needs a 'text' column) or shareholder-letter PDF", type=["csv", "pdf"])
        if up is not None and st.button("Add file"):
            df = sources.from_pdf(up, up.name) if up.name.endswith(".pdf") else sources.from_csv(up)
            st.session_state["raw"] = pd.concat([st.session_state["raw"], df], ignore_index=True)
            st.success(f"Added {len(df)} items")
    raw = st.session_state["raw"]
    st.markdown(f"**Collected, not yet coded:** {len(raw)} items")
    if len(raw):
        st.dataframe(raw.groupby("source_type").size().rename("items"))

# ---------------- code ----------------
with tab_code:
    st.subheader("Code collected items with Claude")
    raw = st.session_state["raw"]
    if len(raw) == 0:
        st.write("Nothing collected yet. The Insights tab is showing the coded pilot dataset.")
    else:
        pre = coder.prefilter(raw)
        st.write(f"{len(raw)} collected → {len(pre)} after removing personal details, duplicates and off-topic posts.")
        limit = st.number_input("Max items to code this run", 10, 5000, min(200, len(pre)))
        if st.button("Run coding", disabled=client is None):
            bar = st.progress(0.0)
            batch = pre.head(int(limit)).copy()
            batch["id"] = [f"N{i:04d}" for i in range(len(batch))]
            coded = coder.code_frame(client, batch, progress=bar.progress)
            new = an.normalise(coded)
            st.session_state["items"] = pd.concat([items, new], ignore_index=True)
            st.success(f"Coded {len(coded)} relevant items with {CODING_MODEL}. Insights now include them.")
    st.download_button("Download all coded items (CSV)",
                       st.session_state["items"].assign(reasons=lambda d: d["reasons"].apply(";".join),
                                                        household=lambda d: d["household"].apply(";".join))
                       .to_csv(index=False), "coded_items.csv")

# ---------------- insights ----------------
with tab_ins:
    items = st.session_state["items"]
    themes = an.theme_table(items)
    st.subheader("Themes: what public posts say, before and after correcting for who posts")
    st.caption(f"Customer-voice items: {themes.attrs['n']} (reviews {themes.attrs['n_review']}, community "
               f"{themes.attrs['n_community']}). Effective sample after re-weighting reviews: "
               f"{themes.attrs['n_eff_review']:.0f}. Treat small-sample shares as direction, not size.")
    long = themes.melt(id_vars=["theme"], value_vars=["raw_share", "blended_reach"], var_name="view", value_name="share")
    long["view"] = long["view"].map({"raw_share": "Raw share of posts", "blended_reach": "Bias-corrected reach"})
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("theme:N", sort=themes["theme"].tolist(), title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("share:Q", axis=alt.Axis(format="%"), title=None),
        color=alt.Color("view:N", scale=alt.Scale(domain=["Raw share of posts", "Bias-corrected reach"], range=[GREY, BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        yOffset="view:N", tooltip=["theme", "view", alt.Tooltip("share:Q", format=".1%")],
    ).properties(height=34 * len(themes))
    st.altair_chart(chart, width="stretch")
    st.dataframe(themes[["theme", "metric_node", "items", "raw_share", "review_weighted_share", "community_share",
                         "blended_reach", "nothing_went_wrong_share", "source_types"]].style.format(
        {c: "{:.0%}" for c in ["raw_share", "review_weighted_share", "community_share", "blended_reach",
                               "nothing_went_wrong_share"]}, na_rep="–"), width="stretch")

    st.subheader("Opportunity areas a customer-side product could move")
    opp = an.opportunity_scores(themes)
    st.caption("Score = bias-corrected reach × in scope (customer-side, no price/offer/professional changes; higher when "
               "nothing went wrong) × confidence (source diversity + company/analyst support).")
    st.dataframe(opp[["theme", "metric_node", "blended_reach", "in_scope", "confidence", "score_index"]].style.format(
        {"blended_reach": "{:.0%}", "in_scope": "{:.2f}", "confidence": "{:.2f}", "score_index": "{:.0f}"}),
        width="stretch")

    st.subheader("Metric tree view")
    st.dataframe(an.node_rollup(themes), width="stretch")

    st.subheader("Compare segments")
    by = st.selectbox("Break reasons down by", ["category", "city", "trigger", "alternative", "source_type"])
    st.dataframe(an.crosstab(items, by), width="stretch")

    st.subheader("Silent-churn proxy: left or hedged although nothing went wrong")
    st.dataframe(an.silent_churn_signals(items), width="stretch")

# ---------------- golden ----------------
with tab_gold:
    st.subheader("Golden set: label 20 items by hand, then compare with the engine")
    st.caption("Label without looking at the engine's codes. Agreement is computed per field "
               "(accuracy and Cohen's kappa) and per reason code (precision, recall, mean Jaccard).")
    tmpl = pd.read_csv(an.DATA / "golden_set_template.csv")
    up = st.file_uploader("Upload your filled-in golden set (same columns as the template)", type="csv", key="gold")
    st.download_button("Download blank template", tmpl.to_csv(index=False), "golden_set_template.csv")
    st.markdown("**Engine labels to compare against**")
    if client is not None and st.button(f"Re-code the 20 golden items with the live model ({CODING_MODEL})"):
        g = tmpl[["id", "source", "url", "text"]].copy()
        g["source_type"], g["date"], g["stars"] = "golden", "", None
        coded = coder.code_frame(client, g, progress=st.progress(0.0).progress)
        st.session_state["golden_engine"] = coded
        st.success(f"Re-coded {len(coded)} items.")
    use_live = "golden_engine" in st.session_state
    st.caption("Comparing against: " + ("the live model's fresh codes" if use_live else "the pilot codes in the dataset"))
    if up is not None:
        human = pd.read_csv(up)
        if use_live:
            eng = st.session_state["golden_engine"].copy()
        else:
            eng = items[items["id"].isin(human["id"])].copy()
            eng["reasons"] = eng["reasons"].apply(";".join)
        res = golden.compare(human, eng)
        st.write(f"Items compared: {res['n']}")
        st.dataframe(pd.DataFrame(res["fields"]).T.style.format("{:.2f}"))
        st.write(f"Reason codes, mean Jaccard: {res['reasons'].get('mean_jaccard', float('nan')):.2f}")
        st.dataframe(pd.DataFrame(res["reasons"].get("per_code", {})).T)
        st.markdown("**Where the engine and you disagreed**")
        st.dataframe(pd.DataFrame(res["disagreements"]))
        st.download_button("Download agreement report (JSON)", json.dumps(res, indent=2, default=str), "agreement.json")

# ---------------- ask ----------------
with tab_ask:
    st.subheader("Ask the evidence")
    q = st.selectbox("Pick a question from the brief, or write your own below", ask.BRIEF_QUESTIONS)
    q2 = st.text_input("Your own question (optional)")
    if st.button("Answer"):
        text, hits = ask.answer(client, st.session_state["items"], q2 or q)
        st.markdown(text)
        st.dataframe(hits[["id", "source", "stance", "reasons", "text", "url"]], width="stretch")

with tab_code_book:
    st.subheader("Codebook: every reason maps to a node of the metric tree")
    st.dataframe(pd.DataFrame(reason_table()), width="stretch")
    st.write({"stances": STANCES, "triggers": TRIGGERS, "alternatives": ALTERNATIVES, "categories": CATEGORIES})

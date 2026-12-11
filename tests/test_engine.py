import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import analysis as an, coder, golden, pii, sources  # noqa: E402


def test_seed_loads_and_codes_are_valid():
    df = an.load_items()
    from engine.codebook import REASON_CODES, STANCES
    assert len(df) > 50
    assert set(df["stance"]) <= set(STANCES)
    for rs in df["reasons"]:
        assert set(rs) <= set(REASON_CODES)


def test_platform_mix_sums_to_one_and_is_mostly_positive():
    m = an.platform_band_mix()
    assert abs(sum(m.values()) - 1) < 1e-9
    assert m["pos"] > 0.9 and m["neg"] < 0.06


def test_reweighting_shrinks_failure_themes():
    t = an.theme_table(an.load_items()).set_index("code")
    q = t.loc["quality_failure"]
    assert q["raw_share"] > 0.3
    assert q["review_weighted_share"] < q["review_raw_share"] / 5


def test_opportunities_exclude_outcome_codes_and_rank_customer_side_first():
    o = an.opportunity_scores(an.theme_table(an.load_items()))
    assert "prior_good_experience" not in set(o["code"])
    assert o.iloc[0]["addressable"]


def test_wilson_bounds():
    lo, hi = an.wilson(5, 10)
    assert 0 < lo < 0.5 < hi < 1


def test_golden_compare_perfect_and_partial():
    h = pd.DataFrame({"id": ["a", "b"], "stance": ["rebooked", "churn_intent"], "reasons": ["planned_cadence", "quality_failure"]})
    e = h.copy()
    r = golden.compare(h, e)
    assert r["fields"]["stance"]["accuracy"] == 1 and r["reasons"]["mean_jaccard"] == 1 and not r["disagreements"]
    e2 = pd.DataFrame({"id": ["a", "b"], "stance": ["rebooked", "undecided"], "reasons": ["planned_cadence", "quality_failure;verification_gap"]})
    r2 = golden.compare(h, e2)
    assert r2["fields"]["stance"]["accuracy"] == 0.5
    assert r2["reasons"]["mean_jaccard"] == pytest.approx(0.75)
    assert r2["disagreements"][0]["id"] == "b"


def test_kappa_chance_level():
    assert golden.cohen_kappa(["x", "y"], ["y", "x"]) < 0


def test_pii_scrub():
    s = pii.scrub("Call me on +91 98765 43210 or a@b.com, flat no 12B, 560034")
    assert "98765" not in s and "a@b.com" not in s and "560034" not in s and "12B" not in s


def test_prefilter_dedupes_and_drops_offtopic():
    df = pd.DataFrame({"source_type": ["reddit"] * 3, "source": ["r/b"] * 3, "url": [""] * 3, "date": [""] * 3,
                       "stars": [None] * 3, "text": ["Urban Company plumber was great, will book again",
                                                     "Urban company plumber was great!! will book again",
                                                     "Best biryani in Indiranagar?"]})
    assert len(coder.prefilter(df)) == 1


class FakeClient:
    def __init__(self, payload):
        self.messages = SimpleNamespace(create=lambda **kw: SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", input=payload)]))


def test_code_frame_with_fake_model_and_star_override():
    payload = {"relevant": True, "is_customer_voice": True, "category": "cleaning", "city": "Pune",
               "sentiment_band": "neg", "stance": "intends_rebook", "reasons": ["planned_cadence", "not_a_code"],
               "trigger": "planned", "alternative": "none", "household": ["kids"], "nothing_went_wrong": True,
               "confidence": 0.8}
    df = pd.DataFrame({"id": ["N1"], "source_type": ["app_store"], "source": ["App Store IN"], "url": [""],
                       "date": [""], "stars": [5.0], "text": ["Deep clean every Diwali with UC, booked again"]})
    out = coder.code_frame(FakeClient(payload), df)
    assert out.iloc[0]["reasons"] == "planned_cadence"      # unknown code dropped
    assert out.iloc[0]["sentiment_band"] == "pos"           # star rating overrides the model


def test_app_store_parser():
    feed = {"feed": {"entry": [{"im:name": {}},
                                {"im:rating": {"label": "4"}, "title": {"label": "Good"}, "content": {"label": "AC service fine"},
                                 "updated": {"label": "2026-11-01T10:00:00"}, "id": {"label": "123"}}]}}

    class S:
        calls = 0

        def get(self, url, timeout):
            S.calls += 1
            return SimpleNamespace(status_code=200, json=lambda: feed if S.calls == 1 else {"feed": {}})

    df = sources.app_store(pages=3, session=S())
    assert len(df) == 1 and df.iloc[0]["stars"] == 4.0 and df.iloc[0]["date"] == "2026-11-01"


def test_stars_to_band():
    assert sources.stars_to_band(5) == "pos" and sources.stars_to_band(3) == "neu"
    assert sources.stars_to_band(1) == "neg" and sources.stars_to_band(None) is None

"""Checks for sensitivity.py and its page, using the committed processed/sensitivity_model.json.
Run: python -m tests.test_sensitivity (or pytest). The page check needs streamlit."""
import numpy as np

from analysis import sensitivity as sv

P = sv.load()
D = P["threshold"]
BASE = {"days_since_last": 70, "tenure_days": 200, "frequency": 3, "monetary": 500.0}


def test_stored_model_is_complete():
    assert P["model"] == "rfm+platt" and D == 90 and P["features"] == sv.FEATURES and set(P["horizons"]) == {"30", "60", "90"}
    for m in P["horizons"].values():
        assert len(m["coef"]) == 5 and len(m["platt"]) == 2 and m["platt"][1] > 0 and set(m["scale"]) == set(sv.FEATURES)
    assert P["horizons"]["90"]["exploratory"] and not P["horizons"]["30"]["exploratory"]


def test_risk_matches_hand_calculation():
    for h in (30, 60, 90):
        m = P["horizons"][str(h)]
        x = [70, np.log1p(200), np.log1p(3), np.log1p(500.0)]
        z = m["coef"][0] + sum(c * (v - m["scale"][f][0]) / m["scale"][f][1] for c, v, f in zip(m["coef"][1:], x, sv.FEATURES))
        want = 1 / (1 + np.exp(-(m["platt"][0] + m["platt"][1] * z)))          # logit(sigmoid(z)) = z
        assert np.isclose(float(sv.risk(P, h, BASE)), want)


def test_eligibility_boundary():
    for h in (30, 60, 90):
        r = np.arange(0, D)
        p = sv.risk(P, h, {**BASE, "days_since_last": r, "tenure_days": r + 130})
        assert (p[r < D - h] == 0).all() and (p[r >= D - h] > 0).all() and (p < 1).all()   # 0 exactly when recency + h < 90
        assert (np.diff(p[r >= D - h]) > 0).all()                                           # more inactivity, more risk
    assert float(sv.risk(P, 30, {**BASE, "days_since_last": 59})) == 0 < float(sv.risk(P, 30, {**BASE, "days_since_last": 60}))


def test_direction_of_other_inputs():
    for h in (30, 60, 90):
        base = float(sv.risk(P, h, BASE))
        assert float(sv.risk(P, h, {**BASE, "frequency": 10})) < base and float(sv.risk(P, h, {**BASE, "monetary": 5000.0})) < base


def test_impossible_profiles_are_rejected():
    assert sv.problems(P, BASE) == []
    bad = [{"days_since_last": 90}, {"days_since_last": -1}, {"tenure_days": 69}, {"frequency": 0}, {"frequency": 2.5},
           {"frequency": 1}, {"monetary": 0}]                      # frequency 1 needs tenure == recency
    assert all(sv.problems(P, {**BASE, **b}) for b in bad)
    assert sv.problems(P, {**BASE, "frequency": 1, "tenure_days": 70}) == []
    xs, ys = sv.sweep(P, 60, BASE, "tenure_days", range(0, 400, 10))
    assert min(xs) == 70 and len(xs) == len(ys)                    # tenure below recency is never drawn
    xs, _ = sv.sweep(P, 60, BASE, "frequency", range(1, 6))
    assert xs == [2, 3, 4, 5]
    assert sv.outside_training(P, 60, {**BASE, "monetary": 1e6}) == ["monetary"] and sv.outside_training(P, 60, BASE) == []


def test_page_labels_and_no_customer_scores():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app_pages/model_page.py", default_timeout=60).run()
    assert not at.exception
    text = " ".join(e.value for e in [*at.warning, *at.markdown, *at.caption, *at.info])
    for must in ("Model sensitivity, not the effect of an intervention", "not validated", "rfm+platt", "within the next **60 days**",
                 "reaching **90 days**", "no later independent holdout"):
        assert must in text, must
    m = P["horizons"]["60"]["range"]
    a = {"days_since_last": m["days_since_last"]["p50"], "tenure_days": m["tenure_days"]["p50"], "frequency": 2, "monetary": m["monetary"]["p50"]}
    assert at.metric[0].value == f"{float(sv.risk(P, 60, a)):.1%}"
    at.number_input[0].set_value(10).run()                         # recency 10 at a 60-day horizon: not eligible
    assert at.metric[0].value == "0.0%" and any("not eligible" in c.value for c in at.caption)
    at.number_input[2].set_value(1).run()                          # one invoice but first and last purchase 44 days apart
    assert any("single invoice" in e.value for e in at.error) and not at.metric


def test_alert_timing_tab():
    from pathlib import Path as _P
    from streamlit.testing.v1 import AppTest

    from analysis.alert_timing import read_capture
    cap = read_capture(_P("processed/alert_timing.md").read_text(), 200).set_index(["lead", "ranker"])["capture"]
    pct = lambda lead, r: f"**{cap[(lead, r)]:.1%}**"
    plain = lambda lead, r: f"{cap[(lead, r)]:.1%}"
    rule, rfm, rnd = "website rule (recency, then spend)", "rfm model", "random"
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.switch_page("app_pages/model_page.py").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert f"The website watchlist captured {pct(7, rule)}, versus {pct(7, rnd)} for random selection." in text
    assert (f"The experimental RFM model captured {pct(30, rfm)}, versus {pct(30, rnd)} for random selection and "
            f"{pct(30, rule)} for the website watchlist.") in text
    assert (f"At 60 days, the website watchlist captured {plain(60, rule)} of matched events and the experimental RFM "
            f"model captured {plain(60, rfm)}, compared with {plain(60, rnd)} for random selection. The website watchlist "
            f"prioritizes customers already close to dormancy, which explains its {plain(60, rule)} capture at this lead "
            "time.") in text.replace("**", "")
    assert "Neither approach" not in text
    assert (f"**What it means: the website watchlist is a late-warning tool.** Its weekly list of 200 caught "
            f"{plain(7, rule)} of dormancy events 7 days ahead but {plain(60, rule)} 60 days ahead") in text
    assert text.index("What it means") < text.index("7 days ahead") or "7 days ahead" not in text
    from analysis import sensitivity as sv
    coef = dict(zip(sv.FEATURES, sv.load()["horizons"]["60"]["coef"][1:]))  # default horizon on the Sensitivity tab
    assert max(coef, key=lambda f: abs(coef[f])) == "days_since_last" and coef["frequency"] < 0 and coef["monetary"] < 0
    assert ("**In this model, days since the last purchase has the largest effect at the 60-day horizon by a wide "
            "margin**, raising the estimated risk; more invoices and higher spend lower it") in text
    assert {"infolink-alert-timing", "infolink-sensitivity"} <= {c.key for c in at.container if c.key}
    assert any("**Capture @200** is the share" in c.value for c in at.caption)
    assert any("different denominators" in w.value and "no evidence on whether outreach prevents dormancy" in w.value
               for w in at.warning)
    assert not at.expander and not any("Lead time" in d.value.columns for d in at.dataframe)   # exact results live on Info
    links = {l.proto.label: l.proto for l in at.get("page_link")}
    assert links["View methods and exact results"].page == "info_page"
    assert links["View methods and exact results"].query_string == "tab=methods&section=alert-timing"
    assert any("Fixed 90-day threshold" in i.value for i in at.info)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all sensitivity checks passed")

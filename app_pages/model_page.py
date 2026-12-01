"""Model Analysis: Alert Timing (summary, Capture @200 chart, full offline report) and Model Sensitivity (hypothetical
profiles only). Both describe offline, exploratory analyses of Online Retail II; no customer is scored."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analysis import sensitivity as sv
from analysis.alert_timing import read_capture
from app_pages.shared import dataset, info_link, show_chart

REPORT = Path("processed/alert_timing.md").read_text()
NAMES = {"website rule (recency, then spend)": "Website rule", "rfm model": "Experimental RFM model",
         "random": "Random selection"}
COLORS = ["#17776C", "#A96015", "#586B7D"]                     # rule, RFM, random baseline (neutral)

st.title("Model Analysis")
st.caption("Offline, exploratory analyses of Online Retail II: when alerts would have reached customers, and how one "
           "experimental model responds to its inputs. No customer on this website is scored, and these results never "
           "use data you upload.")
if not dataset()[1]["bundled"]:
    st.info("You are using uploaded data in Customer Analytics. This analysis was run offline on Online Retail II only "
            "and does not describe your data. The model was trained on Online Retail II and must not be read as "
            "describing your customers; that would need retraining or a transfer validation.")


def alert_timing():
    st.markdown("See how many observed dormancy events each targeting approach captured at different lead times under a "
                "fixed contact capacity.")
    cap = read_capture(REPORT, 200)
    cap["ranker"] = cap["ranker"].map(NAMES)
    cap["lead_label"] = cap["lead"].astype(str) + " days ahead (" + cap["events"].map("{:,}".format) + " matched events)"
    cap["captured"] = (cap["capture"] * cap["events"]).round().astype(int)
    cap["value"] = (cap["capture"] * 100).map("{:.1f}%".format)
    get = lambda lead, ranker: cap.query("lead == @lead and ranker == @ranker")["value"].iloc[0]
    rule, rfm, rnd = NAMES.values()

    st.markdown(f"**What it means: the website watchlist is a late-warning tool.** Its weekly list of 200 caught "
                f"{get(7, rule)} of dormancy events 7 days ahead but {get(60, rule)} 60 days ahead, and at 60 days "
                f"neither approach beat random selection ({get(60, rnd)}). Reaching customers earlier would need an "
                "approach shown to work further ahead.")
    info_link("View methods and exact results", "alert-timing")
    with st.container(horizontal=True, gap="medium"):
        for title, text in (
            ("7 days ahead", f"The website watchlist captured **{get(7, rule)}**, versus **{get(7, rnd)}** for random "
                             "selection."),
            ("30 days ahead", f"The experimental RFM model captured **{get(30, rfm)}**, versus **{get(30, rnd)}** for "
                              f"random selection and **{get(30, rule)}** for the website watchlist."),
            ("60 days ahead", f"At 60 days, the website watchlist captured **{get(60, rule)}** of matched events and "
                              f"the experimental RFM model captured **{get(60, rfm)}**, compared with **{get(60, rnd)}** "
                              "for random selection. The website watchlist prioritizes customers already close to "
                              f"dormancy, which explains its {get(60, rule)} capture at this lead time."),
        ):
            with st.container(border=True, width="stretch", height="stretch"):
                st.markdown(f"**{title}**")
                st.markdown(text)

    order = list(NAMES.values())
    leads = cap.sort_values("lead", ascending=False)["lead_label"].unique().tolist()
    base = alt.Chart(cap).encode(
        x=alt.X("lead_label:N", sort=leads, title="Requested lead time before the dormancy event",
                axis=alt.Axis(labelAngle=0, labelLimit=0, labelPadding=8)),
        xOffset=alt.XOffset("ranker:N", sort=order),
        y=alt.Y("capture:Q", title="Capture @200", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("ranker:N", title="Ranking"), alt.Tooltip("lead:Q", title="Requested lead (days)"),
                 alt.Tooltip("value:N", title="Capture @200"),
                 alt.Tooltip("captured:Q", title="Events captured (approx.)", format=","),
                 alt.Tooltip("events:Q", title="Matched events", format=",")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=56).encode(
        color=alt.Color("ranker:N", sort=order, scale=alt.Scale(domain=order, range=COLORS), title=None,
                        legend=alt.Legend(orient="top")))
    labels = base.mark_text(dy=-8, fontSize=13, color="#172A2F").encode(text="value:N")
    st.subheader("Capture @200 by lead time")
    st.caption("**Capture @200** is the share of a lead time's matched dormancy events whose customer was in that week's "
               "list of 200 customers. Retrospective, Online Retail II, 90-day dormancy threshold.")
    show_chart((bars + labels).properties(height=360))
    st.warning(
        "**Read with care.** Each lead time has its own cohort of matched events (shown under each group), so the "
        "groups have different denominators. This is an exploratory, retrospective evaluation of Online Retail II: it "
        "looks back from events observed later, and the models involved are not validated. No customer was alerted or "
        "contacted, so it gives no evidence on whether outreach prevents dormancy.",
        icon=":material/info:")


DRIVER_WORDS = {"days_since_last": "days since the last purchase", "tenure_days": "a longer customer tenure",
                "frequency": "more invoices", "monetary": "higher spend"}


def sensitivity_takeaway(M, h):
    """One line read off this horizon's coefficients (per standard deviation of each input, before recalibration;
    a positive Platt slope keeps their direction): the input with the largest effect, and which way the others push."""
    coef = dict(zip(sv.FEATURES, M["coef"][1:]))
    if M["platt"][0] <= 0:
        return "**At this horizon the calibrator reverses the inputs' direction;** see the model on Info."
    top = max(coef, key=lambda f: abs(coef[f]))
    rest = sorted((f for f in coef if f != top and abs(coef[f]) >= 0.2), key=lambda f: -abs(coef[f]))
    wide = all(abs(coef[top]) >= 2 * abs(coef[f]) for f in coef if f != top)
    lead = (f"**In this model, {DRIVER_WORDS[top]} has the largest effect at the {h}-day horizon"
            + (" by a wide margin" if wide else "") + "**, " + ("raising" if coef[top] > 0 else "lowering")
            + " the estimated risk")
    parts = []
    for up in (False, True):
        group = [DRIVER_WORDS[f] for f in rest if (coef[f] > 0) == up]
        if group:
            verb = ("raise" if up else "lower") + ("s" if len(group) == 1 else "")
            parts.append(f"{' and '.join(group)} {verb} it")
    return (lead + "".join(f"; {x}" for x in parts) + ". This describes the model's equation, not what would happen "
            "to a real customer.")


def model_sensitivity():
    P = sv.load()
    D = P["threshold"]
    st.markdown("Compare two hypothetical customer profiles to see how changing the inputs affects the model’s "
                "estimated dormancy risk.")
    st.warning(
        "**Model sensitivity, not the effect of an intervention.** This tab shows what one model's equation returns "
        "when its input values are changed. It does not predict what would happen to a customer if their behaviour "
        "changed or if they were contacted. **The model is not validated:** its test period had already been inspected, "
        "and no later independent holdout exists. No customer on this website is scored with it.",
        icon=":material/warning:",
    )

    c1, c2 = st.columns([1, 2], vertical_alignment="center")
    h = c1.radio("Forecast horizon", [30, 60, 90], index=1, horizontal=True,
                 format_func=lambda v: f"{v} days" + (" (exploratory)" if P["horizons"][str(v)]["exploratory"] else ""))
    M = P["horizons"][str(h)]
    st.markdown(sensitivity_takeaway(M, h))
    info_link("View the model, fit and coefficients", "sensitivity")
    shared = st.session_state.get("threshold")
    c2.info(f"**Fixed {D}-day threshold.** The model estimates the chance of reaching **{D} days** without a valid "
            f"purchase within the next **{h} days**. It exists for this threshold only, so the threshold chosen in "
            "Customer Analytics" + (f" (currently {shared} days)" if shared and shared != D else "")
            + " does not apply here.", icon=":material/info:")

    st.subheader("Two profiles")
    st.caption(f"Inputs are the model's own features on a scoring date. Defaults are the median eligible training "
               f"customer. At this horizon a customer needs a recency of at least **{D - h} days** to be able to reach "
               f"{D} days in time; below that the risk is 0 by arithmetic.")
    rng = M["range"]
    base = {f: rng[f]["p50"] for f in sv.FEATURES}

    def profile(col, title, key, recency):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            r = st.number_input(sv.LABELS["days_since_last"], 0, D - 1, int(recency), key=f"{key}-r-{h}")
            gap = st.number_input("Days between first and last purchase", 0, 2000,
                                  int(base["tenure_days"] - base["days_since_last"]), key=f"{key}-g-{h}",
                                  help="Tenure = this + recency, so tenure can never be shorter than recency.")
            f = st.number_input(sv.LABELS["frequency"], 1, 500, int(max(base["frequency"], 2)), key=f"{key}-f-{h}")
            m = st.number_input(sv.LABELS["monetary"], 0.01, 1e6, float(base["monetary"]), step=50.0, key=f"{key}-m-{h}")
            return {"days_since_last": r, "tenure_days": r + gap, "frequency": f, "monetary": m}

    a, b, out = st.columns([2, 2, 2])
    pa = profile(a, "Profile A", "a", base["days_since_last"])
    pb = profile(b, "Profile B", "b", min(base["days_since_last"] + 14, D - 1))
    bad = {name: sv.problems(P, p) for name, p in (("A", pa), ("B", pb))}
    with out:
        for name, p in (("A", pa), ("B", pb)):
            for msg in bad[name]:
                st.error(f"Profile {name}: {msg}")
            far = sv.outside_training(P, h, p)
            if far and not bad[name] and p["days_since_last"] >= D - h:
                st.warning(f"Profile {name} is outside the training range for: "
                           f"{', '.join(sv.LABELS[f].split(' (')[0].lower() for f in far)}. The model is extrapolating.")
        if not any(bad.values()):
            ra, rb = float(sv.risk(P, h, pa)), float(sv.risk(P, h, pb))
            ma, mb = st.columns(2)
            ma.metric("Profile A", f"{ra:.1%}", border=True)
            mb.metric("Profile B", f"{rb:.1%}", f"{100 * (rb - ra):+.1f} points vs A", delta_color="off", border=True)
            st.caption(f"Model output: the estimated chance of reaching {D} days without a purchase within {h} days.")
            ab = pd.DataFrame({"profile": ["A", "B"], "risk": [ra, rb], "label": [f"{ra:.1%}", f"{rb:.1%}"]})
            enc = alt.Chart(ab).encode(alt.Y("profile:N", title=None, sort=["A", "B"]),
                                       alt.X("risk:Q", title=f"Model output ({h}-day)", scale=alt.Scale(domain=[0, 1]),
                                             axis=alt.Axis(format="%")))
            show_chart((enc.mark_bar(color="#176D60", cornerRadiusEnd=4, height=22)
                        + enc.mark_text(align="left", dx=6, fontSize=13, color="#172A2F").encode(text="label:N"))
                       .properties(height=110))
            gap_pts = 100 * (rb - ra)
            st.markdown(f"**B is {abs(gap_pts):.1f} points {'higher' if gap_pts >= 0 else 'lower'} than A**"
                        if round(gap_pts, 1) else "**A and B get the same output.**")
            for name, p in (("A", pa), ("B", pb)):
                if p["days_since_last"] < D - h:
                    st.caption(f"Profile {name} is not eligible: {p['days_since_last']} + {h} days is less than {D}, so "
                               "the outcome cannot happen within the horizon.")
            st.caption("The difference is between two sets of input values. It is not the effect of moving a customer "
                       "from A to B.")

    st.subheader("One input at a time, from profile A")
    if any(bad.values()):
        st.info("Fix the profile inputs above to draw these charts.")
    else:
        st.caption("Each chart changes one input and holds the others at profile A. Only values that can belong to a "
                   "real customer are drawn. Dashed line: profile A. Shaded: 1st–99th percentile of the eligible "
                   "training customers; outside it the model extrapolates.")
        gap = pa["tenure_days"] - pa["days_since_last"]
        grids = {"days_since_last": range(0, D), "tenure_days": range(int(pa["days_since_last"]), 801, 5),
                 "frequency": range(1, 61), "monetary": np.unique(np.geomspace(10, 20000, 60).round(0))}
        cols = st.columns(2)
        for i, f in enumerate(sv.FEATURES):
            if f == "days_since_last":   # as days pass without a purchase, tenure grows by the same number of days
                xs = list(grids[f])
                ys = sv.risk(P, h, {**pa, f: np.array(xs, float), "tenure_days": np.array(xs, float) + gap})
            else:
                xs, ys = sv.sweep(P, h, pa, f, grids[f])
            if not len(xs):
                cols[i % 2].caption(f"{sv.LABELS[f]}: no other value is possible with profile A's other inputs.")
                continue
            d = pd.DataFrame({"x": xs, "risk": ys})
            scale = alt.Scale(type="log" if f == "monetary" else "linear")
            x = alt.X("x:Q", title=sv.LABELS[f], scale=scale)
            band = alt.Chart(pd.DataFrame({"lo": [max(rng[f]["p01"], min(xs))], "hi": [min(rng[f]["p99"], max(xs))]})).mark_rect(
                color="#176D60", opacity=0.07).encode(x=alt.X("lo:Q", scale=scale), x2="hi:Q")
            line = alt.Chart(d).mark_line(color="#176D60", strokeWidth=2,
                                          interpolate="step-after" if f == "days_since_last" else "linear").encode(
                x, alt.Y("risk:Q", title=f"Model output ({h}-day)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("x:Q", title=sv.LABELS[f]), alt.Tooltip("risk:Q", title="Model output", format=".1%")])
            mark = alt.Chart(pd.DataFrame({"x": [pa[f]]})).mark_rule(strokeDash=[4, 4], color="#52514e").encode(x="x:Q")
            show_chart((band + line + mark).properties(height=230), cols[i % 2])
        st.caption(
            f"Recency chart: below {D - h} days the output is exactly 0 (not eligible), then it jumps. Tenure moves with "
            "recency there, as it does for a customer who simply does not buy. In the other charts the inputs move alone, "
            "which real customers rarely do: frequency, spend and tenure rise together. Read them as a description of "
            "the equation."
        )

    st.subheader("Key limitations")
    st.markdown(
        f"""
- **Not validated.** The model `{P['model']}` was chosen after its test period had been inspected, and the data end
  in December 2011, so no later holdout exists.
- **Not causal.** A lower output for a profile with more invoices does not mean that one more order lowers a
  customer's risk.
- **Drift.** Its inputs are cumulative since the first observed purchase, so the same values mean something different
  as more history accumulates. They differ from the 365-day frequency and spend in the RFM Segments tab.
"""
    )


tab_alerts, tab_sensitivity = st.tabs(["Alert Timing", "Model Sensitivity"])
with tab_alerts:
    alert_timing()
with tab_sensitivity:
    model_sensitivity()

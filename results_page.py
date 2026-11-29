import os

import altair as alt
import pandas as pd
import streamlit as st

import dashboard
import gemini_router
from dashboard import WARNING_WINDOW
from shared import controls, dataset, show_timeline

COLORS = {"Engaged": "#4a7fb0", "Approaching dormancy": "#d9a441", "Dormant": "#9a9a9a"}
EXAMPLES = ["How many customers are dormant?", "What percentage of customers are dormant?",
            "Which RFM segment is largest?", "What date is this snapshot based on?"]
UNSUPPORTED = ("That question isn't one I can answer. I answer one question at a time about this view: how many "
               "customers are dormant, approaching dormancy or engaged, the total, the dormant percentage, the largest "
               "RFM segment, the dormancy threshold and the snapshot date. For example: "
               + "; ".join(f"*{q}*" for q in EXAMPLES) + ".")
SERVICE_DOWN = ("Typed questions are unavailable right now: the question service did not respond, reached its usage "
                "limit or gave a reply the app could not use. The buttons above still work.")


def gemini_key():
    """GEMINI_API_KEY from the environment, else Streamlit Secrets; None when neither is set."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets file at all
        return None


all_tx, DATA = dataset()
CUR = DATA["currency"]
DATA_START, DATA_END = all_tx["date"].min().date(), all_tx["date"].max().date()

st.title("Customer Status")
st.caption(f"{DATA['source']}. Status is relative to the chosen “as of” date inside the dataset, not to today.")

c1, c2, c3 = st.columns(3)
as_of, threshold = controls(c1, c2, DATA_START, DATA_END)
top_n = c3.slider("Contact-list size N", 5, 30, 10)

st.info(
    f"**Dataset history:** {DATA_START:%d %b %Y} – {DATA_END:%d %b %Y} · **As of:** {as_of:%d %b %Y}. "
    "Only purchases on or before the as-of date are used."
    + (f" The final dataset day ({DATA_END:%d %b %Y}) is partial: purchases stop at midday." if DATA["bundled"] else ""),
    icon="📅",
)

tx = all_tx[all_tx["date"] < pd.Timestamp(as_of) + pd.Timedelta(days=1)]
rfm = dashboard.status_table(all_tx, as_of, threshold)

with st.expander("Definitions and provisional segment rules", expanded=True):
    d1, d2 = st.columns(2)
    d1.markdown(
        """
**Recency** – days from the last valid purchase to the “as of” date.
**Frequency** – number of distinct valid invoices up to the “as of” date.
**Monetary** – gross spend on valid invoices up to the “as of” date (returns not netted).
"""
    )
    d2.markdown(
        f"""
| Segment | Rule (threshold T = {threshold}) |
|---|---|
| Engaged | recency < {threshold - WARNING_WINDOW} days |
| Approaching dormancy | {threshold - WARNING_WINDOW} ≤ recency < {threshold} days (still active) |
| Dormant | recency ≥ {threshold} days (threshold already crossed) |
"""
    )

st.subheader(f"Customer status as of {as_of:%d %b %Y}")
st.caption("Status describes where each customer stands on the as-of date, based on recency. It is not a forecast.")
counts = rfm["status"].value_counts()
m = st.columns(4)
m[0].metric("Customers with a purchase so far", f"{len(rfm):,}")
for col, s in zip(m[1:], COLORS):
    col.metric(s, f"{int(counts.get(s, 0)):,}")

ss = st.session_state
up = ss.get("uploaded")
settings = (id(up["invoices"]) if up else "bundled", as_of, threshold)
if ss.get("ask", {}).get("settings") != settings:  # another dataset, date or threshold: the answer no longer applies
    ss.pop("ask", None)
with st.expander("Ask the Dashboard", expanded="ask" in ss):
    st.caption("Answers come from the same calculations as the dashboard pages, for the dataset, date and threshold "
               "selected above. Changing any of them clears the answer.")
    for col, intent in zip(st.columns(len(dashboard.SHORTCUTS)), dashboard.SHORTCUTS):
        if col.button(dashboard.INTENTS[intent][0], key=f"ask-{intent}", width="stretch"):
            ss["ask"] = {"settings": settings, **dashboard.answer(intent, all_tx, DATA, as_of, threshold)}
    key = gemini_key() if DATA["bundled"] else None  # uploaded data: buttons only, never a Gemini call
    if key:
        with st.form("ask-form", border=False):
            typed = st.text_input("Or type a question", max_chars=200,
                                  placeholder="For example: what share of customers are dormant?")
            st.caption("Typed questions are sent to Google's Gemini API, which only picks one of the supported "
                       "questions; the answer is computed here. Do not include personal information.")
            if st.form_submit_button("Ask") and typed.strip():
                try:
                    intent = gemini_router.route(typed.strip(), key)
                except gemini_router.Unavailable:
                    ss["ask"] = {"settings": settings, "question": None, "context": None, "text": SERVICE_DOWN}
                else:
                    ss["ask"] = {"settings": settings, "question": None, "context": None, "text": UNSUPPORTED} \
                        if intent == gemini_router.UNSUPPORTED else \
                        {"settings": settings, "typed": True, **dashboard.answer(intent, all_tx, DATA, as_of, threshold)}
    else:
        st.caption("Typed questions are available only for the Online Retail II demo, so nothing about uploaded data "
                   "is sent anywhere." if not DATA["bundled"] else
                   "Typed questions are switched off because no Gemini API key is configured.")
    if "ask" in ss:
        a = ss["ask"]
        st.markdown((f"**{a['question']}** " if a["question"] else "") + a["text"])
        if a.get("typed"):
            st.caption("Your question was matched to the supported question in bold.")
        if a["context"]:
            st.caption(a["context"])

st.subheader("Recency distribution")
color = alt.Color("status:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), title="Status")
hist = alt.Chart(rfm.reset_index()).mark_bar().encode(
    alt.X("recency:Q", bin=alt.Bin(step=15), title="Recency (days since last purchase)"),
    alt.Y("count():Q", title="Customers"),
    color,
)
rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(strokeDash=[4, 4], color="#b03a2e").encode(x="x:Q")
st.altair_chart((hist + rule).properties(height=260), width="stretch")
st.caption(f"Dashed line = dormancy threshold ({threshold} days).")

left, right = st.columns(2)
cols = ["recency", "frequency", "monetary", "status"]
with left:
    st.subheader(f"Rule-based watchlist (top {top_n})")
    st.caption(
        f"Active customers approaching the {threshold}-day threshold. Ranked by recency, closest to the threshold "
        "first; ties broken by higher gross spend. A rule-based list, not predicted dormancy risk."
    )
    priority = (rfm[rfm["status"] == "Approaching dormancy"]
                .sort_values(["recency", "monetary"], ascending=False).head(top_n))
    st.dataframe(priority[cols], width="stretch")
    if len(priority) < top_n:
        st.caption(f"Only {len(priority)} customers are currently approaching dormancy.")
with right:
    st.subheader("Already dormant (separate re-activation list)")
    dormant = rfm[rfm["status"] == "Dormant"]
    st.caption(f"{len(dormant):,} customers have already crossed the {threshold}-day threshold.")
    st.dataframe(dormant.sort_values("monetary", ascending=False)[cols], width="stretch")

st.subheader("Selected customer purchase timeline")
default = priority.index[0] if len(priority) else rfm.index[0]
cust = st.selectbox("Customer", rfm.index, index=list(rfm.index).index(default))
ct = tx[tx["customer"] == cust]
show_timeline(ct, DATA_START, as_of, threshold, CUR)
r = rfm.loc[cust]
st.caption(f"Customer {cust}: recency {r.recency} days · frequency {r.frequency} · monetary {CUR}{r.monetary:,.2f} · **{r.status}**")

st.subheader("Future dormancy risk")
st.caption(
    "This page shows status and a rule-based list only; no customer here has a predicted risk. Dormancy-risk models for "
    "Online Retail II are evaluated offline and are not validated for use. See **Alert timing** and **Model sensitivity** "
    "in the sidebar for what that analysis shows and its limits."
    + ("" if DATA["bundled"] else " Those models were built on Online Retail II and do not apply to uploaded data.")
)

"""Customer Analytics: shared snapshot controls, then four tabs that each lead with their result: Status & Outreach
(counts, Ask the Dashboard, watchlist), Customer History, RFM Segments (groups, scatterplot, drill-down) and PCA Clusters."""
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import dashboard
from core import gemini_router
from core import segments as sg
from core.dashboard import WARNING_WINDOW
from app_pages.shared import controls, dataset, info_link, show_chart, show_timeline

COLORS = {"Engaged": "#17776C", "Approaching dormancy": "#A96015", "Dormant": "#586B7D"}
# Eight RFM groups in sg.ORDER: the validated reference categorical palette, fixed order (checked with the dataviz
# validator, adjacent pairs). Eight hues cannot all be told apart on a scatter, so the group filter and tooltip carry it too.
RFM_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]   # with a shape per cluster as a second channel
CLUSTER_SHAPES = ["circle", "square", "triangle-up", "diamond"]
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


ss = st.session_state
all_tx, DATA = dataset()
CUR = DATA["currency"]
CUR_LABEL = f", {CUR}" if CUR else ""
DATA_START, DATA_END = all_tx["date"].min().date(), all_tx["date"].max().date()
DATA_KEY = id(ss["uploaded"]["invoices"]) if ss.get("uploaded") else "bundled"   # changes when the dataset changes
MONEY = f"{CUR}%,.2f" if CUR else "%,.2f"   # thousands separators; the currency symbol only when the dataset has one
money_text = (lambda v: f"{CUR}{v:,.0f}") if CUR else (lambda v: f"{v:,.0f}")   # for sentences and static tables
CUSTOMER_COLUMNS = {
    "customer": st.column_config.TextColumn("Customer ID"),
    "recency": st.column_config.NumberColumn("Days since last purchase", format="%,d"),
    "frequency": st.column_config.NumberColumn("Invoices so far", format="%,d"),
    "monetary": st.column_config.NumberColumn("Gross spend", format=MONEY),
}


def customer_table(df, **kw):
    """Customer ID, days since last purchase, invoices and gross spend so far, with readable labels."""
    return st.dataframe(df.reset_index()[list(CUSTOMER_COLUMNS)], hide_index=True, width="stretch",
                        column_config=CUSTOMER_COLUMNS, **kw)


def open_history(customer):
    """Watchlist button: show this customer in Customer History and switch to that tab."""
    ss["history-customer"] = customer
    ss["analytics-tab"] = "Customer History"

st.title("Customer Analytics")
st.caption(f"{DATA['source']}. Status and segments are relative to the chosen “as of” date inside the dataset, not to today.")

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 2, 3], vertical_alignment="center")
    as_of, threshold = controls(c1, c2, DATA_START, DATA_END)
    c3.markdown(
        f"**Dataset history:** {DATA_START:%d %b %Y} – {DATA_END:%d %b %Y}. Only purchases on or before the as-of date "
        "are used; both settings apply to every tab below."
        + (f" The final dataset day ({DATA_END:%d %b %Y}) is partial: purchases stop at midday." if DATA["bundled"] else ""))

tx = all_tx[all_tx["date"] < pd.Timestamp(as_of) + pd.Timedelta(days=1)]
rfm = dashboard.status_table(all_tx, as_of, threshold)


def ask_the_dashboard():
    settings = (DATA_KEY, as_of, threshold)
    if ss.get("ask", {}).get("settings") != settings:  # another dataset, date or threshold: the answer no longer applies
        ss.pop("ask", None)
    st.subheader("Ask the Dashboard")
    st.caption("Answers come from the same calculations as this page, for the dataset, date and threshold selected "
               "above. Changing any of them clears the answer.")
    info_link("See supported questions", "questions", tab="pages")
    for col, intent in zip(st.columns(len(dashboard.SHORTCUTS)), dashboard.SHORTCUTS):
        if col.button(dashboard.INTENTS[intent][0], key=f"ask-{intent}", width="stretch"):
            ss["ask"] = {"settings": settings, **dashboard.answer(intent, all_tx, DATA, as_of, threshold)}
    key = gemini_key() if DATA["bundled"] else None  # uploaded data: buttons only, never a Gemini call
    if key:
        with st.form("ask-form", border=False):
            q, go = st.columns([5, 1], vertical_alignment="bottom")
            typed = q.text_input("Or type a question", max_chars=200,
                                 placeholder="For example: what share of customers are dormant?")
            submitted = go.form_submit_button("Ask", type="primary", width="stretch")
            st.caption("Typed questions go to Google's Gemini API, which only matches them to a supported question; "
                       "the dashboard calculates the answer. Leave out personal information.")
            if submitted and typed.strip():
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
        st.divider()
        st.markdown((f"**{a['question']}**\n\n" if a["question"] else "") + a["text"])
        if a.get("typed"):
            st.caption("Your question was matched to the supported question shown above.")
        if a["context"]:
            st.caption(a["context"])


def status_section():
    st.markdown("See which customers are engaged, approaching dormancy, or dormant on the selected date. Use the "
                "rule-based watchlist to prioritize outreach.")
    counts = rfm["status"].value_counts()
    m = st.columns(4)
    m[0].metric("Customers with a purchase so far", f"{len(rfm):,}", border=True)
    for col, s in zip(m[1:], COLORS):
        col.metric(s, f"{int(counts.get(s, 0)):,}", border=True)
    near = rfm[rfm["status"] == "Approaching dormancy"]
    week = int((near["recency"] >= threshold - 7).sum())
    stake = near["monetary"].sum()
    st.markdown(
        f"**{len(near) / len(rfm):.1%} of customers are approaching dormancy, with {money_text(stake)} in past gross "
        f"spend ({stake / rfm['monetary'].sum():.1%} of all customers' spend).** Unless they buy again, they reach the "
        f"{threshold}-day threshold within {WARNING_WINDOW} days, {week:,} of them within the next 7 days. The watchlist "
        "ranks them, closest to the threshold first. Past spend shows what these customers have bought, not revenue at "
        "risk." if len(near) else
        f"**No customer is approaching dormancy on {as_of:%d %b %Y}:** nobody's last purchase was {threshold - WARNING_WINDOW}"
        f"–{threshold - 1} days ago, so the watchlist is empty.")
    st.caption(f"Status on {as_of:%d %b %Y} from recency (days since the last purchase), not a forecast: engaged under "
               f"{threshold - WARNING_WINDOW} days, approaching dormancy {threshold - WARNING_WINDOW}–{threshold - 1} days, "
               f"dormant from {threshold} days.")
    info_link("View the status rules and definitions", tab="data")

    ask, watch = st.columns([5, 6], gap="large")
    with ask, st.container(border=True, key="ask"):
        ask_the_dashboard()
    with watch:
        st.subheader("Outreach watchlist", anchor="watchlist")
        top_n = st.slider("Contact capacity: customers to contact", 5, 30, 10)
        priority = near.sort_values(["recency", "monetary"], ascending=False).head(top_n)
        st.caption("Select a row, then open that customer's purchase history with the button below the table.")
        # The key changes with the dataset, date, threshold and capacity, so a selection never outlives its list.
        sel = customer_table(priority, on_select="rerun", selection_mode="single-row",
                             key=f"watchlist-{DATA_KEY}-{as_of}-{threshold}-{top_n}")
        rows = sel.selection.rows
        picked = priority.index[rows[0]] if rows else None   # row position in the list itself, so sorting is safe
        st.button(f"Open customer {picked} in Customer History" if picked else "Select a row to open its history",
                  on_click=open_history, args=(picked,), disabled=picked is None, icon=":material/history:")
        st.caption(f"**Rule-based, not a predicted risk:** the top {top_n} customers approaching the {threshold}-day "
                   "threshold, closest first, ties broken by higher gross spend. Invoices and spend cover the whole "
                   "history up to the observation date."
                   + (f" Only {len(priority)} customers are approaching dormancy." if len(priority) < top_n else ""))

    dorm, dist = st.columns([5, 6], gap="large")
    with dorm:
        st.subheader("Already dormant")
        dormant = rfm[rfm["status"] == "Dormant"]
        customer_table(dormant.sort_values("monetary", ascending=False), height=300)
        st.caption(f"A separate re-activation list: {len(dormant):,} customers past the {threshold}-day threshold, "
                   "sorted by gross spend.")
    with dist:
        st.subheader("Recency distribution")
        color = alt.Color("status:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), title="Status",
                          legend=alt.Legend(orient="top"))
        hist = alt.Chart(rfm.reset_index()).mark_bar().encode(
            alt.X("recency:Q", bin=alt.Bin(step=15), title="Recency (days since last purchase)"),
            alt.Y("count():Q", title="Customers"), color,
            tooltip=[alt.Tooltip("status:N", title="Status"), alt.Tooltip("count():Q", title="Customers", format=",")])
        rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(strokeDash=[4, 4], color="#b03a2e").encode(x="x:Q")
        show_chart((hist + rule).properties(height=270))
        st.caption(f"Dashed line = dormancy threshold ({threshold} days).")

    st.caption("No customer here has a predicted risk. Dormancy-risk models for Online Retail II are evaluated offline "
               "and are not validated for use; **Model Analysis** shows what that analysis finds."
               + ("" if DATA["bundled"] else " Those models were built on Online Retail II and do not apply to uploaded data."))


def history_section():
    st.markdown("Select a customer to review their purchases and see when they would reach the dormancy threshold if "
                "they made no further purchase.")
    watch = rfm[rfm["status"] == "Approaching dormancy"].sort_values(["recency", "monetary"], ascending=False)
    if ss.get("history-customer") not in rfm.index:   # first visit, or the customer is not in this snapshot
        ss["history-customer"] = watch.index[0] if len(watch) else rfm.index[0]
    cust = st.selectbox("Customer", rfm.index, width=420, key="history-customer",
                        format_func=lambda c: f"{c} · {rfm.at[c, 'status']}",
                        help="Type to search by customer ID. Starts on the top customer of the rule-based watchlist; "
                             "the watchlist's button opens the customer you select there.")
    r, ct = rfm.loc[cust], tx[tx["customer"] == cust]
    last = ct["date"].max().normalize()
    due = sg.dormancy_date(last, threshold)
    reached = due <= pd.Timestamp(as_of)
    m = st.columns([1, 1, 1.2, 1.3])   # the status card is wider so "Approaching dormancy" fits
    m[0].metric("Most recent purchase", f"{last:%d %b %Y}", border=True)
    m[1].metric("Days since last purchase", f"{r.recency:,}", border=True)
    m[2].metric("Reached dormancy threshold on" if reached else "Dormancy date if no further purchase",
                f"{due:%d %b %Y}", border=True)
    m[3].metric("Status", r.status, border=True)
    st.caption(f"{r.frequency:,} invoice{'s' if r.frequency != 1 else ''} and {CUR}{r.monetary:,.2f} gross spend since {DATA_START:%d %b %Y}. "
               + (f"No purchase since then, so this customer is dormant at the {threshold}-day threshold."
                  if reached else
                  f"The dormancy date is the last purchase plus the {threshold}-day threshold: a calendar rule, not a "
                  "prediction, and any purchase before then moves it."))
    st.subheader(f"Customer {cust} purchase timeline")
    show_timeline(ct, DATA_START, as_of, threshold, CUR, note=False)


# Customer scatterplot axes: field -> (selector label, axis title, scale type)
AXES = {
    "monetary": ("Spend", f"Spend, last {sg.WINDOW} days{CUR_LABEL} (log scale)", "log"),
    "recency": ("Recency", "Recency (days since last purchase)", "linear"),
    "frequency": ("Purchase frequency", f"Purchase frequency (invoices, last {sg.WINDOW} days; log scale)", "log"),
    "tenure": ("Observed tenure", "Observed tenure (days since first observed purchase)", "linear"),
}


def axis_changed(changed, other):
    """Picking the field that is already on the other axis swaps the two axes instead of plotting a field against itself."""
    if ss[changed] == ss[other]:
        ss[other] = ss["scatter-prev"][changed]


def swap_axes():
    ss["scatter-x"], ss["scatter-y"] = ss["scatter-y"], ss["scatter-x"]


def customer_scatter(act):
    st.subheader("Customer scatterplot", anchor="scatter")
    ss.setdefault("scatter-x", "monetary")
    ss.setdefault("scatter-y", "recency")
    a, b, c = st.columns([2, 2, 1], vertical_alignment="bottom")
    fmt = lambda f: AXES[f][0]
    x = a.selectbox("X axis", list(AXES), format_func=fmt, key="scatter-x", on_change=axis_changed,
                    args=("scatter-x", "scatter-y"))
    y = b.selectbox("Y axis", list(AXES), format_func=fmt, key="scatter-y", on_change=axis_changed,
                    args=("scatter-y", "scatter-x"))
    c.button("Swap axes", on_click=swap_axes, width="stretch", icon=":material/swap_horiz:")
    ss["scatter-prev"] = {"scatter-x": x, "scatter-y": y}
    counts = act["segment"].value_counts()
    present = [s for s in sg.ORDER if counts.get(s, 0)]
    shown = st.pills("RFM groups shown", present, selection_mode="multi", default=present,
                     format_func=lambda s: f"{s} ({counts[s]:,})", key=f"scatter-groups-{as_of}-{threshold}")
    st.caption("Choosing a field that is already on the other axis swaps the axes. Click a group to hide or show it.")
    if not shown:
        st.info("Choose at least one RFM group above to draw the scatterplot.")
        return
    rng = np.random.default_rng(0)  # fixed jitter so customers with the same whole-number values do not hide each other
    pts = act[act["segment"].isin(shown)].reset_index()
    n = len(pts)
    jitter = {"recency": pts["recency"] + rng.uniform(-0.4, 0.4, n), "tenure": pts["tenure"] + rng.uniform(-0.4, 0.4, n),
              "frequency": pts["frequency"] * np.exp(rng.uniform(-0.1, 0.1, n)), "monetary": pts["monetary"]}
    pts = pts.assign(px=jitter[x], py=jitter[y], status=pts["recency"].apply(dashboard.classify, threshold=threshold))

    def enc(channel, f, col):
        kw = {"scale": alt.Scale(type="log")} if AXES[f][2] == "log" else {}
        if f == "recency":
            kw = {"scale": alt.Scale(domain=[-1, threshold], nice=False)}
        return channel(f"{col}:Q", title=AXES[f][1], **kw)

    money = f"Spend, last {sg.WINDOW} d{CUR_LABEL}"
    chart = alt.Chart(pts).mark_circle(size=34, opacity=0.65, stroke="#FBFAF7", strokeWidth=0.5).encode(
        enc(alt.X, x, "px"), enc(alt.Y, y, "py"),
        alt.Color("segment:N", scale=alt.Scale(domain=sg.ORDER, range=RFM_COLORS), title="RFM group",
                  legend=alt.Legend(orient="right", labelLimit=260)),
        tooltip=[alt.Tooltip("customer:N", title="Customer"), alt.Tooltip("segment:N", title="RFM group"),
                 alt.Tooltip("code:N", title="R F M"), alt.Tooltip("status:N", title="Status"),
                 alt.Tooltip("monetary:Q", title=money, format=",.2f"),
                 alt.Tooltip("recency:Q", title="Recency (days)"),
                 alt.Tooltip("frequency:Q", title=f"Invoices, last {sg.WINDOW} d"),
                 alt.Tooltip("tenure:Q", title="Observed tenure (days)")],
    )
    layers = [chart]
    warn = threshold - WARNING_WINDOW
    if "recency" in (x, y):
        ch = "x" if x == "recency" else "y"
        layers.append(alt.Chart(pd.DataFrame({"v": [warn - 0.5]})).mark_rule(strokeDash=[5, 4], color="#A96015",
                                                                                strokeWidth=2).encode(**{ch: "v:Q"}))
    show_chart(alt.layer(*layers).properties(height=480).interactive())
    note = (f"One point per active customer ({n:,} of {len(act):,} shown), slightly jittered; hover for the exact values. "
            f"Spend and frequency cover the last {sg.WINDOW} days; recency and observed tenure are measured to "
            f"{as_of:%d %b %Y}. Scroll to zoom, double-click to reset.")
    if "recency" in (x, y):
        side = ("right of" if x == "recency" else "above")
        spot = (" With the default axes, high-spend customers close to the threshold sit at the top right."
                if (x, y) == ("monetary", "recency") else "")
        note = (f"**Dashed line: {warn} days since the last purchase**, where customers start approaching dormancy "
                f"({threshold}-day threshold minus the {WARNING_WINDOW}-day warning window); customers {side} it are "
                f"still active but approaching dormancy.{spot} " + note)
    st.caption(note + " This chart is descriptive; the rule-based watchlist in Status & Outreach remains the outreach list. "
                      "Spend is past purchasing, not revenue at risk.")


FEATURE_WORDS = {  # (word for a low value, word for a high value)
    "recency": ("recent", "less recent"), "frequency": ("infrequent", "frequent"), "monetary": ("low spend", "high spend")}
AXIS_WORDS = {  # what a positive / negative loading means when moving along the axis
    "recency": ("a longer time since the last purchase", "a more recent last purchase"),
    "frequency": ("more invoices", "fewer invoices"), "monetary": ("higher spend", "lower spend")}
LOADING_MIN = 0.4   # loadings smaller than this are left out of the axis description


def cluster_names(prof, act):
    """'Cluster 2 · Recent, frequent, high spend': a word for each feature whose cluster median lies strictly outside
    the middle third of all active customers on this date; 'Mid-range' when none does."""
    q = act[list(FEATURE_WORDS)].quantile([1 / 3, 2 / 3])
    names = {}
    for cluster, r in prof.iterrows():
        words = [low if r[f] < q.at[1 / 3, f] else high for f, (low, high) in FEATURE_WORDS.items()
                 if r[f] < q.at[1 / 3, f] or r[f] > q.at[2 / 3, f]]
        names[cluster] = f"{cluster} · " + (", ".join(words).capitalize() if words else "Mid-range")
    return names


def axis_meaning(loadings):
    """'more invoices and higher spend': the features with a sizeable loading, largest first, by the loading's sign."""
    big = loadings[loadings.abs() >= LOADING_MIN].reindex(loadings.abs().sort_values(ascending=False).index).dropna()
    parts = [AXIS_WORDS[f][0 if v > 0 else 1] for f, v in big.items()]
    return " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)


def cluster_view(act):
    res, reason = sg.clusters(act)
    if reason:
        why = (f"only {len(act):,} active customers on this date; clustering needs at least {sg.MIN_CLUSTER_CUSTOMERS}"
               if reason == "too_few_customers" else
               f"the active customers have fewer than {sg.CLUSTERS} distinct recency, frequency and spend profiles")
        st.info(f"**No clusters for this snapshot:** {why}. The other tabs are unaffected.")
        return
    pts, (ev1, ev2), prof, load = res["points"].reset_index(), res["explained"], res["profile"], res["loadings"]
    names = cluster_names(prof, act)
    pts["label"] = pts["cluster"].map(names)
    star = prof["monetary"].idxmax()
    r = prof.loc[star]
    st.markdown(f"**{names[star]}: {r['share']:.0%} of active customers and the highest-spending cluster** (median "
                f"{money_text(r['monetary'])} and {r['frequency']:g} invoices over the last {sg.WINDOW} days, last "
                f"purchase {r['recency']:.0f} days ago). The {int(prof['customers'].sum()):,} active customers in "
                f"{len(prof)} clusters are the same as in RFM Segments (its group filter does not apply here). Read each "
                "row of the profile table as a typical customer of that cluster; lower recency means a more recent purchase.")
    info_link("View the clustering and PCA method", "clusters")
    labels = list(names.values())
    chart_col, table_col = st.columns([4, 3], gap="large")
    with chart_col:
        scale = lambda r: alt.Scale(domain=labels, range=r)
        chart = alt.Chart(pts).mark_point(size=36, filled=True, opacity=0.6).encode(
            alt.X("pc1:Q", title=f"PC1 ({ev1:.1%} of variance)"), alt.Y("pc2:Q", title=f"PC2 ({ev2:.1%} of variance)"),
            alt.Color("label:N", scale=scale(CLUSTER_COLORS), title=None,
                      legend=alt.Legend(orient="top", columns=2, labelLimit=320)),
            alt.Shape("label:N", scale=scale(CLUSTER_SHAPES), title=None),
            tooltip=[alt.Tooltip("customer:N", title="Customer"), alt.Tooltip("label:N", title="Cluster"),
                     alt.Tooltip("segment:N", title="RFM group"), alt.Tooltip("recency:Q", title="Recency (days)"),
                     alt.Tooltip("frequency:Q", title=f"Invoices, last {sg.WINDOW} d"),
                     alt.Tooltip("monetary:Q", title=f"Spend, last {sg.WINDOW} d{CUR_LABEL}", format=",.2f")])
        show_chart(chart.properties(height=420).interactive())
        fmt = lambda pc: ", ".join(f"{n} {load.at[pc, f]:+.2f}" for f, n in
                                   (("recency", "recency"), ("frequency", "invoices"), ("monetary", "spend")))
        st.markdown(f"**Moving right (PC1)** generally means {axis_meaning(load.loc['pc1'])}. **Moving up (PC2)** "
                    f"generally means {axis_meaning(load.loc['pc2'])}.")
        st.caption(f"Signed loadings of this fit, PC1: {fmt('pc1')}; PC2: {fmt('pc2')}. PC1 and PC2 keep "
                   f"{ev1 + ev2:.1%} of the variance of standardized recency, log invoices and log spend; the axes have "
                   "no units.")
    with table_col:
        st.markdown(f"**Cluster profiles:** size and median values (invoices and spend over the last {sg.WINDOW} days)")
        st.table(prof.reset_index().assign(          # static, so every column fits beside the chart
            name=lambda d: d["cluster"].map(names).str.split(" · ").str[1], customers=prof["customers"].map("{:,}".format).values,
            share=(prof["share"] * 100).map("{:.1f}%".format).values, recency=prof["recency"].map("{:.0f}".format).values,
            frequency=prof["frequency"].map("{:.1f}".format).values, monetary=prof["monetary"].map(money_text).values)
            [["cluster", "name", "customers", "share", "recency", "frequency", "monetary"]]
            .rename(columns={"cluster": "Cluster", "name": "Name", "customers": "Customers", "share": "Share",
                             "recency": "Recency (days)", "frequency": "Invoices", "monetary": "Spend"})
            .set_index("Cluster"))
        st.warning("**Cluster numbers and names can change across snapshots.** Clusters are numbered by size, and named "
                   "by comparing their medians with the lowest and highest third of active customers, for this date, "
                   "threshold and dataset only. Another date or dataset can give Cluster 1 a different group or name.",
                   icon=":material/swap_vert:")
        st.caption("**Exploratory:** another seed or number of clusters can draw different boundaries. The eight RFM "
                   "groups remain the dashboard's segmentation, and cluster membership is not a dormancy risk.")


def segment_data():
    """(cuts, reason, table, act) for the shared date and threshold; table and act are None when segments are unavailable."""
    cuts, reason = sg.availability(all_tx, as_of, threshold)
    if reason:
        return cuts, reason, None, None
    table = sg.rfm_table(all_tx, as_of)
    return cuts, reason, table, sg.assign(table, cuts, threshold)


def segments_section(cuts, reason, table, act):
    st.markdown("Compare eight groups based on how recently, how often, and how much active customers purchased.")
    st.caption("Descriptive groups of the customers active on the observation date, from purchases up to that date: "
               "not dormancy probabilities or permanent labels.")
    REFS = sg.reference_dates(DATA_START)   # Online Retail II: 2 – 30 Dec 2010; an uploaded file gets its own dates
    REF_START, REF_END = REFS.min(), REFS.max()
    REF_DATES = ", ".join(f"{d:%d %b %Y}" for d in REFS)
    if reason == "history_too_short":
        st.error(
            f"**No segments for this dataset.** Frequency and spend use the last {sg.WINDOW} days, and the cutoffs come "
            f"from the first weeks after a full {sg.WINDOW}-day window exists. That needs purchases through "
            f"{REF_END:%d %b %Y}; this dataset ends on {DATA_END:%d %b %Y}. Customer status still works.", icon=":material/block:")
        return
    if reason == "date_too_early":
        st.error(
            f"**No segments for {as_of:%d %b %Y}.** Segments start on {REF_END:%d %b %Y}, when the reference period for "
            "the cutoffs ends; an earlier date would be compared against later purchases. The date is unchanged, and "
            f"Status & Outreach and Customer History still work. Choose {REF_END:%d %b %Y} or later above the tabs.",
            icon=":material/block:")
        return
    if reason == "reference_too_small":
        st.error(f"Segments are not available: fewer than {sg.MIN_REFERENCE} reference customer rows to set cutoffs "
                 f"(active customers first observed at least {sg.REFERENCE_MIN_TENURE} days earlier, on {REF_DATES}).")
        return
    summ = sg.summary(act)
    if act.empty:
        st.info(f"**No segments for {as_of:%d %b %Y}:** no customer is active (recency under {threshold} days).",
                icon=":material/info:")
        return
    spend = act.groupby("segment")["monetary"].sum().reindex(sg.ORDER, fill_value=0)
    lead = spend.idxmax()
    text = (f"**{lead}: {summ.loc[lead, 'share']:.0%} of active customers, {spend[lead] / spend.sum():.0%} of active "
            f"customers' spend over the last {sg.WINDOW} days.**")
    drift = sg.NAMES["LHH"]
    if drift != lead and summ.loc[drift, "customers"] > 0:
        text += (f" Another {int(summ.loc[drift, 'customers']):,} **{drift}** customers ({summ.loc[drift, 'share']:.0%}) "
                 f"hold {spend[drift] / spend.sum():.0%}: {sg.DESCRIPTIONS['LHH'][0].lower()}{sg.DESCRIPTIONS['LHH'][1:-1]}, "
                 "a group to consider first for re-engagement.")
    top = summ[summ["customers"] == summ["customers"].max()]
    each = f"{int(top['customers'].iloc[0]):,} of {len(act):,} active customers ({top['share'].iloc[0]:.1%})"
    text += (f" Largest segment by count: **{top.index[0]}**, {each}." if len(top) == 1 else
             f" {len(top)} segments tie for largest by count: {', '.join(top.index)}, {each} each.")
    st.markdown(text)

    m = st.columns(4)
    m[0].metric("Active (segmented)", f"{len(act):,}", border=True)
    m[1].metric(f"{sg.NEW} (flag)", f"{int(act['new'].sum()):,}", border=True,
                help=f"Active customers whose first observed purchase was less than {sg.NEW_DAYS} days before the "
                     "observation date. A flag on top of the RFM segment, not a segment.")
    st.caption(f"**Cutoffs** from the reference dates {REF_DATES} ({cuts['n']:,} customer rows), fixed for every later "
               f"date: high R is a last purchase ≤ {cuts['recency']:g} days ago; high F is ≥ {cuts['frequency']:g} invoices "
               f"and high M ≥ {CUR}{cuts['monetary']:,.2f} in the last {sg.WINDOW} days. Dormant customers keep their "
               "status and get no segment.")
    info_link("View how segments and cutoffs are built", "segments")

    st.subheader("Customers by segment")
    codes = {v: k for k, v in sg.NAMES.items()}
    show = summ.reset_index().assign(code=lambda d: d["segment"].map(codes), pct=lambda d: d["share"] * 100,
                                     description=lambda d: d["code"].map(sg.DESCRIPTIONS))
    base = alt.Chart(show).encode(alt.Y("segment:N", sort=sg.ORDER, title=None, axis=alt.Axis(labelLimit=260)),
                                  alt.X("customers:Q", title="Active customers"))
    show_chart((base.mark_bar(color="#176D60", cornerRadiusEnd=4, height=16)
                     .encode(tooltip=["segment", "code", "customers", alt.Tooltip("share:Q", format=".1%")])
                 + base.mark_text(align="left", dx=4, fontSize=13, color="#172A2F").encode(text=alt.Text("customers:Q", format=",")))
                .properties(height=280))
    # A static table: eight rows whose descriptions wrap, so every column fits at desktop widths.
    st.table(show.assign(
        customers=show["customers"].map("{:,}".format), pct=show["pct"].map("{:.1f}%".format),
        recency=show["recency"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}"),
        frequency=show["frequency"].map(lambda v: "–" if pd.isna(v) else f"{v:.1f}"),
        monetary=show["monetary"].map(lambda v: "–" if pd.isna(v) else money_text(v)),
        tenure=show["tenure"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}"))
        [["segment", "code", "description", "customers", "pct", "new", "recency", "frequency", "monetary", "tenure"]]
        .rename(columns={"segment": "Segment", "code": "RFM", "description": "Description", "customers": "Customers",
                         "pct": "Share", "new": sg.NEW, "recency": "Days since last purchase",
                         "frequency": f"Invoices, last {sg.WINDOW} days", "monetary": f"Gross spend, last {sg.WINDOW} days",
                         "tenure": "Observed tenure (days)"})
        .set_index("Segment"))
    small = summ[(summ["customers"] > 0) & (summ["customers"] < 30)].index.tolist()
    st.caption("Days, invoices, spend and tenure are medians over the segment's customers."
               + (f" Fewer than 30 customers, so medians are unstable: {', '.join(small)}." if small else ""))

    customer_scatter(act)

    st.subheader("Inspect a segment", anchor="inspect")
    seg = st.selectbox("Segment", [s for s in sg.ORDER if summ.loc[s, "customers"] > 0], width=420,
                       format_func=lambda s: f"{s} ({summ.loc[s, 'customers']:,})")
    st.caption("Sorted by spend. Click a row to see that customer's purchases.")
    members = act[act["segment"] == seg].sort_values("monetary", ascending=False)
    picked = st.dataframe(
        members.reset_index()[["customer", "code", "new", "recency", "frequency", "monetary", "tenure"]], hide_index=True,
        width="stretch", height=280, on_select="rerun", selection_mode="single-row",
        key=f"members-{DATA_KEY}-{seg}-{as_of}-{threshold}",
        column_config={
            "customer": st.column_config.TextColumn("Customer ID"), "code": st.column_config.TextColumn("R F M"),
            "new": st.column_config.CheckboxColumn(sg.NEW),
            "recency": st.column_config.NumberColumn("Days since last purchase", format="%,d"),
            "frequency": st.column_config.NumberColumn(f"Invoices, last {sg.WINDOW} days", format="%,d"),
            "monetary": st.column_config.NumberColumn(f"Gross spend, last {sg.WINDOW} days", format=MONEY),
            "tenure": st.column_config.NumberColumn("Observed tenure (days)", format="%,d")})
    cust = members.index[(picked.selection.rows or [0])[0]]
    r = members.loc[cust]
    st.markdown(f"**Customer {cust} purchase timeline** (up to {as_of:%d %b %Y})")
    ct = all_tx[(all_tx["customer"] == cust) & (all_tx["date"] < pd.Timestamp(as_of) + pd.Timedelta(days=1))]
    show_timeline(ct, DATA_START, as_of, threshold, CUR)
    st.caption(f"Customer {cust}: recency {r.recency} days · {r.frequency} invoices and {CUR}{r.monetary:,.2f} in the last "
               f"{sg.WINDOW} days · first observed purchase {r.tenure} days before the as-of date · **{r.segment}** ({r.code})"
               + (f" · {sg.NEW} (flag)" if r.new else ""))

    st.subheader("Key limitations")
    st.markdown(
        f"""
- **Descriptive, not a forecast.** A segment summarizes purchases up to the observation date; it is not a dormancy
  probability or a permanent label.
- **Seasonality.** The cutoffs come from one month ({REF_START:%B %Y}), so the share of high-R customers changes with
  the time of year.
- **Shorter history.** Customers first seen less than {sg.WINDOW} days ago lean towards low F and low M.
- **Small segments** have unstable medians.
"""
    )


cuts, reason, table, act = segment_data()
tab_status, tab_history, tab_rfm, tab_pca = st.tabs(["Status & Outreach", "Customer History", "RFM Segments", "PCA Clusters"],
                                                    key="analytics-tab", on_change="rerun")
with tab_status:
    status_section()
with tab_history:
    history_section()
with tab_rfm:
    segments_section(cuts, reason, table, act)
with tab_pca:
    st.markdown("Explore four groups learned from purchase behavior and compare their typical recency, frequency, and "
                "spend.")
    if reason or act.empty:
        st.info(f"**No clusters for this snapshot.** Clusters use the active customers segmented in RFM Segments, and "
                "they are not available: " + (dashboard.segments_unavailable(reason, all_tx, as_of, threshold) if reason else
                                      f"no customer is active (recency under {threshold} days).")
                + " Status & Outreach and Customer History still work.", icon=":material/info:")
    else:
        cluster_view(act)

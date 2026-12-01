"""Info: three tabs. Pages (summary boxes and expandable page details), Data & Definitions, and Methods & Results
(the one copy of each method and exact-results table; the generated reports are shown as they are written).
Every figure is read from the code or the generated reports, so this page cannot drift from the dashboard.
Links from the analysis tabs open a tab and a section here with ?tab=...&section=..."""
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from core import dashboard
from core import segments as sg
from analysis import sensitivity as sv
from core import upload
from core.gemini_router import MODEL
from app_pages.shared import BUNDLED, INFO_TABS as TABS, load_invoices

W = dashboard.WARNING_WINDOW
query = st.query_params
section = query.get("section")


@st.cache_data
def bundled_cutoffs():
    """The Online Retail II RFM cutoffs at each dormancy threshold the dashboard offers."""
    inv = load_invoices()
    refs = sg.reference_dates(inv["date"].min().date())
    rows = []
    for t in (60, 90, 120):
        c = sg.cutoffs(inv, refs.max(), t, refs)
        rows.append({"Dormancy threshold": f"{t} days", "High R: last purchase within": f"{c['recency']:g} days",
                     "High F: invoices in 365 days": f"{c['frequency']:g} or more",
                     "High M: spend in 365 days": f"£{c['monetary']:,.2f} or more", "Reference rows": f"{c['n']:,}"})
    return pd.DataFrame(rows)


def status_ranges():
    """Markdown table of the recency range of each status at 60, 90 and 120 days, read off dashboard.classify."""
    rows = {}
    for t in (60, 90, 120):
        by = pd.Series(range(t + 1)).groupby(lambda r: dashboard.classify(r, t))
        rows[f"{t} days"] = {k: f"{v.min()}–{v.max()} days" for k, v in by}
        rows[f"{t} days"]["Dormant"] = f"{t} days or more"
    order = ["Engaged", "Approaching dormancy", "Dormant"]
    return ("| Threshold | " + " | ".join(order) + " |\n|---|---|---|---|\n"
            + "\n".join(f"| {t} | " + " | ".join(r[k] for k in order) + " |" for t, r in rows.items()))


def report_sections(path):
    """(intro, {'## heading': body}) of a generated report, with its ### headings shown one level smaller."""
    text = Path(path).read_text().split("\n", 1)[1]           # drop the report's own title
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    demote = lambda body: re.sub(r"^### ", "##### ", body, flags=re.M)
    return parts[0].strip(), {parts[i].strip(): demote(parts[i + 1]) for i in range(1, len(parts), 2)}


st.title("Info")
st.caption("What each page shows, the data and definitions behind the numbers, and the methods and exact results of "
           "the offline analyses.")
tab_pages, tab_data, tab_methods = st.tabs(list(TABS.values()), default=TABS.get(query.get("tab"), "Pages"))

# ---------------------------------------------------------------------------------------------------------------- Pages
with tab_pages:
    home, analytics, model = st.columns(3, gap="medium")
    with home, st.container(border=True, height="stretch", key="infolink-home"):
        st.page_link("app_pages/main_page.py", label="Home", icon=":material/arrow_forward:")
        st.markdown(
            f"""
- **Upload and check a CSV:** map your columns, run the quality checks and use your own transactions for this
  session.
- **Sample Dataset: Online Retail II:** open the demo on two years of real retail transactions.
- Minimum: columns `customer`, `invoice`, `date`, `amount`; {upload.MIN_HISTORY_DAYS} days of history for status,
  {upload.SEGMENT_HISTORY_DAYS} for RFM segments.
"""
        )
    with analytics, st.container(border=True, height="stretch", key="infolink-analytics"):
        st.page_link("app_pages/analytics_page.py", label="Customer Analytics", icon=":material/arrow_forward:")
        st.markdown(
            """
Four tabs that share the observation date and dormancy threshold set above them:

- **Status & Outreach:** status counts, Ask the Dashboard, the rule-based outreach watchlist, the already-dormant
  list and the recency distribution.
- **Customer History:** one customer's latest purchase, dormancy date and purchase timeline.
- **RFM Segments:** the eight groups, a customer scatterplot with your choice of axes and a segment drill-down.
- **PCA Clusters:** four exploratory groups learned from purchase behavior.
"""
        )
    with model, st.container(border=True, height="stretch", key="infolink-model"):
        st.page_link("app_pages/model_page.py", label="Model Analysis", icon=":material/arrow_forward:")
        st.markdown(
            """
Two tabs:

- **Alert Timing:** how many eventual dormancy events a weekly top-200 list would have caught 60, 30 and 7 days
  ahead, compared with random selection.
- **Model Sensitivity:** what one experimental model returns for two hypothetical customer profiles.
- Both are offline analyses of Online Retail II; no customer is scored.
"""
        )

    st.subheader("Easy to miss")
    with st.expander("Home", icon=":material/home:"):
        with st.expander("Uploads last for this session only"):
            st.markdown(
                """
- An uploaded file is used only after its checks pass and you click **Use this dataset**. It then replaces Online
  Retail II on Customer Analytics until you click **Open demo** or **Switch back to Online Retail II**.
- The file stays in this browser session's memory: it is not saved to disk, stored in a database or sent to another
  service, and it is gone when you close or reload the page.
- With an upload in use, typed questions are switched off and Model Analysis still shows Online Retail II only.
"""
            )
        with st.expander("When a file is rejected"):
            st.markdown(
                f"""
- No valid purchase rows are left after the checks (usually a wrong column mapping or date order).
- More than {upload.MAX_EXCLUDED_SHARE:.0%} of the rows cannot be used.
- The purchases span fewer than {upload.MIN_HISTORY_DAYS} days. With fewer than {upload.SEGMENT_HISTORY_DAYS} days
  the file is accepted, but RFM Segments and PCA Clusters stay unavailable.
- Files larger than {upload.MAX_UPLOAD_MB} MB cannot be uploaded.
"""
            )
    with st.expander("Customer Analytics", icon=":material/groups:", expanded=section == "questions"):
        with st.expander("Supported questions", expanded=section == "questions"):
            # The labels come from dashboard.INTENTS, the same list the chatbot answers from.
            st.markdown(
                "**Ask the Dashboard** answers these eight questions:\n\n"
                + "\n".join(f"- {question}" for question, _ in dashboard.INTENTS.values())
                + "\n\nOn the Online Retail II demo you can type them in your own words; the two buttons work on any "
                "dataset. Answers use the current snapshot settings: the dataset in use, the observation date and the "
                "dormancy threshold selected in Customer Analytics."
            )
        with st.expander("When Ask the Dashboard clears an answer"):
            st.markdown(
                f"""
- An answer stays while you switch tabs or visit other pages.
- It clears when the dataset, the observation date or the dormancy threshold changes, because it no longer
  describes the view.
- The two buttons always work. Typed questions work only on the Online Retail II demo: Google's Gemini API
  (`{MODEL}`) matches the question to one of eight supported questions, and the answer is calculated in the app.
"""
            )
        with st.expander("Settings carry across tabs and pages"):
            st.markdown(
                """
- The observation date and dormancy threshold above the tabs apply to all four tabs, and stay selected when you
  visit another page and come back.
- An observation date before the RFM reference period ends keeps working for Status & Outreach and Customer History;
  RFM Segments and PCA Clusters say why they are unavailable.
"""
            )
    with st.expander("Model Analysis", icon=":material/insights:"):
        with st.expander("A fixed 90-day dormancy definition"):
            st.markdown(
                """
- **Alert Timing** and **Model Sensitivity** always define dormancy as 90 days without a valid purchase. The
  threshold chosen in Customer Analytics does not change them.
- The status preview on Home's sample card also uses 90 days. Customer Analytics follows the threshold you choose.
"""
            )
        with st.expander("Online Retail II only"):
            st.markdown(
                """
- Both tabs are offline analyses of Online Retail II and never use an uploaded file; with an upload in use, a
  notice says so.
"""
            )

    st.subheader("Limits")
    st.markdown(
        """
- **Descriptive, not predictive.** Status, segments, the watchlist and clusters describe purchases up to the
  observation date. No customer on this website has a predicted risk.
- **The models are exploratory.** They were evaluated offline on Online Retail II only, on a test period that had
  already been inspected, and are not validated for use. They are never applied to uploaded data.
- **No outreach effect.** Nothing here shows that contacting a customer keeps them active.
- **Within the data only.** Results describe the dataset's own date range, not today. A future integration could
  refresh status from a sales system on a schedule; it is not part of this app.
"""
    )

# ------------------------------------------------------------------------------------------------- Data & Definitions
with tab_data:
    inv = load_invoices()
    st.subheader("Dataset coverage")
    st.markdown(
        f"""
- **Online Retail II** (UCI): a UK online retailer, {inv['date'].min():%d %b %Y} to {inv['date'].max():%d %b %Y};
  {inv['customer'].nunique():,} customers and {len(inv):,} valid purchase invoices. The final day is partial:
  purchases stop at midday.
- **Valid purchase invoice:** not a cancellation (C prefix); customer ID and date present; quantity and price above 0;
  at least one product line. Test and adjustment lines are dropped, and postage or fee lines count toward the amount
  but cannot make an invoice count on their own. A purchase fully cancelled on the same day is removed.
- **Amount** is the gross invoice total; returns are not netted. Cancellations on a later day are kept as purchases,
  because removing them would use information from after the observation date. Full counts:
  `processed/data_quality.md`.
"""
    )
    st.subheader("Purchases and dormancy")
    st.markdown(
        """
- **Recency:** days from the last valid purchase to the observation date (the end of that day).
- **Dormancy threshold:** 60, 90 or 120 days, chosen in Customer Analytics. Status by recency:
"""
    )
    st.markdown(status_ranges())
    st.markdown(
        """
- **Rule-based watchlist:** active customers approaching dormancy, closest to the threshold first, ties broken by
  higher gross spend.
- **Dormancy date if there is no further purchase:** last purchase day plus the threshold. A calendar rule, not a
  prediction.
"""
    )
    st.subheader("RFM features and cutoffs")
    st.markdown(
        f"""
- **R, recency:** as above. **F, frequency:** distinct valid invoices in the last {sg.WINDOW} days. **M, monetary:**
  gross spend on those invoices. **Observed tenure:** days since the first observed purchase.
- Each of R, F and M is **high** or **low** against a cutoff; a value equal to the cutoff counts as high (for R, a
  last purchase at or within the cutoff). The three letters give eight named groups; dormant customers get none.
- **{sg.NEW}:** a flag on top of the group, not a group: first observed purchase less than {sg.NEW_DAYS} days before
  the observation date.

Cutoffs for Online Retail II, which do not change with the observation date:
"""
    )
    st.dataframe(bundled_cutoffs(), hide_index=True, width="stretch")
    st.caption("How the cutoffs are learned: Methods & Results, RFM Segments. An uploaded file gets its own cutoffs "
               "from its own reference period.")
    st.subheader("Terms in the analyses")
    st.markdown(
        """
- **PC1 / PC2** (PCA Clusters): the two principal components, each a weighted mix of standardized recency, frequency
  and spend. The axis label gives the share of the variation each one keeps; the axes have no units.
- **Lead time** (Alert Timing): how many days before a customer's dormancy event the weekly list was drawn: 60, 30
  or 7 days, or up to 6 days more, because lists are weekly.
- **Matched event:** an observed dormancy event with a weekly list at the requested lead time inside the analysis
  period. Each lead time has its own matched events, so the three leads have different denominators.
- **Capture @200:** the share of a lead time's matched events whose customer was in that week's list of 200.
- **Random selection:** the capture expected from picking 200 active customers at random that week: 200 divided by
  the number of active customers.
"""
    )
    st.subheader("Uploaded data")
    st.markdown(
        f"""
- At least the columns `customer`, `invoice`, `date` and `amount`, in a CSV of up to {upload.MAX_UPLOAD_MB} MB, with
  {upload.MIN_HISTORY_DAYS} days of history for customer status and {upload.SEGMENT_HISTORY_DAYS} days for RFM
  segments. Invalid rows are left out and counted; zero or negative amounts are not subtracted from earlier purchases.
- Uploaded data get customer status, the watchlist, purchase histories, RFM segments and clusters, computed from the
  file alone. The Online Retail II models are never applied to them.
"""
    )
    with st.container(key="infolink-columns"):
        st.page_link("app_pages/main_page.py", label="See the full column table and formatting rules on Home",
                     icon=":material/arrow_forward:")
    st.subheader("Data and privacy")
    st.markdown(
        f"""
- **Sample data:** {BUNDLED['source']}.
- **Your uploads** stay in this browser session's memory: not saved to disk, stored in a database or sent to another
  service, and gone when you close or reload the page. On the hosted site that memory is on the hosting provider's
  server.
- **Gemini** receives only the typed question and routing instructions: no rows, customer IDs, settings or results.
"""
    )

# -------------------------------------------------------------------------------------------------- Methods & Results
with tab_methods:
    st.markdown("The method and exact results of each analysis, grouped by the page that shows it. The generated reports "
                "are shown as they are written, so each table appears once.")
    st.subheader("Customer Analytics")
    refs = sg.reference_dates("2009-12-01")
    st.markdown(f"**RFM Segments:** eight descriptive groups from high or low recency, frequency and spend, against "
                f"cutoffs fixed once from the reference dates {refs.min():%d %b} – {refs.max():%d %b %Y}.")
    with st.expander("RFM Segments", icon=":material/category:", expanded=section == "segments"):
        st.markdown(
            f"""
- **Cutoffs** are the medians of recency, frequency and spend among reference customers: customers who were active,
  and first observed at least {sg.REFERENCE_MIN_TENURE} days earlier, on {sg.REFERENCE_COUNT} weekly dates. These are
  the first dates with a full {sg.WINDOW}-day window: for Online Retail II, {refs.min():%d %b} to {refs.max():%d %b %Y}.
  An uploaded file uses the same rule on its own dates. Fewer than {sg.MIN_REFERENCE} reference rows: no segments.
- **Fixed afterwards.** The cutoffs never change with the observation date, and a date before the last reference
  date gets no segments, because segmenting it would use purchases made after it.
- **Why a {sg.WINDOW}-day window:** cumulative invoice counts and spend grow with the amount of history observed, so
  a cutoff on cumulative values would mean something different on every date.
- **{sg.NEW}:** first observed purchase less than {sg.NEW_DAYS} days before the observation date, with at least
  {sg.MIN_PRIOR} days of data before that purchase. The data start on 1 Dec 2009, so a "first" purchase may belong to
  a returning customer.
"""
        )
        with st.expander("Offline segment evaluation: later observed dormancy by segment"):
            seg_intro, seg_parts = report_sections("processed/segment_evaluation.md")
            st.markdown(seg_intro)
            for heading, body in seg_parts.items():
                st.markdown(f"#### {heading}\n{body}")
            st.caption("Source: `processed/segment_evaluation.md`, generated by `core/segments.py`. Not shown in the "
                       "dashboard, because later outcomes are not known on the observation date.")

    st.markdown(f"**PCA Clusters:** {sg.CLUSTERS} K-means clusters of the same active customers, drawn on two PCA axes; "
                "exploratory and recomputed for every snapshot.")
    with st.expander("PCA Clusters", icon=":material/scatter_plot:", expanded=section == "clusters"):
        st.markdown(
            f"""
- **Customers:** the active customers segmented in RFM Segments for the chosen date and threshold.
- **Features:** recency, log(1 + frequency) and log(1 + spend), each standardized to mean 0 and standard deviation 1.
  The logs keep a handful of very large buyers from forming clusters of their own: on raw values one cluster held
  6 customers.
- **K-means:** {sg.CLUSTERS} clusters, k-means++ starts, 10 restarts with a fixed random seed; the run with the lowest
  within-cluster sum of squares is kept. Clusters are numbered by size, so Cluster 1 is the largest.
- **PCA:** a singular value decomposition of the standardized features projects them to two dimensions for display;
  each axis shows its share of the variance. The sign of each component is fixed so the chart does not flip between
  runs.
- **When there are no clusters:** fewer than {sg.MIN_CLUSTER_CUSTOMERS} active customers, or fewer than
  {sg.CLUSTERS} distinct recency, frequency and spend profiles.
- Code: `clusters` in `core/segments.py` (NumPy only).
"""
        )

    st.subheader("Model Analysis")
    intro, parts = report_sections("processed/alert_timing.md")
    events = re.search(r"Observed events in the data: \*\*([\d,]+)\*\*", intro + "".join(parts.values())).group(1)
    st.markdown(f"**Alert Timing:** {events} observed dormancy events, each matched to the weekly top-200 lists drawn "
                "60, 30 and 7 days earlier, and compared with random selection.")
    with st.expander("Alert Timing", icon=":material/notifications:", expanded=section == "alert-timing"):
        st.markdown(
            """
**In plain language**

- **Dormancy event:** the first day a customer reached 90 days without a valid purchase, up to 08 Dec 2011, the last
  complete day of data. A later purchase does not undo it.
- **Matching lists to events:** every Thursday, each approach ranks all active customers using only purchases up to
  that day. For each event and each lead time, the list used is the latest Thursday at least 60, 30 or 7 days before
  the event, so the actual lead is up to 6 days longer.
- **Capture @200:** the share of a lead time's matched events whose customer was among that list's top 200. Random
  selection captures 200 divided by the number of active customers that week.
- **Retrospective:** events were chosen knowing the outcome, so on the alert date nobody knew which customers were
  60, 30 or 7 days from dormancy. The period overlaps data already inspected while building the models, and nothing
  here shows that contacting a customer prevents dormancy.

**Detailed report**
"""
        )
        st.markdown(intro)
        for heading, body in parts.items():
            results = heading.startswith("2.")
            with st.expander(heading + (": exact results" if results else ""),
                             expanded=section == "alert-timing" and results):
                st.markdown(body)
        st.caption("Source: `processed/alert_timing.md`, generated by `analysis/alert_timing.py`.")

    P = sv.load()
    D = P["threshold"]
    st.markdown(f"**Model Sensitivity:** one experimental logistic regression model (`{P['model']}`) for a fixed "
                f"{D}-day dormancy definition, with its test statistics and coefficients for each forecast horizon.")
    with st.expander("Model Sensitivity", icon=":material/tune:", expanded=section == "sensitivity"):
        st.markdown(
            f"""
- **Model:** `{P['model']}`: logistic regression on recency, tenure, frequency and spend, then Platt recalibration,
  fitted on Online Retail II. **Outcome:** reaching **{D} days** without a valid purchase within the forecast horizon.
- **Fitted** on {P['fitted_on']}; **recalibrated** on {P['calibrated_on']}.
- **Selection:** six candidate models were compared on a test period that had already been looked at; this one had
  the lowest eligible-group Brier score after the fact. The data end in December 2011, so no later holdout exists.
- **Reproducible:** every number comes from `processed/sensitivity_model.json`, written by `analysis/sensitivity.py`, which
  checks that it reproduces the offline evaluation's predictions on every weekly snapshot.
"""
        )
        rows = []
        for h, M in P["horizons"].items():
            t = M["test"]
            rows.append({"Horizon": f"{h} days" + (" (exploratory)" if M["exploratory"] else ""),
                         "Test rows": f"{t['rows']:,}", "Mean predicted": f"{t['mean_predicted']:.3f}",
                         "Observed": f"{t['observed']:.3f}", "AUC": f"{t['auc']:.3f}",
                         "Coefficients (recency, log tenure, log frequency, log spend)":
                             ", ".join(f"{c:+.2f}" for c in M["coef"][1:]),
                         "Calibrator a, b": f"{M['platt'][0]:.2f}, {M['platt'][1]:.2f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Test statistics are for eligible customers in the already-inspected test period. Coefficients are "
                   "per standard deviation.")
        with st.expander("Full model sensitivity report"):
            ms_intro, ms_parts = report_sections("processed/model_sensitivity.md")
            st.markdown(ms_intro)
            for heading, body in ms_parts.items():
                st.markdown(f"#### {heading}\n{body}")
            st.caption("Source: `processed/model_sensitivity.md`; the wider evaluation is in "
                       "`processed/model_evaluation.md`.")

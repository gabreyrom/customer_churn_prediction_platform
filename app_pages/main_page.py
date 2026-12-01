"""Home: the two starting points (upload and check a CSV, or explore Online Retail II) and the whole upload workflow:
template, required fields, column mapping, quality checks, activation and switching back to the bundled data."""
import pandas as pd
import streamlit as st

from core import dashboard
from core import upload
from app_pages.shared import BUNDLED, dataset, load_invoices

ss = st.session_state
inv, info = dataset()

st.html("""
<style>
.st-key-lifecycle_hero { background: #17403C; border-radius: 0.75rem; padding: 1.75rem 2.5rem 1.5rem; }
.st-key-lifecycle_hero h1 { color: #FFFFFF; font-size: clamp(2.25rem, 3vw, 3rem); line-height: 1.08;
    letter-spacing: -0.025em; padding: 0; }
.st-key-lifecycle_hero p { color: #E0EEE7; font-size: 1.125rem; line-height: 1.55; }
</style>
""")


def switch_back():
    ss.pop("uploaded", None)
    ss.pop("as_of", None)


with st.container(key="lifecycle_hero"):
    st.title("Protect your customer lifecycle")
    st.write("See who’s engaged, who’s close to dormancy, and who’s stopped buying. Use purchase history to build a "
             "shortlist for your next outreach cycle.")

sample = load_invoices()   # the bundled sample, whatever dataset is in use
upload_col, demo_col = st.columns(2, gap="medium")
with upload_col, st.container(border=True, height="stretch"):
    st.subheader("Upload and check a CSV")
    if not info["bundled"]:
        st.success(f"In use: **{info.get('file', info['name'])}** (this session only)", icon=":material/check_circle:")
    file = st.file_uploader("Transaction file (CSV)", type=["csv"])
    if file is not None:
        st.markdown(f"**{file.name}** selected. Next: [map the columns and check the file ↓](#check)")
    st.markdown(
        f"""
- **Minimum columns:** `customer`, `invoice`, `date`, `amount`
- **File:** CSV, up to {upload.MAX_UPLOAD_MB} MB
- **History:** {upload.MIN_HISTORY_DAYS} days for customer status, {upload.SEGMENT_HISTORY_DAYS} days for RFM segments
"""
    )
    st.download_button("Download CSV template", upload.template_csv(), "minimum_template.csv", "text/csv",
                       width="stretch", icon=":material/download:",
                       help="Synthetic data in the simplest layout: four columns, one row per invoice. "
                            "It passes every check and has enough history for RFM segments.")
    st.caption("Your file stays in this session's memory: it is not saved to disk or sent to another service. On the "
               "hosted site, that memory is on the hosting provider's server.")
    with st.expander("See data requirements"):
        st.markdown(
            f"""
**Upload guidelines**

| Column | Meaning | Example |
|---|---|---|
| `customer` | Who bought. Any stable identifier; kept as text | `C0042` |
| `invoice` | One purchase. Unique for each invoice | `SO-50017` |
| `date` | When the purchase was made. One format for the whole column | `2023-06-14` |
| `amount` | **Total purchase amount of that invoice.** Decimal point, no thousands separator, no negative values | `1250.50` |

- **File:** CSV (comma, semicolon, tab or pipe separated), up to {upload.MAX_UPLOAD_MB} MB.
- **Other column names are fine:** you choose which column is which after uploading. Extra columns are ignored.
- **Invoice lines instead of whole invoices?** Choose *One row per invoice line* under “Each row is”: rows with the same
  invoice identifier are added up into one invoice. If the file has a unit price and a quantity, map both.
  Choose *One row per invoice* only when each invoice appears once; repeated identifiers are then treated as duplicates.
- **History needed:** at least **{upload.MIN_HISTORY_DAYS} days** between the first and last purchase for customer
  status, and at least **{upload.SEGMENT_HISTORY_DAYS} days** (about 13 months) for RFM segments. With less than that,
  status still works and the RFM Segments tab explains why it cannot.
- **Invalid rows are left out and counted:** missing customer or invoice, unreadable or future date, amount that is not
  a number. If more than {upload.MAX_EXCLUDED_SHARE:.0%} of the rows are left out, the file cannot be used.
- **Cancellations and refunds:** rows with a zero or negative amount are left out. They are **not subtracted** from the
  original purchase, which still counts in full.
- **What you get:** customer status, the rule-based watchlist, purchase timelines and RFM segments, computed from your
  file only. Segment cutoffs come from an early reference period **inside your file**, never from Online Retail II.
- **Descriptive analysis only.** The Online Retail II prediction model is not applied to uploaded data: it was trained
  on one retailer and is not validated even there.
"""
        )
        st.download_button("Download a sample file with problems", upload.sample_csv(), "sample_transactions.csv",
                           "text/csv", icon=":material/download:",
                           help="For trying the quality checks. Synthetic data in a different layout: semicolons, "
                                "day-first dates, invoice lines with quantity and unit price, extra columns and a few "
                                "unusable rows.")
with demo_col, st.container(border=True, height="stretch"):
    st.subheader("Sample Dataset: Online Retail II")
    st.write("See how the dashboard works with two years of transactions from a UK online retailer.")
    if st.button("Open demo", type="primary", width="stretch"):
        switch_back()
        st.switch_page("app_pages/analytics_page.py")
    st.caption("Opens Customer Analytics: status counts, Ask the Dashboard, the outreach watchlist and segments."
               + ("" if info["bundled"] else f" This replaces **{info['name']}** with Online Retail II."))
    st.markdown(
        f"""
- **Dates:** {sample['date'].min():%d %b %Y} – {sample['date'].max():%d %b %Y}
- **Customers:** {sample['customer'].nunique():,}
- **Invoices:** {len(sample):,}
- **Source:** {BUNDLED['source']}
"""
    )
    end = sample["date"].max()
    c = dashboard.status_counts(sample, end.date(), 90)
    st.markdown(f"**As of {end:%d %b %Y}** (90-day threshold): {c['Dormant']:,} dormant, "
                f"{c['Approaching dormancy']:,} approaching dormancy, {c['Engaged']:,} engaged.")
    if not info["bundled"]:
        st.button("Switch back to Online Retail II", on_click=switch_back, width="stretch",
                  help=f"Stay on Home and use Online Retail II again. {info['name']} is removed from this session.")


def check_file(file):
    """Preview, column mapping, quality checks and activation for the selected file. Returns early at each gate."""
    data = file.getvalue()
    try:
        preview = upload.read_table(data, nrows=200)
    except Exception as e:  # unreadable file: show the reason instead of a traceback
        st.error(f"The file could not be read as CSV: {e}")
        return
    st.caption(f"First rows of **{file.name}** ({len(data) / 1e6:.1f} MB, {len(preview.columns)} columns):")
    st.dataframe(preview.head(5), hide_index=True, width="stretch")

    st.markdown("**Map the columns**")
    guess = upload.guess_mapping(list(preview.columns))
    FIELDS = {"customer": "Customer identifier", "invoice": "Invoice / transaction identifier", "date": "Transaction date",
              "amount": "Purchase amount (or unit price)", "quantity": "Quantity (optional)"}
    options = ["(none)", *preview.columns]
    mapping = {}
    for col, (field, label) in zip(st.columns(5), FIELDS.items()):
        pick = col.selectbox(label, options, index=options.index(guess[field]) if guess[field] else 0,
                             key=f"map-{field}-{file.file_id}")
        mapping[field] = None if pick == "(none)" else pick
    GRAINS = {"One row per invoice line (rows of an invoice are added up)": "line",
              "One row per invoice (repeated identifiers are duplicates)": "invoice"}
    repeats = preview[mapping["invoice"]].duplicated().any() if mapping["invoice"] else True
    grain = st.radio("Each row is", list(GRAINS), index=0 if repeats else 1, key=f"grain-{file.file_id}", horizontal=True)
    c1, c2, c3 = st.columns(3)
    ORDERS = {"Detect automatically": None, "Day first (31/12/2024)": True, "Month first (12/31/2024)": False}
    order = c1.selectbox("Date order", list(ORDERS), help="Only matters for dates written like 03/04/2024.")
    name = c2.text_input("Dataset name", file.name.rsplit(".", 1)[0][:40])
    currency = c3.text_input("Currency symbol (optional)", "", max_chars=3)

    key = (file.file_id, tuple(mapping.items()), order, grain)
    if st.button("Check this file", type="primary"):
        with st.spinner("Reading and checking the file…"):
            try:
                raw = upload.read_table(data, usecols=[c for c in mapping.values() if c])
                ss["checked"] = {"key": key, "res": upload.to_invoices(raw, mapping, ORDERS[order], grain=GRAINS[grain])}
            except Exception as e:
                ss["checked"] = {"key": key, "res": {"invoices": None, "summary": {}, "warnings": [],
                                                     "errors": [f"The file could not be processed: {e}"]}}
    checked = ss.get("checked")
    if not checked or checked["key"] != key:
        st.caption("Choose the columns, then check the file. Nothing is used until the checks pass and you confirm.")
        return

    res, s = checked["res"], checked["res"]["summary"]
    st.subheader("Quality summary")
    for e in res["errors"]:
        st.error(e, icon=":material/block:")
    for w in res["warnings"]:
        st.warning(w, icon=":material/warning:")
    if "invoices" in s:
        m = st.columns(4)
        m[0].metric("Rows read", f"{s['rows']:,}", border=True)
        m[1].metric("Rows used", f"{s['rows_used']:,}", f"-{s['rows_excluded']:,} excluded" if s["rows_excluded"] else None,
                    delta_color="off", border=True)
        m[2].metric("Invoices", f"{s['invoices']:,}", border=True)
        m[3].metric("Customers", f"{s['customers']:,}", border=True)
        facts = {
            "Purchase history": f"{s['start']:%d %b %Y} – {s['end']:%d %b %Y} ({s['history_days']:,} days)",
            "Total purchase amount": f"{currency}{s['total_amount']:,.2f}",
            "Rows per invoice (average)": f"{s['lines_per_invoice']:.1f}",
            "Rows identical to another row on the mapped columns": f"{s['identical_rows']:,}"
            + (" (dropped as copies)" if GRAINS[grain] == "invoice" else " (kept: different products can look the same)"),
            "Customers with more than one invoice": f"{s['repeat_customers']:.0%}",
            "RFM segments available from": f"{s['segments_from']:%d %b %Y}" if s["segments_from"] is not None
            else "not available (history too short)",
            **{f"Excluded: {k}": f"{v:,} rows" for k, v in s["excluded"].items()},
        }
        st.dataframe(pd.DataFrame({"Check": list(facts), "Result": list(facts.values())}), hide_index=True, width="stretch")
    elif s:
        st.dataframe(pd.DataFrame({"Check": [f"Excluded: {k}" for k in s["excluded"]],
                                   "Result": [f"{v:,} rows" for v in s["excluded"].values()]}),
                     hide_index=True, width="stretch")

    if res["errors"]:
        st.info("This file cannot be used yet. Fix the points above (or change the mapping) and check again. "
                f"The dataset in use is still **{info['name']}**.")
        return
    st.success("The checks passed. Only the valid rows will be used.")
    if st.button("Use this dataset", type="primary"):
        ss["uploaded"] = {"invoices": res["invoices"],
                          "info": {"name": name or "Uploaded data",
                                   "source": f"Uploaded file “{name or file.name}”: valid purchases only",
                                   "currency": currency, "bundled": False, "file": file.name}}
        ss.pop("as_of", None)       # the shared date restarts at the end of the new dataset; the threshold is kept
        ss.pop("checked", None)
        st.switch_page("app_pages/analytics_page.py")


if file is not None:
    st.header("Check your file", anchor="check")
    check_file(file)

st.divider()
st.caption(
    "**About this demo**  \n"
    "This demo shows how a retail team can use purchase history to understand customer activity and prioritize "
    "outreach. Explore the sample dataset or upload your own transaction file. A production deployment would connect "
    "to the company’s transaction systems, refresh the analysis on a schedule, and validate any predictive model on the "
    "company’s own data before using it to guide outreach."
)

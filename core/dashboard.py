"""Calculations shared by the Customer status page and the Ask the Dashboard answers. Pandas only, no Streamlit.

Each answer is a handler looked up by a stable intent ID in INTENTS. The shortcut buttons and typed questions (routed
to an intent by gemini_router.py) call the same code:
answer(intent, invoices, info, as_of, threshold) -> {"intent", "question", "text", "context", ...}.
"""
import pandas as pd

from core import segments as sg

WARNING_WINDOW = 30  # days before the threshold that count as "approaching"


def classify(recency, threshold):
    if recency >= threshold:
        return "Dormant"
    if recency >= threshold - WARNING_WINDOW:
        return "Approaching dormancy"
    return "Engaged"


def status_table(inv, as_of, threshold):
    """One row per customer with a valid purchase on or before the end of `as_of`: last purchase, frequency and
    monetary over the whole observed history, recency and status. The table behind the Customer status page."""
    tx = inv[inv["date"] < pd.Timestamp(as_of) + pd.Timedelta(days=1)]
    rfm = tx.groupby("customer").agg(last=("date", "max"), frequency=("invoice", "nunique"), monetary=("amount", "sum"))
    rfm["recency"] = (pd.Timestamp(as_of) - rfm["last"].dt.normalize()).dt.days
    rfm["status"] = rfm["recency"].apply(classify, threshold=threshold)
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm


def segments_unavailable(reason, inv, as_of, threshold):
    """Plain-language reason for a `segments.availability` refusal; the same reasons the Customer segments page gives."""
    refs = sg.reference_dates(inv["date"].min().date())
    return {
        "history_too_short": f"this dataset ends on {inv['date'].max():%d %b %Y}, but the segment cutoffs need purchases "
                             f"through {refs.max():%d %b %Y} (the first weeks with a full {sg.WINDOW}-day window).",
        "date_too_early": f"the cutoffs are learned from purchases up to {refs.max():%d %b %Y}, so segments start on that "
                          f"date. Segmenting {pd.Timestamp(as_of):%d %b %Y} would use purchases made after it.",
        "reference_too_small": f"fewer than {sg.MIN_REFERENCE} reference customer rows to set the cutoffs.",
    }[reason]


def status_counts(inv, as_of, threshold):
    """Customers per status and in total: the numbers in the Customer status summary tiles."""
    c = status_table(inv, as_of, threshold)["status"].value_counts()
    return {**{s: int(c.get(s, 0)) for s in ("Engaged", "Approaching dormancy", "Dormant")}, "total": int(c.sum())}


def dormant_count(inv, as_of, threshold):
    n = status_counts(inv, as_of, threshold)["Dormant"]
    return {"value": n, "text": f"**{n:,}** customers are dormant: no valid purchase for {threshold} days or more."}


def approaching_count(inv, as_of, threshold):
    n = status_counts(inv, as_of, threshold)["Approaching dormancy"]
    return {"value": n, "text": f"**{n:,}** customers are approaching dormancy: still active, with their last valid "
                                f"purchase {threshold - WARNING_WINDOW} to {threshold - 1} days ago."}


def engaged_count(inv, as_of, threshold):
    n = status_counts(inv, as_of, threshold)["Engaged"]
    return {"value": n, "text": f"**{n:,}** customers are engaged: last valid purchase fewer than "
                                f"{threshold - WARNING_WINDOW} days ago."}


def total_customers(inv, as_of, threshold):
    n = status_counts(inv, as_of, threshold)["total"]
    return {"value": n, "text": f"**{n:,}** customers have at least one valid purchase on or before "
                                f"{pd.Timestamp(as_of):%d %b %Y}."}


def dormant_percentage(inv, as_of, threshold):
    c = status_counts(inv, as_of, threshold)
    if c["total"] == 0:
        return {"value": None, "text": "The dormant percentage is not available: no customer has a valid purchase on "
                                       "or before this date."}
    share = c["Dormant"] / c["total"]
    return {"value": share, "text": f"**{share:.1%}** of customers are dormant ({c['Dormant']:,} of {c['total']:,} "
                                    f"customers with a purchase so far)."}


def dormancy_threshold(inv, as_of, threshold):
    return {"value": threshold, "text": f"A customer counts as dormant after **{threshold} days** without a valid "
                                        "purchase (the threshold selected above)."}


def snapshot_date(inv, as_of, threshold):
    return {"value": pd.Timestamp(as_of), "text": f"This snapshot is as of **{pd.Timestamp(as_of):%d %b %Y}**: only "
                                                  "purchases on or before this date are used."}


def largest_rfm_segment(inv, as_of, threshold):
    cuts, reason = sg.availability(inv, as_of, threshold)
    if reason:
        return {"segments": None, "text": f"RFM segments are not available: {segments_unavailable(reason, inv, as_of, threshold)} "
                                          "The dormant count is unaffected."}
    act = sg.assign(sg.rfm_table(inv, as_of), cuts, threshold)
    if act.empty:
        return {"segments": None, "text": f"No customer is active (recency under {threshold} days), so no one is "
                                          "segmented. The dormant count is unaffected."}
    summ = sg.summary(act)
    top = summ[summ["customers"] == summ["customers"].max()]
    rows = [(seg, int(r.customers), r.share) for seg, r in top.iterrows()]
    parts = [f"**{seg}**, {n:,} of {len(act):,} segmented active customers ({share:.1%})" for seg, n, share in rows]
    lead = "The largest RFM segment is " if len(rows) == 1 else f"{len(rows)} RFM segments tie for largest: "
    return {"segments": rows, "segmented": len(act), "text": lead + "; ".join(parts) + "."}


INTENTS = {  # stable intent ID -> (example question, handler)
    "dormant_count": ("How many customers are dormant?", dormant_count),
    "approaching_count": ("How many customers are approaching dormancy?", approaching_count),
    "engaged_count": ("How many customers are engaged?", engaged_count),
    "largest_rfm_segment": ("Which RFM segment is largest?", largest_rfm_segment),
    "total_customers": ("How many customers are in this snapshot?", total_customers),
    "dormant_percentage": ("What percentage of customers are dormant?", dormant_percentage),
    "dormancy_threshold": ("How many days without a purchase count as dormant?", dormancy_threshold),
    "snapshot_date": ("What date is this snapshot based on?", snapshot_date),
}
SHORTCUTS = ["dormant_count", "largest_rfm_segment"]  # the buttons; they work without Gemini and on uploaded data


def answer(intent, inv, info, as_of, threshold):
    question, handler = INTENTS[intent]
    out = handler(inv, as_of, threshold)
    return {**out, "intent": intent, "question": question,
            "context": f"Dataset: {info['name']} · As of: {pd.Timestamp(as_of):%d %b %Y} · Dormancy threshold: {threshold} days"}


if __name__ == "__main__":  # python dashboard.py: both answers on Online Retail II, 9 Dec 2011, 90 days
    inv = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    for intent in INTENTS:
        a = answer(intent, inv, {"name": "Online Retail II"}, "2011-12-09", 90)
        print(a["question"], "->", a["text"], f"({a['context']})")

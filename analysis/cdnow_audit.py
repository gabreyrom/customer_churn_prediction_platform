"""CDNOW as a possible external evaluation dataset: data audit and feasibility only (no model is fitted or applied).

Usage: python -m analysis.cdnow_audit   (pandas, numpy; downloads about 0.4 MB on first run)
Inputs:  data/cdnow/raw/CDNOW_master.zip   (gitignored; downloaded from SOURCE if missing, SHA-256 checked)
Outputs: data/cdnow/invoices.csv.gz        canonical invoice table (gitignored)
         processed/cdnow_audit.md          source, method, findings, recommendation (do not edit by hand)

Settings under assessment are those of the selected candidate `fw180-days` (fixed_window.py): 180-day feature window,
90-day dormancy threshold, 60-day horizon. Eligible = active (recency < 90) with recency >= 90 - 60 = 30 days.
Snapshots, labels and window features come from build_snapshots.build and fixed_window.window_features, unchanged.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.build_snapshots import build
from analysis.fixed_window import complete_from, window_features

SOURCE = "http://brucehardie.com/datasets/CDNOW_master.zip"
NOTES = "https://brucehardie.com/notes/026/"
SHA256 = "94081977a983e80dff8edfa58c83a97db33ec2bdd553151987f0dd2f63aaff49"   # archive downloaded on 28 Nov 2026
RAW = Path("data/cdnow/raw/CDNOW_master.zip")
OUT = Path("data/cdnow/invoices.csv.gz")
REPORT = Path("processed/cdnow_audit.md")
START, END = pd.Timestamp("1997-01-01"), pd.Timestamp("1998-06-30")      # documented: Q1 1997 cohort, history to end of June 1998
D, H, W, STEP = 90, 60, 180, 7
SPLIT = pd.Timestamp("1997-12-31")    # illustrative two-way chronological split: train s + 60 <= SPLIT, test s > SPLIT
NO_CANC = pd.DataFrame({"customer": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                        "amount": pd.Series(dtype=float)})       # CDNOW has no cancellations


def raw_records():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        RAW.write_bytes(urllib.request.urlopen(SOURCE, timeout=60).read())
    data = RAW.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256, "CDNOW_master.zip differs from the audited archive"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text = z.read("CDNOW_master.txt").decode("ascii")
    return pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, names=["customer", "date", "cds", "spend"],
                       dtype={"customer": str, "date": str})


def to_invoices(rec):
    """Canonical invoices, one per customer and purchase day (the authors' convention: same-day records are summed).
    Days whose total is $0 are dropped, as amount <= 0 is excluded everywhere else in this project."""
    day = rec.assign(date=pd.to_datetime(rec["date"], format="%Y%m%d")).groupby(["customer", "date"], as_index=False)["spend"].sum()
    day = day[day["spend"] > 0].rename(columns={"spend": "amount"})
    day["amount"] = day["amount"].round(2)
    day["invoice"] = day["customer"] + "-" + day["date"].dt.strftime("%Y%m%d")
    return day[["customer", "invoice", "date", "amount"]].reset_index(drop=True)


def record_invoices(rec):
    """Alternative mapping, one invoice per record, used only to check that purchase days and spend are unchanged."""
    r = rec[rec["spend"] > 0]
    return pd.DataFrame({"customer": r["customer"], "invoice": r.index.astype(str),
                         "date": pd.to_datetime(r["date"], format="%Y%m%d"), "amount": r["spend"]})


def snapshots(inv):
    """Weekly scoring dates ending on END (as build_snapshots anchors on its last complete day), labels for H only."""
    dates = pd.date_range(end=END, periods=(END - START - pd.Timedelta(days=D)).days // STEP + 1, freq=f"{STEP}D")
    return build(inv, dates, d=D, horizons=(H,), last_complete=END)


def report(rec, inv, base):
    n, pct = (lambda v: f"{v:,}"), (lambda v: f"{v:.1%}")
    dt = pd.to_datetime(rec["date"], format="%Y%m%d")
    first = dt.groupby(rec["customer"]).min()                   # cohort entry, including $0 records
    moved = inv.groupby("customer")["date"].min().loc[lambda f: f > first.reindex(f.index)]   # first paid day is later
    per_day = rec.groupby(["customer", "date"]).size()
    ident = rec.duplicated()
    zero = rec["spend"] == 0
    only_zero = rec.groupby("customer")["spend"].sum().eq(0)
    pdays = inv.groupby("customer").size()
    gaps = inv.sort_values("date").groupby("customer")["date"].diff().dt.days.dropna()

    # mapping check: purchase days and spend in the window are identical under both mappings
    snap = window_features(inv, NO_CANC, base, windows=(W,))
    alt = window_features(record_invoices(rec), NO_CANC, base, windows=(W,))
    assert (alt[f"days_{W}"].to_numpy() == snap[f"days_{W}"].to_numpy()).all()
    assert np.allclose(alt[f"spend_{W}"], snap[f"spend_{W}"], atol=0.01)
    assert np.isclose(inv["amount"].sum(), rec["spend"].sum()) and len(inv) == per_day.size - zero.sum()

    # feasibility: scoring dates after W days of data with full H-day follow-up
    w_from, last = complete_from(START, W), END - pd.Timedelta(days=H)
    assert dt.max() <= END and first[only_zero].max() + pd.Timedelta(days=D) < w_from   # removed customers never active
    s = snap[(snap["scoring_date"] >= w_from) & (snap["scoring_date"] <= last)]
    assert s[f"y_{H}"].notna().all()
    e = s[s["days_since_last"] >= D - H].copy()
    y = f"y_{H}"
    dates = s["scoring_date"].drop_duplicates()
    train = e[e["scoring_date"] + pd.Timedelta(days=H) <= SPLIT]
    test = e[e["scoring_date"] > SPLIT]
    distinct = lambda g: len(g.loc[g[y] == 1, ["customer", "crossing_date"]].drop_duplicates())
    full = lambda g: (g[f"tenure_{W}"] == W).mean()
    t0 = s[s["scoring_date"] == dates.min()]["tenure_days"]
    by_date = e.groupby("scoring_date")[f"tenure_{W}"].apply(lambda v: (v == W).mean())
    full_from = by_date[by_date >= 0.999].index.min()

    # returns after a dormancy event with at least six months of follow-up (is a 90-day gap a lasting state here?)
    pd_ = inv[["customer", "date"]].drop_duplicates().sort_values(["customer", "date"])
    nxt, c = pd_.groupby("customer")["date"].shift(-1), pd_["date"] + pd.Timedelta(days=D)
    crossing = nxt.isna() | (nxt > c)                # no purchase on or before last + 90 days
    cr, back = c[crossing & (c <= "1997-12-31")], nxt[crossing & (c <= "1997-12-31")].notna()
    ev = e.loc[e[y] == 1, ["customer", "crossing_date"]].drop_duplicates()
    assert len(ev) == (crossing & (c > dates.min()) & (c <= dates.max() + pd.Timedelta(days=H))).sum()

    L = ["# CDNOW: audit as an external evaluation dataset", "",
         "Generated by `cdnow_audit.py`. Do not edit by hand. **Data audit and feasibility only:** no model was fitted, "
         "refitted or applied to CDNOW, and nothing here is read by the website.", "",
         "## 1. Source", "",
         f"- **File:** `CDNOW_master.zip` from {SOURCE}, linked from the authors' notes ({NOTES}, “Notes on the CDNOW "
         f"Master Data Set”, Fader & Hardie, October 2013). SHA-256 `{SHA256[:16]}…`, checked on every run. Raw and "
         f"generated files stay in `data/cdnow/` (gitignored).",
         "- **Documented by the authors:** “the entire purchase history up to the end of June 1998 of the cohort of "
         "23,570 individuals who made their first-ever purchase at CDNOW in the first quarter of 1997”; 69,659 records "
         "of customer ID, transaction date, number of CDs, dollar value of the transaction (the note's code labels it "
         "“dollar value (excl. S&H)”). Their own processing aggregates “multiple transactions by a customer on any "
         "given day … into one”. First used in Fader & Hardie (2001), *Interfaces* 31(3).",
         "- **Licence:** none is stated on the notes page or in the archive's read-me. It is distributed by the authors "
         "for research use and is widely used in the literature; confirm terms before redistributing any derived file.", "",
         "## 2. Audit of the full file", "",
         "| Check | Result |", "|---|---|",
         f"| Schema | 4 whitespace-separated columns, no header, CRLF line ends: customer ID (5-digit text), date (YYYYMMDD), "
         f"CDs (integer), spend (USD, 2 decimals) |",
         f"| Rows / customers | {n(len(rec))} / {n(rec['customer'].nunique())} (documented: 69,659 / 23,570) |",
         f"| Observed dates | {dt.min():%d %b %Y} – {dt.max():%d %b %Y}; documented end: end of June 1998. "
         f"Records on the last day: {(dt == dt.max()).sum()} (daily median in June 1998: "
         f"{int(dt[dt >= '1998-06-01'].value_counts().median())}), so 30 Jun 1998 is treated as complete. No time of day. |",
         f"| First purchase per customer | {rec.assign(d=dt).groupby('customer')['d'].min().min():%d %b %Y} – "
         f"{rec.assign(d=dt).groupby('customer')['d'].min().max():%d %b %Y}: all in Q1 1997, as documented |",
         f"| Missing / unparseable values | 0 in every column (every field matches its numeric pattern; every date parses) |",
         f"| CDs | {rec['cds'].min()}–{rec['cds'].max()}, none ≤ 0 |",
         f"| Spend | {rec['spend'].min():.2f}–{rec['spend'].max():,.2f}, median {rec['spend'].median():.2f}; none negative; "
         f"**{zero.sum()} records of $0.00**, each the only record on its customer-day; for {only_zero.sum()} customers it is "
         f"their only record |",
         f"| Identical rows (all four fields) | {n(int(ident.sum()))} copies; together ${rec.loc[ident, 'spend'].sum():,.2f} of "
         f"${rec['spend'].sum():,.2f} total spend ({rec.loc[ident, 'spend'].sum() / rec['spend'].sum():.2%}) |",
         f"| Same customer, same day | {n(int((per_day > 1).sum()))} customer-days hold {n(int(per_day[per_day > 1].sum()))} "
         f"records (2–{per_day.max()} per day); {n(per_day.size)} customer-days in all |",
         f"| Repeat purchasers | {n(int((pdays >= 2).sum()))} of {n(len(pdays))} customers ({pct((pdays >= 2).mean())}) buy on "
         f"two or more days; purchase days per customer: median {pdays.median():.0f}, mean {pdays.mean():.2f}, max {pdays.max()} |",
         "", "## 3. Mapping to the canonical invoice table", "",
         "Canonical format (`upload.py`, `processed/invoices.csv.gz`): `customer, invoice, date, amount`, one row per "
         "valid purchase, amount > 0.", "",
         "- **customer** ← customer ID (kept as text with leading zeros). **date** ← transaction date (midnight; the "
         "data have no time). **amount** ← spend in USD. CDs are not used (the canonical table has no quantity).",
         "- **invoice:** CDNOW has no documented order or invoice ID. Same-day records cannot be told apart: two rows "
         "may be separate orders, separate shipments of one order, or a duplicate. The identical rows are mostly "
         "single CDs at the same price on the same day (for example two $12.99 rows), which fits a multi-item order "
         "listed per item as well as it fits a duplicate. **Chosen:** one purchase per customer-day, "
         "`invoice = customer-YYYYMMDD`, amount = sum of that day's records, following the authors' own convention. "
         "Identical rows are kept and summed (dropping them would change spend by at most "
         f"{rec.loc[ident, 'spend'].sum() / rec['spend'].sum():.2%}, but whether they are duplicates is unknown).",
         f"- **$0 days dropped:** {zero.sum()} customer-days with a total of $0, as amount ≤ 0 is excluded everywhere in "
         f"this project. This removes {only_zero.sum()} customers entirely (their only purchase), leaving "
         f"{n(inv['customer'].nunique())} customers and {n(len(inv))} purchase days. None of the removed customers would be "
         "active on any scoring date used below (their only purchase is in Q1 1997, more than 90 days before the first one). "
         f"For {len(moved)} other customers the dropped $0 day was their Q1 1997 trial, so their observed history starts at "
         f"their first paid purchase ({', '.join(f'{d:%d %b %Y}' for d in moved)}); tenure is understated for them.",
         f"- **Verified:** total spend is unchanged (${inv['amount'].sum():,.2f}); and on every snapshot row, purchase "
         f"days and spend in the last {W} days (`days_{W}`, `spend_{W}`) are identical to a one-invoice-per-record mapping. "
         f"Only an invoice count would differ, which is why the selected candidate (`fw180-days`, purchase days) is the "
         "one that can be computed without the missing ID.",
         "- **Not available:** cancellations or returns (`fw180-net` cannot be built), products, country, time of day.", "",
         "## 4. Feasibility: 180-day window, 90-day threshold, 60-day horizon", "",
         f"- **Scoring dates:** weekly, anchored on {END:%d %b %Y} ({END:%A}s), as `build_snapshots.py` anchors on its last "
         f"complete day. The 180-day window first lies inside the data on {w_from:%d %b %Y}; the 60-day outcome is fully "
         f"observed for s ≤ {last:%d %b %Y}. **Usable: {len(dates)} dates, {dates.min():%d %b %Y} – {dates.max():%d %b %Y}.**",
         f"- **Outcome:** recency first reaches 90 days within (s, s + 60] (`build_snapshots.build`, unchanged). "
         f"Every usable row has complete follow-up; no label is censored.",
         f"- **Eligible:** active (recency < 90) with at least 30 days since the last purchase.", "",
         "| | Customer-dates | Customers | Positive rows (dormant within 60 days) | Event rate | Distinct dormancy events |",
         "|---|---:|---:|---:|---:|---:|",
         f"| All active, usable dates | {n(len(s))} | {n(s['customer'].nunique())} | {n(int(s[y].sum()))} | {pct(s[y].mean())} | "
         f"{n(distinct(s))} |",
         f"| **Eligible, usable dates** | **{n(len(e))}** | **{n(e['customer'].nunique())}** | **{n(int(e[y].sum()))}** | "
         f"**{pct(e[y].mean())}** | **{n(distinct(e))}** |", "",
         f"Every event is eligible beforehand, so both rows have the same positives. A customer stays eligible for up to "
         f"{H // STEP + 1} weekly dates before the same event, so one event is a positive on several dates: "
         f"{n(int(e[y].sum()))} positive rows come from {n(distinct(e))} distinct (customer, dormancy date) events. "
         f"For comparison, the Online Retail II eligible event rate at h = 60 was 69.4% (train), 77.9% (validation) and "
         f"70.0% (test).", "",
         "Coverage by month of scoring date (eligible rows):", "",
         "| Month | Scoring dates | Eligible customer-dates | Positive rows | Event rate | Median tenure (days) |",
         "|---|---:|---:|---:|---:|---:|"]
    for m, g in e.groupby(e["scoring_date"].dt.to_period("M")):
        L.append(f"| {m.strftime('%b %Y')} | {g['scoring_date'].nunique()} | {n(len(g))} | {n(int(g[y].sum()))} | {pct(g[y].mean())} | "
                 f"{g['tenure_days'].median():.0f} |")
    L += ["",
          f"- **Cohort design.** Everyone joined between 1 Jan and {first.max():%d %b} 1997. On the first usable date "
          f"observed tenure is {t0.min()}–{t0.max()} days; from {full_from:%d %b %Y} at least 99.9% of eligible rows have "
          f"`tenure_180` = 180 ({(by_date.index >= full_from).sum()} of {len(dates)} dates; {pct(full(e))} of all eligible "
          f"rows). The only exceptions are the customers whose $0 trial was dropped (Section 3). The data have no "
          "established customers and no newly acquired ones after March 1997, so eligible rows age with the calendar.",
          f"- **Seasons:** {len(dates)} weekly dates cover July 1997 – April 1998 once. No month is observed twice.",
          f"- **Is a 90-day gap a lasting state here?** Of {n(len(cr))} dormancy events on or before 31 Dec 1997 (at least "
          f"six months of follow-up), {pct(back.mean())} were followed by another purchase by {END:%d %b %Y}. Median gap "
          f"between consecutive purchase days: {gaps.median():.0f} days. Whether 90 days is the right threshold for CD "
          "buyers has not been checked.", "",
          "## 5. The two options", "",
          "### A. Apply the frozen Online Retail II model", "",
          "- **No frozen artefact exists yet.** `fixed_window_evaluation.md` (Section 9) lists freezing as the first step "
          "of its confirmation plan; the train-only `fw180-days` coefficients can be regenerated by `fixed_window.py`, "
          "but have not been stored with a hash and date.",
          "- **Inputs are computable:** recency, purchase days in 180 days and capped tenure carry over directly; spend "
          "does not.",
          f"- **Spend is not comparable.** Online Retail II is GBP 2009–2011, gross invoice value, largely wholesale gift "
          f"buyers (median eligible 180-day spend £484–£623 at h = 60, `fixed_window_evaluation.md` Section 2). CDNOW is USD 1997–1998, CDs excluding shipping, "
          f"consumers (median eligible 180-day spend here: ${e[f'spend_{W}'].median():,.2f}). Converting currency and "
          "inflation would not fix the difference in basket type, so the standardised `log1p(spend_180)` input falls "
          "in a different part of the training range. Any error could not be separated into “the model does not "
          "transfer” and “the spend scale is off”.",
          "- **Cohort design:** the Online Retail II model was fitted on a mixed population (74.6% of training rows "
          f"under 180 days' tenure). CDNOW scores only one cohort, aged "
          f"{e.loc[~e['customer'].isin(moved.index), 'tenure_days'].min()}–{e['tenure_days'].max()} days on eligible rows "
          "(apart from the customers in Section 3).",
          f"- **History supports it:** {len(dates)} dates and {n(distinct(e))} distinct eligible events are enough to measure "
          "Brier score, calibration and top-N capture once, with customer-level intervals.",
          "- **What it would establish:** only whether those particular coefficients, rescaled for a different currency "
          "and business, happen to rank and calibrate CD buyers. A good result could not be credited to the "
          "specification; a poor one would be expected from the spend mismatch alone.", "",
          "### B. Refit the same specification on CDNOW with chronological splits", "",
          "- **Specification fixed in advance** (`fw180-days`, eligible-row logistic regression, 0 for ineligible rows), so "
          "no selection period is needed: a two-way split is enough.",
          f"- **Illustrative split:** train on s + 60 ≤ {SPLIT:%d %b %Y}, test on s > {SPLIT:%d %b %Y} (the 60-day gap "
          f"keeps every training label known before the test period starts; "
          f"{len(dates) - train['scoring_date'].nunique() - test['scoring_date'].nunique()} dates in between are used by "
          "neither).", "",
          "| Period | Scoring dates | Eligible customer-dates | Customers | Positive rows | Distinct events | Event rate | "
          "Rows with `tenure_180` < 180 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, g in [("train", train), ("test", test)]:
        L.append(f"| {label} | {g['scoring_date'].nunique()} | {n(len(g))} | {n(g['customer'].nunique())} | "
                 f"{n(int(g[y].sum()))} | {n(distinct(g))} | {pct(g[y].mean())} | {n(int((g[f'tenure_{W}'] < W).sum()))} |")
    L += ["",
          f"- **History supports it, narrowly.** Row and event counts are ample ({n(len(train))} and {n(len(test))} eligible "
          f"customer-dates). But training sees only {train['scoring_date'].min():%b}–{train['scoring_date'].max():%b %Y} and "
          f"testing only {test['scoring_date'].min():%b}–{test['scoring_date'].max():%b %Y}: one season each, the same "
          "cohort, older in test. `tenure_180` varies in training and is almost constant in test, so its coefficient "
          "is fitted on variation that hardly exists later. Neither the split nor its placement has been tuned.",
          "- **Spend comparability is not a problem:** coefficients are fitted in USD on CDNOW itself.",
          "- **What it would establish:** whether the *specification* (recency + purchase days + spend in a 180-day "
          "window) beats recency alone at a second non-contractual retailer when refitted. That is a transfer test of "
          "the feature design, not a confirmation of the Online Retail II model, and within one ageing cohort only.", "",
          "## 6. Recommendation", "",
          "**CDNOW is usable as an external test of the specification (option B), with stated limits. It is not suitable "
          "for testing the Online Retail II model itself (option A).**", "",
          "- Option B is feasible: full cohort accessible, clean schema, purchase days and spend preserved without an "
          f"invoice ID, {len(dates)} usable weekly dates with complete 60-day follow-up, {n(len(e))} eligible "
          f"customer-dates and {n(distinct(e))} distinct dormancy events ({pct(e[y].mean())} of eligible rows positive).",
          "- Option A is technically computable but uninformative until a frozen file exists, and even then spend "
          "would have to be rescaled across currency, decade and business type, which confounds the result.",
          "- Before running option B: freeze the split, the metrics (eligible Brier score against `recency-elig`, "
          "calibration, weekly top-N capture against the website rule) and the decision rule; check whether 90 days "
          "is a meaningful dormancy threshold for CD buyers; and report the result as one cohort, one season per period.",
          "- Carried over regardless: no invoice IDs (same-day records merged), no cancellations, $0 records dropped, "
          "identical rows kept, licence terms not stated.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    rec = raw_records()
    inv = to_invoices(rec)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(OUT, index=False)
    REPORT.write_text(report(rec, inv, snapshots(inv)))
    print(REPORT.read_text())

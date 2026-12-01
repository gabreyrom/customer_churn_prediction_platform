# Non-contractual Customer Dormancy Prediction

Final project for **AAI 627: Big Data Analytics for Engineering Design** (M.S. in Data Science, Stevens Institute of
Technology).

A Streamlit website that turns retail purchase history into a current view of each customer: who is **engaged**, who
is **approaching dormancy**, and who is already **dormant**. It helps a retention team decide whom to contact first
when it can only reach a limited number of customers.

**Live site:** https://gabriel-reynoso-customer-churn.streamlit.app

---

## Quick start

Python 3.10 or newer (developed and tested on 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py               # then open http://localhost:8501
```

Typed chatbot questions are optional: set `GEMINI_API_KEY` as an environment variable or in the Git-ignored
`.streamlit/secrets.toml` (Streamlit Cloud: the app's Secrets settings). Without a key, the two shortcut buttons
still work.

---

## The website

Four pages in a top navigation bar. Each analysis tab opens with a business takeaway computed from the current
snapshot, followed by a link to its method on Info. Screenshots (1440 and 1920 px):
[`artifacts/final/redesign/`](artifacts/final/redesign/).

| Page | What it shows |
|---|---|
| **Home** | Upload and check your own CSV, or open the Online Retail II demo. An **About this demo** note at the bottom. |
| **Customer Analytics** | A shared observation date and dormancy threshold (60, 90 or 120 days), then four tabs: **Status & Outreach** (status counts, past spend at stake, Ask the Dashboard, the outreach watchlist), **Customer History** (one customer's purchases and dormancy date), **RFM Segments** (spend concentration, eight groups, a configurable scatterplot, drill-down) and **PCA Clusters** (four exploratory clusters with named profiles). |
| **Model Analysis** | Offline analyses of Online Retail II: **Alert Timing** (how early a weekly contact list catches customers who go dormant) and **Model Sensitivity** (how one experimental model responds to hypothetical inputs). No real customer is scored. |
| **Info** | **Pages** (what to expect, easy-to-miss behaviour, limits), **Data & Definitions**, and **Methods & Results** (the exact results and full reports). |

**The outreach watchlist** ranks active customers approaching dormancy, closest to the threshold first, ties broken
by higher spend. It is a rule, not a prediction: the offline evaluation found that no model ranks a short contact
list meaningfully better (see [Offline modeling](#offline-modeling)). Selecting a row opens that customer in
Customer History.

### Ask the Dashboard

Answers eight questions about the current view, always calculated by the app from the selected dataset, date and
threshold. Changing any of them clears the answer; switching tabs keeps it. **See supported questions** opens the
same list on Info.

| Question | Answer |
|---|---|
| How many customers are dormant? | Dormant count |
| How many customers are approaching dormancy? | Approaching-dormancy count |
| How many customers are engaged? | Engaged count |
| Which RFM segment is largest? | Largest segment (or tied segments), count and share |
| How many customers are in this snapshot? | Customers with a purchase by the date |
| What percentage of customers are dormant? | Dormant share |
| How many days without a purchase count as dormant? | The selected threshold |
| What date is this snapshot based on? | The selected date |

- **Two shortcut buttons** (dormant count, largest segment) work on any dataset and without Gemini.
- **Typed questions** (Online Retail II demo only): Google's Gemini API (`gemini-3.5-flash-lite`) only maps the
  question to one of the eight; the app computes the answer. Gemini receives the typed question and routing
  instructions only, never data rows, customer IDs, settings or results. Code: `core/dashboard.py`,
  `core/gemini_router.py`.

---

## Definitions

| Term | Meaning |
|---|---|
| Valid purchase | A non-cancelled invoice with a customer ID, positive quantities and prices, and at least one product line |
| Observation date | The "as of" date; only purchases on or before it are used |
| Recency | Days since the last valid purchase |
| Frequency / Monetary | Distinct valid invoices / gross spend (returns not netted) |
| Dormancy threshold T | 60, 90 (default) or 120 days without a valid purchase |

| Status | Rule |
|---|---|
| Engaged | recency < T − 30 days |
| Approaching dormancy | T − 30 ≤ recency < T (still active) |
| Dormant | recency ≥ T |

Dormancy is a state, not an exit: a dormant customer may buy again. Status describes the selected date; it is not a
forecast.

**RFM segments** (`core/segments.py`). Frequency and spend over the trailing 365 days, so they mean the same thing on
every date. Each of R, F and M is high or low against fixed cutoffs: the medians of reference customers on five
weekly dates in December 2010 (at 90 days: last purchase ≤ 29 days ago, ≥ 5 invoices, ≥ £1,522.27). The three
letters give eight named groups for active customers; dormant customers get none. A separate **recently acquired**
flag marks a first observed purchase less than 30 days earlier. Segments are descriptive, not predictions.

**PCA clusters.** K-means (4 clusters, k-means++, fixed seed) on standardised recency and log frequency and spend,
shown on two PCA axes. Exploratory: cluster numbers and names describe one snapshot only.

---

## Data

**Online Retail II** ([UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii)): transactions of a UK online
retailer, 1 Dec 2009 – 9 Dec 2011 (the last day is partial). Credit: Chen, D. (2012), UCI Machine Learning
Repository, https://doi.org/10.24432/C5CG6D, CC BY 4.0.

After cleaning: **36,496 invoices from 5,851 customers**, £16,945,042.16 gross. Removed: duplicated December 2010
rows across the two sheets, missing customer IDs, cancellation invoices (kept separately), non-positive quantities
or prices, test and adjustment lines, invoices with only fee lines, and purchases fully cancelled on the same day.
Purchases cancelled on a later day are kept, so no view uses information from after its date. Full counts:
[`processed/data_quality.md`](processed/data_quality.md).

The raw workbook is not committed. To rebuild `processed/`, download it to `data/online_retail_II.xlsx` and run
`python -m analysis.prepare_data` (needs `openpyxl`). The website reads `processed/invoices.csv.gz`.

### Using your own data

On **Home**: upload a CSV (up to 100 MB), map the columns `customer`, `invoice`, `date` and `amount` (or unit price
and quantity), click **Check this file**, then **Use this dataset**. **Download CSV template** gives a synthetic file
that passes every check; **See data requirements** has the full column table and a sample file with problems.

- A file is rejected when no valid rows remain, more than 50% of rows are unusable, or it covers fewer than 120 days.
  RFM segments need 394 days of history.
- The file stays in the browser session's memory only: not saved, not sent anywhere, gone on reload.
- Uploaded data get status, the watchlist, histories, segments and clusters, computed from the file alone. The Online
  Retail II models are never applied to them, and typed questions are switched off.

---

## Offline modeling

Dormancy-risk models are built and evaluated **offline**: scripts in `analysis/` run once and write reports to
`processed/`. The website only displays those reports (Alert Timing) and the stored coefficients of one model
(Model Sensitivity). It never scores a real customer.

**Setup.** Weekly snapshots of every active customer (features from purchases up to that day only). Label: the
customer reaches 90 days without a purchase within the next 30, 60 or 90 days; outcomes not yet observable are
excluded, not counted as negative. Calendar split: fit on 2010, calibrate or select on Jan–Jun 2011, compare on
Jul–Dec 2011. Only customers who can still cross the threshold in time are scored.

**Models compared.** Constant baselines; logistic regression on recency only, and on recency, tenure, frequency and
spend (cumulative, then over fixed 180- and 365-day windows); Platt recalibration; the website rule as a ranker; a
personal-rhythm feature and gradient-boosted trees (scikit-learn); and an external refit on CDNOW.

**Findings** (all exploratory: the comparison periods were inspected more than once and no later data exist):

- **Recency carries almost all the signal.** For short contact lists, the website rule gives 91–98% precision against
  53–89% at random, and no model adds more than about 2 points.
- **Purchase history improves probabilities, not lists.** A 180-day-window model (`fw180-days`) has the best Brier
  scores at 60 and 90 days; it also beats recency alone on CDNOW after refitting (Brier 0.1436 vs 0.1517).
- **Alert timing.** The weekly top-200 list catches 72.3% of dormancy events 7 days ahead but 0.0% 60 days ahead;
  nothing beats random selection at 60 days. It is a late-warning tool.
- **Personal rhythm and gradient-boosted trees add nothing measurable** (Brier change ≤ 0.0004; the trees are worse
  calibrated). Among customers at the same distance from the threshold, purchase history does separate who goes
  dormant 60 days ahead (AUC ≈ 0.74), which an earlier-warning list could use.
- **Nothing here shows that contacting a customer changes the outcome**; that needs a randomised test.

Reports: [`model_evaluation.md`](processed/model_evaluation.md), [`fixed_window_evaluation.md`](processed/fixed_window_evaluation.md),
[`alert_timing.md`](processed/alert_timing.md), [`model_sensitivity.md`](processed/model_sensitivity.md),
[`cdnow_refit.md`](processed/cdnow_refit.md), [`rhythm_evaluation.md`](processed/rhythm_evaluation.md),
[`segment_evaluation.md`](processed/segment_evaluation.md).

```bash
pip install matplotlib scikit-learn                  # offline only; not needed by the website
python -m analysis.build_snapshots                   # weekly snapshots and labels -> data/
python -m analysis.train_baselines                   # first baselines
python -m analysis.evaluate_models                   # calibration and top-N evaluation
python -m analysis.fixed_window                      # fixed-window comparison
python -m analysis.alert_timing                      # alert timing (shown on the website)
python -m analysis.sensitivity                       # model for the Model Sensitivity tab
python -m analysis.cdnow_audit                       # CDNOW download and audit
python -m analysis.cdnow_refit freeze && python -m analysis.cdnow_refit evaluate
python -m analysis.rhythm                            # personal rhythm and gradient-boosted trees
python -m core.segments                              # later dormancy by segment
```

---

## Tests

Run from the repository root. Page tests need `streamlit`; `test_evaluation` and `test_rhythm` need `matplotlib` and
`scikit-learn`.

```bash
for t in tests/test_*.py; do python -m tests.$(basename "$t" .py) || break; done
```

---

## Repository structure

```
.
├── app.py                 # Entry point: top navigation (Streamlit Cloud runs this file)
├── app_pages/             # The four pages and shared UI helpers
│   ├── main_page.py       #   Home: upload workflow and demo card
│   ├── analytics_page.py  #   Customer Analytics
│   ├── model_page.py      #   Model Analysis
│   ├── info_page.py       #   Info
│   └── shared.py          #   Dataset in use, shared controls, timeline, Info links
├── core/                  # App logic, no page layout
│   ├── dashboard.py       #   Status table and Ask the Dashboard answers
│   ├── gemini_router.py   #   Typed question -> one supported question (Gemini)
│   ├── segments.py        #   RFM table, cutoffs, segments, clusters
│   └── upload.py          #   CSV mapping, validation, template and sample files
├── analysis/              # Offline data preparation and modeling (python -m analysis.<name>)
├── tests/                 # Checks for pages, answers, data rules and models (python -m tests.<name>)
├── processed/             # Cleaned data read by the website, and generated reports
├── artifacts/final/       # Screenshots (redesign/ = current) and the demo rehearsal record
├── .streamlit/config.toml # Theme and upload size limit
└── requirements.txt       # Website dependencies only
```

`data/` (raw downloads, snapshots, model files) is Git-ignored, as are secrets.

---

## Limitations

- One UK retailer, 2009–2011, many of its customers wholesalers; thresholds of 60–120 days only.
- Status, segments, clusters and the watchlist are descriptive; no customer has a predicted risk.
- The models are exploratory and not validated: no untouched later period exists in this dataset.
- RFM cutoffs come from December 2010, so the share of high-recency customers is seasonal.
- Purchases cancelled on a later day still count, and amounts are gross.

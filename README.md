# Non-contractual Customer Dormancy Prediction

Final project for **AAI 627: Big Data Analytics for Engineering Design**,
part of the **M.S. in Data Science** at **Stevens Institute of Technology**.

A Streamlit website that turns retail purchase history into a current view of each customer:
who is **engaged**, who is **approaching dormancy**, and who is already **dormant**. Its goal is
to help a retention team decide whom to contact when it can reach only a limited number of
customers.

> **Current stage: final submission (December 3).** Since the November 26 milestone: a fixed-window model
> comparison, an external test of that modeling approach on CDNOW (refitted there, offline only), a redesign into
> four destinations (Home, Customer Analytics, Model Analysis, Info) with a plain-language summary and chart for
> Alert Timing, and a full local demo rehearsal
> ([`artifacts/final/rehearsal.md`](artifacts/final/rehearsal.md)).
>
> - **On the website:** customer status and a recency-based outreach watchlist, [eight questions you can ask the dashboard](#ask-the-dashboard),
>   descriptive [RFM lifecycle segments](#rfm-lifecycle-segments), an [upload workflow](#using-your-own-data) for
>   descriptive analysis of your own transactions, and two clearly labeled analyses on Model Analysis:
>   [Alert timing](#alert-timing) (a summary and chart on Model Analysis; the exact results and full report on
>   Info → Methods & Results) and
>   [Model sensitivity](#model-sensitivity) (interactive, hypothetical input values only).
> - **Not on the website:** predicted risk for any customer. The dormancy-risk models are exploratory and
>   **not validated** (see [Offline modeling](#offline-modeling)), and they are never applied to uploaded data.
> - See [Project status](#project-status) for what works where.
>
> **Live site:** https://gabriel-reynoso-customer-churn.streamlit.app. The public app is the previous deployment and
> already includes the Gemini chatbot. The **final redesign has been verified locally and is awaiting deployment**.

---

## Contents

1. [The problem](#the-problem)
2. [Key definitions](#key-definitions)
3. [Dataset](#dataset)
4. [Quick start](#quick-start)
5. [Website tour](#website-tour)
6. [RFM lifecycle segments](#rfm-lifecycle-segments)
7. [Using your own data](#using-your-own-data)
8. [Alert timing](#alert-timing)
9. [Model sensitivity](#model-sensitivity)
10. [Offline modeling](#offline-modeling)
11. [Project status](#project-status)
12. [Repository structure](#repository-structure)

---

## The problem

In **non-contractual** retail, customers never formally cancel; they simply stop buying. The
business has no explicit "churn" event, so it has to infer engagement from purchase behavior.

**Business question:** *Which customers appear engaged, which are approaching dormancy, and which
are already dormant?*

**Who would use it:** retention, CRM, and marketing teams at a retailer.

**Why ranking matters:** outreach is limited. A team may only be able to email, call, or send
offers to **N** customers per cycle, so the site has to **rank** customers, not just label them.

- Customers who are **still active but approaching the threshold** are the main outreach
  candidates.
- Customers who are **already dormant** are listed separately, because winning them back is a
  different task.

---

## Key definitions

| Term | Meaning |
|---|---|
| **Valid purchase** | A non-cancelled invoice with an identified customer, positive quantities and prices, and at least one product line (see [Cleaning rules](#cleaning-rules)) |
| **Observation ("as of") date** | The date the analysis is run from. Only transactions on or before it are used |
| **Recency** | Days from the last valid purchase to the as-of date |
| **Frequency** | Number of distinct valid invoices up to the as-of date |
| **Monetary** | Gross spend (£) on valid invoices up to the as-of date; returns are not netted |
| **Dormant** | Recency of at least **90 days** (provisional threshold; 60 and 120 days will also be compared) |

**Dormancy is a state, not an exit.** A dormant customer may purchase again.

### Provisional segments (threshold T, default 90 days)

| Segment | Rule |
|---|---|
| Engaged | recency < T − 30 |
| Approaching dormancy | T − 30 ≤ recency < T (still active) |
| Dormant | recency ≥ T (threshold already crossed) |

**Current status vs. future risk:** *status* describes where a customer stands today, based on
recency. *Dormancy risk* would be a forecast of who becomes dormant next. Only status is shown
today. Risk is a planned feature.

---

## Dataset

**Online Retail II**, from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
It contains transactions from a UK-based online retailer.

Credit: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licensed under CC BY 4.0.

Verified by this project:

- Two sheets, `Year 2009-2010` and `Year 2010-2011`, with **1,067,371** rows in total
- Purchases from **1 Dec 2009 to 9 Dec 2011**. The last day is partial: purchases stop at 12:50
- Columns: `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`,
  `Customer ID`, `Country`

The raw workbook is **not** committed. Download it to `data/online_retail_II.xlsx` (gitignored) and
run `python prepare_data.py` (needs `pip install openpyxl`) to rebuild the files in `processed/`.
The website reads only `processed/invoices.csv.gz`.

### Cleaning rules

Full counts are in [`processed/data_quality.md`](processed/data_quality.md).

| Rule | Rows removed |
|---|---:|
| Sheet 1 repeats 1–9 Dec 2010, which sheet 2 also holds; keep the sheet-2 copy (verified identical) | 22,523 |
| Missing `Customer ID` | 235,287 |
| Cancellation invoices (`C` prefix), stored separately in `processed/cancellations.csv.gz` | 18,446 |
| Quantity ≤ 0 or price ≤ 0 | 70 |
| `TEST*` and `ADJUST*` lines | 45 |
| Invoices with only postage, carriage, manual, bank-charge or discount lines | 350 |
| Purchases fully cancelled on the **same calendar day** (98 invoices, 77 customers) | 809 |

What remains is **36,496 invoices from 5,851 customers**, with a gross amount of **£16,945,042.16**.

- **Same-day full cancellations are removed.** A purchase is removed only when all of its lines
  (StockCode, quantity, price) are matched by cancellation lines from the same customer, on the
  same calendar day, issued at or after the purchase. This includes invoice 581483 (£168,469.60,
  customer 16446) and invoice 541431 (£77,183.60, customer 12346).
  - Because as-of dates are end-of-day, this never uses information that would be unavailable
    on the date being viewed.
  - **Ambiguous days are kept:** on 9 customer-days, each invoice matches on its own but the
    cancellations can't cover all of them together.
  - **Non-line-for-line cancellations are kept:** for example, invoice 556444 (£38,970) was
    reversed by a single manual `M` line, so it stays in the data.
- **Later cancellations are never applied.** A purchase cancelled on a later day stays in, so
  earlier as-of views are not affected by what happened afterwards.
- **Identical lines within a sheet are kept (11,602 rows).** They cannot be told apart from
  genuine repeat lines. Removing them would lower the gross total by £56,306.31.
- **Rounding:** each invoice amount is rounded to the penny once, and every total is the sum of
  those rounded amounts.

---

## Quick start

**Requirements:** Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment (first time only)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies (first time only)
pip install -r requirements.txt

# 3. Run the website
streamlit run app.py
```

Then open **http://localhost:8501**. Press `Ctrl+C` in the terminal to stop the server.

---

## Website tour

Current screenshots (1440 and 1920 px) are in [`artifacts/final/redesign/`](artifacts/final/redesign/); earlier
ones are in [`artifacts/submission5/`](artifacts/submission5/) and [`artifacts/submission4/`](artifacts/submission4/).

The app has four destinations in a horizontal bar at the top: **Home**, **Customer Analytics**, **Model
Analysis** and **Info**. There is no sidebar. Customer Analytics and Model Analysis split their content into
horizontal tabs, so each task shows on its own without scrolling past the others; Info uses the same tabs. Business
takeaways, chart interpretation and key limitations stay visible in the analysis tabs. Reference material is
collapsed: **See data requirements** on Home (an upload can be completed with it closed) and the nested page details
and method sections on Info. There are no popovers. Text uses the full width of its own card, callout or column.

### 1. Home

A short header ("Protect your customer lifecycle") sits above two cards side by side; both main actions are visible
without scrolling at 1440 and 1920 px. Screenshots: `01_home_1440.png`, `01_home_1920.png`, with an upload
active `01b_home_upload_active_1440.png`, and the **About this demo** footer `01e_home_about_footer_1440.png`.

**Upload and check a CSV** (left card)

- The file picker comes first, followed by a checklist of the minimum requirements: columns `customer`, `invoice`,
  `date` and `amount`; a CSV of up to 100 MB; 120 days of history for customer status and 394 days for RFM segments.
- **Download CSV template** has its own full-width row, followed by a one-line privacy note: the file stays in the
  session's memory and is not saved or sent anywhere.
- **See data requirements** (closed by default) holds the full column table with examples, formatting rules,
  invoice-line mapping, invalid-row and refund rules, and **Download a sample file with problems** for trying the
  quality checks.
- When a file is selected, the card says so with a link ("minimum_template.csv selected. Next: map the columns and
  check the file ↓") that scrolls to **Check your file** below the cards: a preview, column mapping, row grain, date
  order, dataset name and currency, then **Check this file** and the **quality summary**. Nothing is used until the
  checks pass and you click **Use this dataset**, which opens Customer Analytics on your data.
- While an uploaded file is in use, the card shows its file name ("In use: minimum_template.csv").

See [Using your own data](#using-your-own-data) for the rules behind the checks.

**Sample Dataset: Online Retail II** (right card)

- The sample's date range (01 Dec 2009 – 09 Dec 2011), 5,851 customers, 36,496 invoices and UCI source. These always
  describe the bundled sample, even while an uploaded file is in use.
- A live preview of the demo: the status counts on the sample's last day at the 90-day threshold ("As of 09 Dec
  2011: 2,967 dormant, 512 approaching dormancy, 2,372 engaged"), from the same function as the dashboard tiles.
- **Open demo** opens Customer Analytics on Online Retail II, replacing an uploaded file if one is in use.
- With an upload in use, **Switch back to Online Retail II** returns to the sample and stays on Home.
- **About this demo**, a short note at the bottom: what the demo shows, and that a production deployment would
  connect to the company's transaction systems, refresh on a schedule and validate any predictive model on the
  company's own data first.

### 2. Customer Analytics

Built from the dataset in use. The **observation (as-of) date** and **dormancy threshold** sit above the tab bar
and apply to all four tabs; they stay selected as you switch tabs and while you visit other pages. The date shows as
DD/MM/YYYY. Status always means status on that date within the dataset, not today. Screenshots: `02a`–`02d` (one per
tab, 1440 and 1920 px), `02e` (an early date without segments), `02f`–`02g` (a sorted watchlist and the history it
opens), `02h` (**See supported questions** in Ask the Dashboard) and `05_analytics_uploaded.png` (the uploaded
template).

**Status & Outreach tab** (default)

Every analysis tab (here and on Model Analysis) opens with a business takeaway right after its one-line intro,
computed from the current snapshot, and then a green, underlined link to the matching Info section. Definitions and
methods live on Info.

- **Status counts:** customers with a purchase so far, engaged, approaching dormancy, dormant. Below them, the
  takeaway: the share of customers approaching dormancy and their past gross spend (on the demo at 09 Dec 2011 and
  90 days: 8.8% of customers, £1,047,867, 6.2% of all customers' spend; past purchasing, not revenue at risk), how
  many reach the threshold within the next 7 days, the status rules in one line, and **View the status rules and
  definitions**.
- **Ask the Dashboard** (below) beside the **Outreach watchlist** and its **contact capacity** (5–30): the top N
  *active* customers approaching dormancy, ranked by recency (closest to the threshold first, ties by higher gross
  spend). This is a rule, **not** predicted dormancy risk. Select a row and click **Open customer … in Customer
  History** to switch to that tab with the customer selected; the button uses the customer ID behind the row, so
  sorting the table or changing the capacity cannot open the wrong history, and the selection resets when the
  dataset, date, threshold or capacity changes.
- **Already dormant** (a separate re-activation list) beside the **recency distribution** with the threshold marked.
- Both customer lists show **Customer ID**, **Days since last purchase**, **Invoices so far** and **Gross spend**
  (thousands separators, with the dataset's currency symbol when it has one).
- A note that no customer is scored, pointing to Model Analysis.

**Customer History tab**

- A searchable **customer** selector labelled with status (for example `15939 · Approaching dormancy`), starting on
  the top customer of the watchlist; it works without visiting Status & Outreach first. If the selected customer has
  no purchase by a newly chosen date, it returns to the top of the watchlist.
- Cards for the **most recent purchase**, days since then, the **dormancy date if there is no further purchase**
  (the latest purchase on or before the as-of date plus the threshold; a calendar rule, not a prediction) and status.
  For a customer who has already crossed the threshold, the card shows the date it was reached instead.
- Invoices and gross spend so far, then the **purchase timeline** up to the as-of date.

#### Ask the Dashboard

**Ask the Dashboard** sits just below the status counts in the **Status & Outreach** tab of **Customer Analytics**. An answer stays when you switch tabs. **See supported questions** inside the box opens the same list on Info (Pages → Easy to miss → Customer Analytics →
Supported questions). For the Online Retail II demo,
type any of the eight questions below or ask it in your own words. Answers use the selected dataset,
as-of date, and dormancy threshold. Changing those settings clears the previous answer.

| Question you can ask | What the dashboard returns |
|---|---|
| How many customers are dormant? | The dormant customer count. |
| How many customers are approaching dormancy? | The approaching dormancy count. |
| How many customers are engaged? | The engaged customer count. |
| Which RFM segment is largest? | The largest segment or tied segments, with the count and share of segmented active customers. If segments are unavailable, the answer gives the same reason as the RFM Segments tab. |
| How many customers are in this snapshot? | The number of customers with an observed purchase by the as-of date. |
| What percentage of customers are dormant? | The dormant count divided by the snapshot total. The percentage is unavailable if the total is zero. |
| How many days without a purchase count as dormant? | The selected dormancy threshold, in days. |
| What date is this snapshot based on? | The selected as-of date. |

- **Two shortcut buttons** answer the dormant count and largest RFM segment questions. They also work with uploaded data and when Gemini is unavailable.
- **How typed questions work.** Gemini (`gemini-3.5-flash-lite`, free tier) classifies the question into an allowed intent that the app validates. The app calculates the answer from the dashboard's own functions. Gemini receives the typed question and routing instructions. Dataset rows, customer IDs from the dataset, settings, results, and earlier questions stay in the app. Uploaded data never triggers a Gemini call.
- **Unsupported questions and service errors.** Unrelated, ambiguous, or multi-part questions show examples of supported questions. If the service is unavailable, the app shows a separate message and the shortcuts remain usable.
- **Setup and code.** Typed questions appear when `GEMINI_API_KEY` is set via an environment variable or Streamlit Secrets. Use the Git-ignored `.streamlit/secrets.toml` locally or the app's Secrets settings on Community Cloud. `dashboard.py` handles answers and `gemini_router.py` makes the API call.

**RFM Segments tab**

Descriptive RFM lifecycle segments for customers who are **active** on the chosen date (definitions in the
[next section](#rfm-lifecycle-segments)). For dates before the end of the reference period (30 Dec 2010 for Online
Retail II) the tab explains why there are no segments; Status & Outreach and Customer History still work and the date
is left as chosen.

- **Spend concentration first:** the segment with the largest share of last-year spend and the **Core, less recent**
  group (frequent, high-spend customers whose last purchase is older than the reference median), then the largest
  segment by count (ties named together). On the demo: Core customers are 21% of active customers and 66% of their
  last-365-day spend; 180 Core, less recent customers (6%) hold 9%. Then counts of active (segmented) and recently
  acquired customers, the three cutoffs with their reference dates, and **View how segments and cutoffs are built**.
- **Customers by segment:** a bar chart and a table with each group's description, count, share and median days since
  last purchase, invoices and gross spend over the last 365 days, and observed tenure.
- **Customer scatterplot:** independent **X axis** and **Y axis** selectors over spend, recency, purchase frequency
  and observed tenure (default X = spend, Y = recency). Choosing the field already on the other axis swaps the
  axes; there is also a **Swap axes** button. Points are coloured by the eight RFM groups, and **RFM groups shown**
  hides or shows groups. Hover shows the customer ID, RFM group, status and the actual values. Spend and frequency
  cover the last 365 days (log scales). When recency is on an axis, a dashed line marks where customers start
  approaching dormancy (threshold minus 30 days). The chart is descriptive: the watchlist stays the outreach list,
  and spend is past purchasing, not revenue at risk.
- **Inspect a segment:** pick a segment, click a customer row, and see that customer's purchase timeline. The table
  labels the 365-day window of its invoice and spend columns.
- **Key limitations**.

**PCA Clusters tab**

- The highest-spending cluster first (on the demo, `Cluster 4 · Recent, frequent, high spend`: 14% of active
  customers, median £5,464 and 13 invoices over the last 365 days), how many customers the clusters cover, how to
  read the profile table, and **View the clustering and PCA method**; then the clusters on two PCA axes beside the
  profile table of each cluster's size and median recency, invoices and spend.
- **Cluster names** such as `Cluster 4 · Recent, frequent, high spend`: a word for each feature whose cluster median
  lies strictly outside the middle third of that snapshot's active customers, or `Mid-range` when none does. The
  cluster number stays in every label.
- **What the axes mean**, from the signed loadings of the current fit (shown under the chart): on Online Retail II,
  moving right generally means more invoices, higher spend and a more recent purchase, and moving up a longer time
  since the last purchase. The explained-variance axis labels stay.
- A visible note that cluster numbers and names can change across snapshots (dates, thresholds, datasets) and that
  the clusters are exploratory; the eight RFM groups remain the dashboard's segmentation.
- With fewer than 40 active customers, fewer than four distinct profiles, or no RFM segments for the date, the tab
  says so in one line and the other tabs are unaffected.
- The method on Info: standardized recency and log frequency and spend, K-means with k-means++ and 10 restarts,
  seed 0, PCA by SVD. Code: `clusters` in [`segments.py`](segments.py), NumPy only.

### 3. Model Analysis

Offline, exploratory analyses of Online Retail II; no customer is scored, and the page says that these results never
use uploaded data (with an upload active, a notice repeats it). Screenshots: `03a_alert_timing_*` and
`03b_model_sensitivity_*`.

**Alert Timing tab** (default)

- **What it means** first: the website watchlist is a late-warning tool. Its weekly list of 200 caught 72.3% of
  dormancy events 7 days ahead but 0.0% 60 days ahead, and at 60 days neither approach beat random selection. Then
  **View methods and exact results**, which opens Info on Methods & Results with the Alert Timing method and exact
  results expanded, keeping the session (dataset, date, threshold and any answer). See [Alert timing](#alert-timing).
- Three takeaway cards, read from the generated report: **7 days ahead** the website watchlist captured 72.3%
  against 9.9% for random selection; **30 days ahead** the experimental RFM model captured 15.5% against 9.9% for
  random selection and 0.6% for the watchlist; **60 days ahead** the watchlist captured 0.0% and the RFM model 3.0%, against
  10.3% for random selection; the watchlist's 0.0% follows from it prioritizing customers already close to dormancy.
- The Capture @200 chart (website rule, experimental RFM model, random selection) with each lead time's matched-event
  count, a one-sentence definition of **Capture @200**, and a caveat: different matched cohorts, an exploratory
  retrospective evaluation, and no evidence on whether outreach prevents dormancy.

**Model Sensitivity tab**

- The not-an-intervention warning, then the forecast horizon with a note that the model is fixed at a 90-day
  threshold (naming the Customer Analytics threshold when it differs).
- The takeaway for the chosen horizon, read from the model's coefficients: days since the last purchase has the
  largest effect (by a wide margin at 30 and 60 days) and raises the estimated risk, while more invoices and higher
  spend lower it. It describes the model's equation, not real customers. Then **View the model, fit and
  coefficients**.
- **Two profiles:** enter two hypothetical customers; the outputs appear side by side with a two-bar comparison and a
  plain line such as "B is 8.5 points higher than A".
- One-input-at-a-time charts from profile A.
- **Key limitations** (not validated, not causal, drift). See [Model sensitivity](#model-sensitivity).

### 4. Info

Three tabs in the same style as the analysis pages. Every number is read from the code or the generated reports, and
each table or method appears once. Screenshots: `06a`–`06f` in `artifacts/final/redesign/` (`06e` is the page reached
from **View methods and exact results**, `06f` the supported questions reached from **See supported questions**).

- **Pages:** the three summary boxes, each opening with an underlined link to its page; **Easy to miss**, nested
  sections on behaviour a reader could overlook (**Supported questions**: the eight Ask the Dashboard questions, read
  from the chatbot's own intent list in `dashboard.INTENTS`, opened by **See supported questions** inside Ask the
  Dashboard via `?tab=pages&section=questions`; uploads last for the session only, when a file is rejected, when Ask
  the Dashboard clears an answer, settings carried across tabs and pages, the fixed 90-day dormancy definition of
  Model Analysis, Online Retail II only); then the app-wide **Limits**.
- **Data & Definitions:** dataset coverage and cleaning rules; purchase and dormancy definitions with a table of
  each status's recency range at 60, 90 and 120 days, read off the status rule in `dashboard.classify`; RFM features
  with the Online Retail II cutoffs at the same thresholds; **Terms in the analyses** (PC1/PC2, lead time, matched
  event, Capture @200, random selection); uploaded-data requirements (the full column table stays on Home); data and
  privacy.
- **Methods & Results:** grouped by page, with the tab names: **Customer Analytics** (RFM Segments with the offline
  segment evaluation report, PCA Clusters) and **Model Analysis** (Alert Timing, Model Sensitivity). Each section has
  a visible one-line summary above it. Alert Timing opens with four plain-language bullets (the dormancy event,
  matching weekly lists to events, Capture @200, the retrospective limitation), then the generated report unchanged,
  one nested section per report section, so the exact results table appears once. Links from the analysis tabs open
  this tab with the matching section expanded (`?tab=methods&section=alert-timing|segments|clusters|sensitivity`);
  the Status & Outreach link opens Data & Definitions (`?tab=data`).

---

## RFM lifecycle segments

Code: [`segments.py`](segments.py). Offline summary: [`processed/segment_evaluation.md`](processed/segment_evaluation.md).

The idea of eight high/low R-F-M combinations is the widely used RFM segmentation scheme. This project
borrows only that idea: the cutoffs, the names, the recently acquired flag and the trailing window below
are this project's own choices, and no published methodology is reproduced.

### Measures (purchases on or before the end of the observation date only)

| Measure | Definition |
|---|---|
| Recency | Days from the last valid purchase to the observation date (whole history, as in Status & Outreach) |
| Frequency | Distinct valid invoices in the **trailing 365 days** |
| Monetary | Gross spend (£) on those invoices; returns not netted, same cleaning rules |
| Observed tenure | Days from the first **observed** purchase to the observation date |

**Why a 365-day window and not the whole history.** The model evaluation found that cumulative frequency
and spend grow with the amount of history observed. Among the reference-type customers the median
cumulative invoice count rises from 5 (Dec 2010) to 8 (Sep 2011), while the 365-day count stays at 5. A
fixed cutoff on cumulative values would label more customers "high" just because more history is visible.
Status & Outreach still shows whole-history frequency and spend, so the two sections can show different values
for a customer.

**Shorter available history.** A customer first seen fewer than 365 days ago is compared on less than a
year of invoices and is more likely to be low F / low M. That includes every recently acquired customer.
The data start on 1 Dec 2009, so a first observed purchase may not be a customer's true first purchase.

### Cutoffs

- **Reference customers:** customers who are active (under the selected dormancy threshold) and were
  first observed at least 90 days earlier, pooled over five weekly dates: **2, 9, 16, 23 and 30 Dec
  2010**. These are the first dates with a complete 365-day window, and all fall inside the offline
  training period. The 90-day tenure rule keeps December's many first-time buyers from pulling the
  frequency and spend medians down. It is separate from the 30-day recently acquired flag.
- **Cutoff = the median** of each measure among those rows. For the 90-day threshold (9,626 rows):
  recency **29 days**, frequency **5 invoices**, monetary **£1,522.27**. (60 days: 22 / 5 / £1,671.14;
  120 days: 35 / 4 / £1,363.54.)
- **High/low:** high R = recency ≤ cutoff (**high R means a more recent purchase**); high F and high M =
  value ≥ cutoff. **A value equal to a cutoff is high.** Because frequency is a whole number, more than
  half of the reference customers are high F.
- The cutoffs are fixed numbers for every later date. They are never recomputed from the observation
  date's data, from later purchases, or from outcomes.
- **December seasonality.** The reference dates cover heavy pre-Christmas buying and a quiet last week.
  The recency cutoff reflects that mix, so the share of high-R customers changes through the year.
- **No segments** when the observation date is before 30 Dec 2010, or when fewer than 100 reference rows
  exist. If a combination has no customers on a date, it is listed with a count of zero.

### Segments

Every **active** customer gets exactly one of the eight segments. Dormancy status is separate: dormant
customers keep their status in Status & Outreach and have no segment. A segment describes one date; it is
not a prediction and not a permanent label.

| Segment | R | F | M |
|---|---|---|---|
| Core customers | High | High | High |
| Frequent, lower spend | High | High | Low |
| Infrequent, high spend | High | Low | High |
| Recent light buyers | High | Low | Low |
| Core, less recent | Low | High | High |
| Frequent lower spend, less recent | Low | High | Low |
| Infrequent high spend, less recent | Low | Low | High |
| Low activity | Low | Low | Low |

### Recently acquired flag

A separate yes/no flag shown next to the segment. It never replaces or changes the RFM segment.

- **Flagged when** the first observed purchase was **less than 30 days** before the observation date, and
  the data cover at least 270 days before that purchase (always true from 30 Dec 2010 on).
- **The first observed purchase may not be the customer's true first purchase.** The data start on
  1 Dec 2009, so a flagged customer may be a returning one who last bought before then.
- On 9 Dec 2011, 152 of 2,884 active customers carry the flag.

### Later observed dormancy by segment (offline, descriptive)

`python segments.py` writes [`processed/segment_evaluation.md`](processed/segment_evaluation.md). It is not
shown on the website, because later outcomes are not known on the observation date.

- **Scoring dates:** 31 Mar, 30 Jun and 8 Sep 2011. **Outcome:** first reaching 90 days without a valid
  purchase within the next 90 days. Every scoring date + 90 days is on or before 8 Dec 2011 (the last
  complete day), so all 5,626 customer-dates have a complete outcome and none is excluded. Later dates
  would have incomplete follow-up and are left out.
- Pooled rates by segment: Core customers 15.7% (n = 1,348), Frequent, lower spend 41.1% (236), Core,
  less recent 47.5% (788), Infrequent, high spend 48.3% (174), Recent light buyers 60.6% (1,096),
  Frequent lower spend, less recent 63.6% (228), Infrequent high spend, less recent 68.2% (236), Low
  activity 82.8% (1,520); all active 53.2%.
- Recently acquired flag, reported separately: flagged 57.1% (n = 382), not flagged 52.9% (5,244).
  Flagged customers are also counted in their segment.
- These are group frequencies in periods already inspected during model evaluation. They are not
  individual probabilities, and they do not show what contacting a customer would change.

### Limitations

- **Seasonal reference.** All reference dates are in December 2010. Recency is seasonal, so the share of
  high-R customers changes through the year.
- **Shift is reduced, not removed.** On 9 Dec 2011 the 365-day medians are lower (4 invoices, £1,248)
  than the reference, mainly from customer mix and season.
- **Historical coverage.** Tenure is left-truncated at 1 Dec 2009; some customers flagged recently
  acquired may be returning ones. Customers with less than a year of observed history lean low F / low M.
- **Small segments.** Frequency and spend move together, so the mixed groups are small (55–145 customers
  on the dates checked). Their medians and rates are unstable.
- **Carried over:** purchases cancelled on a later day still count, and amounts are gross.

---

## Using your own data

**Home** → **Upload and check a CSV** → map the columns → **Check this file** → **Use this dataset**.
Home offers two downloads: **Download CSV template** (the four columns `customer`, `invoice`,
`date`, `amount`; one row per invoice; synthetic; passes every check and has enough history for segments)
and a separate sample file with extra columns and invalid rows for trying the quality checks. Upload
guidelines are under **See data requirements** in the upload card. Customer Analytics then runs on your file
until you switch back or close the page. Online Retail II is always
available. Code: [`upload.py`](upload.py), [`main_page.py`](main_page.py).

### Canonical invoice table

Every page works from one table with one row per valid purchase invoice, the format of
`processed/invoices.csv.gz`:

| Column | Meaning |
|---|---|
| `customer` | Customer identifier, kept as text |
| `invoice` | Invoice / transaction identifier, unique |
| `date` | Earliest timestamp of the invoice |
| `amount` | Gross amount of the invoice |

### What you provide

- **A CSV** up to 100 MB; comma, semicolon, tab or pipe separated; UTF-8 or Latin-1. Excel files are not
  read (that would add a dependency); export to CSV first.
- **Four mapped columns:** customer identifier, invoice identifier, date, purchase amount. Optionally a
  **quantity** column, in which case amount = quantity × the mapped (unit price) column. The page guesses
  the mapping from the column names and you can change it.
- **What a row is:**
  - *One row per invoice line* (default when identifiers repeat): rows with the same invoice identifier
    are added up into one invoice, with the earliest date. Identical rows are kept and counted, because
    two products can look the same on the mapped columns.
  - *One row per invoice:* a repeated identifier is a duplicate. Exact copies are dropped; identifiers
    repeated with different values are excluded as a whole.
- **Date order** is detected automatically (day first or month first) and can be forced. A column must use
  one date format throughout. Amounts must use a decimal point.

### Checks

Rows are excluded and counted when: the customer or invoice identifier is missing; the date is missing,
unreadable or after today; the amount is missing or not a number; the amount is zero or negative (returns,
cancellations and free items are dropped, never netted, as for the bundled data). Invoices that list more
than one customer are excluded.

The file **cannot be used** when:

- a required column is not mapped, is mapped twice, or is missing;
- no valid rows remain, or more than 50% of the rows are excluded (usually a wrong mapping);
- the purchases span fewer than 120 days (the largest dormancy threshold);
- only one customer is found.

The quality summary shows rows read, used and excluded by reason, invoices, customers, the date range, the
total amount, rows per invoice, identical rows, the share of repeat customers and the first date on which
segments are available.

### Segments for uploaded data

- Cutoffs are **never** the Online Retail II values. They are computed with the same rule from the
  uploaded file: five weekly dates starting 366 days after its first purchase (for Online Retail II this
  rule gives 2 – 30 Dec 2010).
- Segments therefore need **394 days** of history and at least 100 reference customer rows. With less, the
  Status & Outreach works and the RFM Segments tab explains why it cannot.
- The single-month reference period can be unrepresentative of the year, as for the bundled data.

### Limits

- **No predictions for uploaded data.** The models were trained on one retailer and are not validated even
  there. Another dataset needs its own training, or a transfer validation, first.
- **Generic cleaning only.** The Online Retail II-specific rules (sheet overlap, same-day full
  cancellations, test codes, postage-only invoices) are not applied. Uploading the raw UCI file as CSV
  gives 36,969 invoices and 5,878 customers, against 36,496 and 5,851 in the bundled table.
- **Session only.** The file is held in the app's memory for the browser session. It is not written to
  disk, stored, or sent to another service, and it is gone after a reload. On the hosted site that memory
  is on the hosting provider's server.
- **Size and speed.** Tested locally with the raw UCI file (95 MB, 1.07 million rows): the check took about
  4 seconds and the Customer Analytics sections then loaded in about a second (measured before the redesign). The server process grew to
  about 670 MB. Upload time on the hosted site depends on the connection and was not measured. A free
  hosted app has limited memory shared by all visitors, so files near the 100 MB limit, or several large
  uploads at once, may restart it. `maxUploadSize` in `.streamlit/config.toml` can be lowered.
- Thresholds stay 60 / 90 / 120 days. A currency symbol is optional and only changes labels.

---

## Alert timing

Report: [`processed/alert_timing.md`](processed/alert_timing.md), from `python alert_timing.py`. Offline,
exploratory, Online Retail II only, 90-day threshold. On the website, the **Alert Timing** tab of Model Analysis shows
three takeaways and a Capture @200 chart read from this report by `alert_timing.read_capture`; the exact results and
the full report are on **Info → Methods & Results → Alert Timing**, after a plain-language summary of the method.

- **Question:** what was knowable 60, 30 and 7 days before a dormancy event that was **later observed**?
- **Matching:** scoring is weekly, so the alert date is the latest scoring date at least L days before the
  event. The actual lead is L to L + 6 days and is reported. The row used is the customer's ordinary
  snapshot on that date; the event date only decides which row to look at.
- **Retrospective:** on the alert date nobody knew which customers these were. The report therefore also
  gives the forward-looking counterpart: all customers in the same recency band on that date, and how many
  became dormant.
- **Populations and denominators:**
  - Event-aligned tables: observed events with an alert date after 31 Dec 2010 (3,051 / 3,933 / 4,415 at
    60 / 30 / 7 days), so the model coefficients were fitted on earlier data.
  - Top-N: lists are ranked among all customers active that week; capture = captured events ÷ matched
    events.
  - Band tables: customer-dates in the band whose pending dormancy day is on or before 8 Dec 2011.
- **Incomplete follow-up:** unobserved events cannot be aligned; band rows whose pending day is after
  8 Dec 2011 are excluded and counted (2,245 / 735 / 176).
- **Repeats and overlap:** each event counts once per lead, and a customer can have several events. Within
  a table no row repeats, but rows are not independent and no intervals are given.
- **Main findings:**
  - Recency on the alert date is fixed by the lead (90 − lead). The website rule is silent 60 days ahead,
    flags 13% of events 30 days ahead and all of them 7 days ahead.
  - Top-200 lists capture 72% (website rule) and 64% (rfm model) of events 7 days ahead. At 60 days both
    capture less than a random list, because the lists fill with customers nearer the threshold.
  - Of customers 60–66 days from the threshold, 47% became dormant; at 30–36 days, 75%; at 7–13 days, 93%.
    The recency model's mean risk is close to these rates; the rfm model's is lower.
- **Not shown:** that an alert or contact keeps a customer active. That needs a randomized or otherwise
  causal design.
- **Needed before model-based alerts go on the website:** window-stable features, a model frozen before a
  later (prospective) evaluation, calibration checked there, and a chosen alert threshold or list size.

---

## Model sensitivity

Website: the **Model Sensitivity** tab of Model Analysis; the model, fit, coefficients and full report are on
**Info → Methods & Results → Model Sensitivity**. Report: [`processed/model_sensitivity.md`](processed/model_sensitivity.md).
Code: [`sensitivity.py`](sensitivity.py).

- **What it is:** how one model's output changes when its input values change. It is **not** a prediction
  of what happens if a customer is contacted or changes behaviour.
- **Model:** `rfm+platt` from the Nov 19 evaluation: logistic regression on recency, tenure, invoice
  count and gross spend, then Platt recalibration. **Threshold:** 90 days. **Horizons:** 30, 60 and 90
  days (90 is exploratory).
- **Inputs** are the weekly-snapshot features, cumulative since the first observed purchase. They are not
  the trailing 365-day values of the RFM Segments tab.
- **Eligibility:** at horizon h a recency below 90 − h cannot reach 90 days in time, so the output is
  exactly 0, then jumps at the boundary. The page and report show this rather than smoothing it.
- **Realistic profiles only:** recency 0–89; tenure ≥ recency; a single invoice requires tenure = recency;
  spend > 0. Impossible profiles are rejected, and values outside the 1st–99th percentile of the training
  customers are flagged as extrapolation.
- **How the app gets the model:** `python sensitivity.py` writes
  [`processed/sensitivity_model.json`](processed/sensitivity_model.json) (coefficients, scaling,
  calibrator, training ranges; plain numbers, 4 KB). It asserts that these reproduce the evaluation
  pipeline's predictions on all 195,217 snapshot rows. The page reads only that file.
- **Limitations:** the test period had already been inspected and six candidates were compared on it; no
  later independent holdout exists; cumulative inputs drift; the level is off in the test period
  (60-day horizon: 0.745 predicted vs 0.700 observed); inputs do not move independently in real customers.
- No customer on the website is scored, and the page says so.

---

## Offline modeling

Dormancy-risk models and their evaluation. They run **offline**. The website reads two of their outputs:
the alert-timing report and the sensitivity coefficients. It still ranks customers with the rule-based
watchlist and scores no customer.

```bash
python build_snapshots.py    # weekly snapshots + 30/60/90-day labels -> data/weekly_snapshots.csv.gz
python train_baselines.py    # Nov 12 baselines -> processed/baseline_results.md, data/models/baselines.json
python evaluate_models.py    # Nov 19 evaluation -> processed/model_evaluation.md, processed/reliability_eligible.png
python segments.py           # segment counts and later dormancy -> processed/segment_evaluation.md
python alert_timing.py       # Nov 26 alert timing -> processed/alert_timing.md
python sensitivity.py        # Nov 26 sensitivity -> processed/sensitivity_model.json, processed/model_sensitivity.md
python fixed_window.py       # fixed-window features and model comparison -> processed/fixed_window_evaluation.md
python cdnow_audit.py        # CDNOW external-dataset audit (downloads to data/cdnow/) -> processed/cdnow_audit.md
python cdnow_refit.py freeze && python cdnow_refit.py evaluate   # CDNOW refit -> processed/cdnow_refit.md
python rhythm.py             # personal rhythm + gradient-boosted trees -> processed/rhythm_evaluation.md
python test_snapshots.py && python test_baselines.py && python test_evaluation.py && python test_segments.py \
  && python test_alerts.py && python test_sensitivity.py && python test_upload.py \
  && python test_fixed_window.py && python test_cdnow.py && python test_dashboard.py && python test_rhythm.py   # checks
```

The modeling scripts need pandas and numpy; `evaluate_models.py` also needs matplotlib
(`pip install matplotlib`), and so do `alert_timing.py` and `sensitivity.py`, which reuse its model fitting.
`rhythm.py` and `test_rhythm.py` also need scikit-learn (`pip install scikit-learn`).
`test_segments.py`, `test_sensitivity.py`, `test_upload.py` and `test_dashboard.py` also run the pages and need streamlit. These are not in `requirements.txt`, which lists only what the website needs.
`evaluate_models.py` takes about 15 seconds. It also re-checks the snapshot pipeline on real data (an
independent recomputation of 1,000 rows, and a truncation test for future data).

- **Snapshots:** every Thursday from 4 Mar 2010 to 8 Dec 2011 (the last complete day), each customer who
  is still active under the 90-day threshold. Features use only purchases up to the end of that day:
  recency, tenure, frequency, and gross spend.
- **Label:** the customer first reaches 90 days without a valid purchase within the next 30, 60 or 90
  days. Outcomes that run past 8 Dec 2011 are **censored** and excluded, not counted as negative.
  Method and audit: [`processed/snapshot_audit.md`](processed/snapshot_audit.md).
- **Calendar split** (no random rows): train labels end by 31 Dec 2010, validation by 30 Jun 2011,
  and test by 8 Dec 2011. Each label is fully observed before the next period starts.
- **Nov 12 baselines:** a constant event rate, a recency-only logistic regression, and a recency +
  tenure + frequency + monetary logistic regression. Recency was chosen on validation Brier score.
  Results: [`processed/baseline_results.md`](processed/baseline_results.md).
- **Nov 19 evaluation:** [`processed/model_evaluation.md`](processed/model_evaluation.md).
  - **Populations:** each model is scored on all active customers and on customers *eligible* to cross the
    threshold within the horizon (recency ≥ 90 − h).
  - **Calibration:** reliability tables and a plot, plus calibration slopes.
  - **Targeting:** weekly top-N (N = 50/100/200), compared with random selection and the website's own
    recency rule.
  - **Model study:** recalibration (Platt) and refitting on eligible customers. Fitting uses train,
    calibration uses validation, and comparison uses test.
  - **Main findings:**
    - Overall metrics mostly reflect eligibility.
    - The Nov 12 models are miscalibrated for eligible customers.
    - Refitting on eligible customers or recalibrating improves probabilities.
    - RFM's frequency, spend and tenure features are cumulative and drift over time.
    - No model beats the website's recency ordering for short contact lists by more than about 2 points.
- **The test period is not an untouched holdout.** It was first inspected on Nov 12, so every test result
  from Nov 19 is **exploratory**. The data end in December 2011, so no later holdout exists. Confirming a
  model needs a prospective (shadow) evaluation. The 90-day horizon is also exploratory.
- **Top-N capture measures predictive targeting, not the effect of contacting customers.**
- Generated tables, predictions and model files live in `data/`, which is gitignored.

### Fixed-window features and model comparison

Report: [`processed/fixed_window_evaluation.md`](processed/fixed_window_evaluation.md), from
`python fixed_window.py` (about 25 seconds; it rebuilds the snapshots in memory from `processed/` and needs
matplotlib through `evaluate_models.py`). The cumulative-feature pipeline and its reports are untouched,
and the old models are refitted by the old code as comparators. Nothing here is used by the website.

- **Features on each weekly scoring date:** recency; invoices and gross spend in the last 365 or 180
  days; purchase days in the window; cancellation count and net spend in the window; tenure capped at
  the window length. Only invoices and cancellations dated on or before the scoring date are used, and
  the population is unchanged.
- **Main concern found:** no training scoring date has a full 365-day window, because the data start a
  year before training ends. In training the 365-day features equal the cumulative ones, so `fw365` has
  the same coefficients as the old `rfm-elig` and only its later inputs differ. A 180-day window is
  complete from 29 May 2010, so the `fw180` models are fitted on those dates only.
- **Candidates:** `fw365`, `fw180`, `fw180-days` (purchase days instead of invoices), `fw180-net` (net
  spend and cancellation count). Baselines: constant, eligible-group constant, `recency-elig`, the old
  `rfm-elig`, and the website rule as a ranker. All models are fitted on eligible training rows and
  return 0 for customers who cannot reach 90 days within the horizon. No recalibration.
- **Roles:** fit on train, compare and select on validation, test reported afterwards as exploratory.
  Censored labels are dropped. **Neither later period is a fresh holdout:** both were examined in
  earlier milestones.
- **Selection rule, written before the first run:** a candidate must beat `recency-elig` on eligible
  validation Brier score with a customer-bootstrap 95% interval excluding zero, and stay within 1 point of
  the website rule's top-100 capture. Otherwise `recency-elig` stays.
- **Result (validation, eligible customers):**

  | Horizon | Selected | Brier: `recency-elig` → best fixed-window | AUC: `recency-elig` → fixed-window | Top-100 capture: rule → model |
  |---|---|---|---|---|
  | 30 days | `recency-elig` (no candidate qualifies) | 0.0846 → 0.0834 (interval spans zero) | 0.69 → 0.75–0.77 | 21.5% → 21.7% |
  | 60 days | `fw180-days` | 0.1537 → 0.1448 | 0.75 → 0.80–0.81 | 11.0% → 11.0% |
  | 90 days (exploratory) | `fw180-days` | 0.1824 → 0.1602 | 0.78 → 0.85 | 7.7% → 7.8% |

- **Reading:**
  - Fixed windows improve probabilities at 60 and 90 days, not at 30.
  - They do not improve ranking beyond what the old cumulative model already had.
  - They do not improve short contact lists: the rule-based watchlist is as good.
  - Every model under-predicts on validation (60 days: 0.68 predicted vs 0.78 observed), partly because
    training has no winter dates.
  - Purchase days and net spend make no measurable difference; the three 180-day models are one candidate.
  - Exploratory only: when all models are refitted through June 2011, `fw365` overtakes `fw180`. The
    180-day advantage comes from the short training history, not from the window itself.
- **Recommendation:** the 180-day model at the 60-day horizon is ready for *additional evaluation*, not for
  use. The report's Section 9 gives the confirmation plan (freeze, score forward, wait for outcomes, evaluate
  once, at least a year) and what an external dataset would have to offer. Section 10 separates this course
  demonstration from evidence sufficient for production. CDNOW was then audited and used for a refit test
  ([below](#external-test-on-cdnow)).

### External test on CDNOW

Reports: [`processed/cdnow_audit.md`](processed/cdnow_audit.md) (data audit and feasibility),
[`processed/cdnow_refit.md`](processed/cdnow_refit.md) (refit and test), and the frozen protocol and coefficients
[`processed/cdnow_refit_frozen.json`](processed/cdnow_refit_frozen.json). Offline only; nothing on the website
uses CDNOW.

```bash
python cdnow_audit.py            # downloads CDNOW_master.zip to data/cdnow/ (SHA-256 checked), audit report
python cdnow_refit.py freeze     # fit on training rows only, write the frozen file
python cdnow_refit.py evaluate   # verify the frozen file, score test once, write the report
python test_cdnow.py             # split boundaries; test labels never reach the fit
```

- **Data:** CDNOW (Fader & Hardie), the full cohort of 23,570 customers who first bought from a US online CD
  retailer in Q1 1997, with purchases to 30 Jun 1998. It has no order IDs, so same-day records become one
  purchase day. That keeps purchase days and spend exactly, so the purchase-days model `fw180-days` can be
  rebuilt there. The audit checks this.
- **What was tested:** the `fw180-days` *approach* (recency, purchase days, spend and capped tenure in a
  180-day window; logistic regression on eligible customers) **refitted on CDNOW**. 90-day threshold, 60-day
  horizon. Training covers Jul–Oct 1997 (outcomes known by 31 Dec 1997), test Jan–Apr 1998. Protocol and
  coefficients were frozen before test was scored. The Online Retail II coefficients are **not** applied:
  pounds vs dollars and wholesale vs consumer baskets make that comparison uninformative (audit Section 5).
- **Result (test, 36,999 eligible customer-dates, 5,182 dormancy events):** `fw180-days` beats recency alone on
  Brier score (0.1436 vs 0.1517, difference −0.0081, 95% interval −0.0096 to −0.0066) and AUC (0.741 vs 0.698).
  Its calibration slope is 1.00, and on average it predicts 0.820 against 0.794 observed. It passes the frozen
  rule. Weekly top-100 lists capture the same share as the website rule (5.7%). The gain is in probability
  quality, not in whom a short list contacts, as on Online Retail II.
- **Limits:** one cohort that ages over the period, so capped tenure is almost constant in test. One season in
  training and another in test. 37% of dormancy events by Dec 1997 were followed by another purchase, so the
  90-day threshold marks a gap, not a lost customer, and was not tuned for CD buyers. This is a transfer test
  of the modeling approach at a second retailer, not confirmation of the Online Retail II model, and it does
  not measure the effect of outreach.

### Personal rhythm and gradient-boosted trees

Report: [`processed/rhythm_evaluation.md`](processed/rhythm_evaluation.md), from `python rhythm.py` (scikit-learn).
Offline only; the website is unchanged.

- **Question:** everyone is held to the same 90-day clock, but 40 silent days mean more for a weekly buyer than for a
  quarterly one. Does silence measured against a customer's **own rhythm** help, and does a flexible model class help?
- **Feature:** `rhythm` = days since the last purchase ÷ the customer's median gap between purchase days (purchases up
  to the scoring date only), with a flag for customers who have only one purchase day.
- **Candidates, fixed before the first run:** logistic regression on recency + rhythm; the `fw180-days` inputs +
  rhythm; and scikit-learn gradient-boosted trees on the same inputs (fixed settings, not tuned). Same snapshots,
  calendar split, eligible rows, bootstrap intervals and selection rule as `fixed_window.py`, compared against the
  incumbents it recommended (`recency-elig` at 30 days, `fw180-days` at 60 and 90). Also scored: early warning with
  the Alert Timing method, and an external refit on CDNOW.
- **Results:**
  - Adding rhythm to `fw180-days` changes the eligible Brier score by at most 0.0004 at any horizon, on validation,
    test and CDNOW. At 90 days (exploratory) it meets the letter of the selection rule, but the difference is 0.25%
    of the score: no practical gain. Rhythm mostly restates purchase frequency, and 42% of eligible training rows have
    a single purchase day and so no rhythm.
  - Gradient-boosted trees are never better than logistic regression with the same inputs; on validation their Brier
    score is worse at every horizon and their probabilities are too extreme (calibration slopes 0.82–0.91).
  - Contact lists do not change: every candidate stays within about a point of the website rule.
  - Early warning: ranked among all active customers, no model reaches customers 60 days before dormancy (at most
    1.7% at N = 200, against 10.3% at random). A post-hoc check among customers at the **same** distance from the
    threshold shows a real signal from purchase history (AUC about 0.74), to which rhythm adds nothing. Using it would
    need a different list design ("customers 30 days into their silence, most at risk first"), evaluated prospectively.
- **Recommendation:** keep `recency-elig` (30 days) and `fw180-days` (60 and 90 days) as references; do not add rhythm
  or the boosted trees; keep the website's recency watchlist. Next steps would be a within-band early-warning list
  tested prospectively, a survival or BG/NBD benchmark, and data beyond transactions.

---

## Project status

| Area | Status |
|---|---|
| Problem definition and dormancy rule | ✅ Defined (threshold is provisional) |
| Data audit and cleaning of Online Retail II | ✅ Done (`prepare_data.py`, `processed/data_quality.md`) |
| RFM status, segment counts, timelines on real data | ✅ Works |
| Recency-based top-N outreach watchlist | ✅ Works. A rule, not a prediction |
| Upload of compatible transaction data (CSV, column mapping, validation, own segment cutoffs) | ✅ On the website (Home, `main_page.py`). Descriptive analysis only, session only |
| Time-aware use of cancellations and returns | ⏳ Planned |
| Weekly snapshots, censoring-aware labels, calendar split | ✅ Done, offline (`build_snapshots.py`) |
| Initial logistic-regression baselines (AUC, Brier) | ✅ Done, offline (`train_baselines.py`). Not shown on the site |
| Calibration, eligible-group and top-N evaluation; recalibration study | ✅ Done, offline (`evaluate_models.py`). Test results exploratory |
| RFM lifecycle segments: eight groups plus a recently acquired flag (trailing 365-day window, fixed Dec 2010 cutoffs) | ✅ On the website (Customer Analytics, `analytics_page.py`). Descriptive, not a prediction |
| Shared observation date and threshold across pages; conditional dormancy date on the timeline | ✅ Works |
| Later dormancy by segment | ✅ Done, offline (`processed/segment_evaluation.md`) |
| Fixed-window features and pre-specified model comparison | ✅ Done, offline (`fixed_window.py`). Exploratory: no fresh holdout |
| Prospective (frozen-model) confirmation | ⏳ Not possible within this dataset; plan in `processed/fixed_window_evaluation.md` |
| Personal-rhythm feature and gradient-boosted trees (pre-specified comparison) | ✅ Done, offline (`rhythm.py`, scikit-learn). No practical gain over `fw180-days` on Online Retail II or CDNOW; boosted trees worse calibrated. Exploratory |
| External test of the modeling approach (CDNOW, refitted) | ✅ Done, offline (`cdnow_audit.py`, `cdnow_refit.py`). `fw180-days` beats recency alone on Brier score and AUC; no gain for contact lists. One cohort, one season per period. Tests the approach, not the Online Retail II coefficients |
| Alert-timing analysis (60 / 30 / 7 days before observed dormancy) | ✅ Done, offline (`alert_timing.py`). Summary and chart on Model Analysis; exact results and full report on Info → Methods & Results. Retrospective, exploratory |
| Model sensitivity | ✅ On the website for hypothetical inputs (Model Analysis, `model_page.py`), plus an offline report. Model not validated |
| Model-based alerts and per-customer predictions on the website | ⛔ Blocked: needs a frozen model confirmed on later or external data. Outreach is still prioritized with the recency-based watchlist |
| Predictions for uploaded data | ⛔ Not available: needs model training or transfer validation on that data |
| Final demo rehearsal (all pages, template download → upload → activate → switch back) | ✅ Done locally on 28 Nov; no blockers ([`artifacts/final/rehearsal.md`](artifacts/final/rehearsal.md)) |
| Ask the Dashboard (chatbot) | ✅ Implemented: eight question types. Typed questions use Gemini on the bundled Online Retail II demo when a key is configured; the two shortcut buttons work on bundled and uploaded data. Answers are calculated by the app |
| Deployment to Streamlit Community Cloud | ✅ Live at https://gabriel-reynoso-customer-churn.streamlit.app (previous deployment, with the Gemini chatbot). The final redesign has been verified locally and is awaiting deployment |
| Continuous monitoring integration | ❌ Out of scope for the course |

All model fitting and evaluation is offline. Customer outreach is prioritized with the recency-based watchlist. The
website shows model output only in the Model Sensitivity tab, for hypothetical inputs, and offline evaluation results
only for Alert Timing: the summary and chart on Model Analysis, the exact tables on Info → Methods & Results. It shows
no predicted risk for any customer and no outreach-effect values.

---

## Repository structure

```
.
├── app.py                  # Entry point: top navigation (Home, Customer Analytics, Model Analysis, Info)
├── main_page.py            # Home: the CSV upload workflow (mapping, checks, activation), the sample demo card,
│                           #   the About this demo footer
├── analytics_page.py       # Customer Analytics: Status & Outreach (with Ask the Dashboard), Customer History,
│                           #   RFM Segments (scatterplot, drill-down), PCA Clusters
├── model_page.py           # Model Analysis: Alert Timing (takeaways and chart) and Model Sensitivity
├── info_page.py            # Info: Pages (summaries, easy-to-miss details incl. supported questions, limits),
│                           #   Data & Definitions, Methods & Results (exact results and full reports)
├── upload.py               # Uploaded table -> canonical invoice table, validation, template and sample files
├── sensitivity.py          # Model equation from the stored coefficients; run it to rebuild them and the report
├── alert_timing.py         # Offline: lead-time matching, event-aligned and band tables
├── fixed_window.py         # Offline: fixed-window features, pre-specified model comparison, confirmation plan
├── cdnow_audit.py          # Offline: CDNOW data audit and external-evaluation feasibility (no model fitted)
├── cdnow_refit.py          # Offline: CDNOW refit of fw180-days; `freeze`, then `evaluate` once
├── rhythm.py               # Offline: personal-rhythm feature and gradient-boosted trees (scikit-learn), pre-specified
├── segments.py             # RFM table, reference cutoffs, segment mapping, flag; run it for the offline summary
├── dashboard.py            # Status table and Ask the Dashboard handlers (intent ID -> answer), no Streamlit
├── gemini_router.py        # Typed question -> one intent via Gemini (enum reply, validated); question only
├── shared.py               # Dataset in use, shared date/threshold controls and purchase timeline
├── prepare_data.py         # Rebuilds processed/ from the raw UCI workbook
├── build_snapshots.py      # Offline: weekly snapshots and 30/60/90-day dormancy labels
├── train_baselines.py      # Offline: split comparison and logistic-regression baselines
├── evaluate_models.py      # Offline: calibration, eligible-group and top-N evaluation, recalibration study
├── test_snapshots.py       # Checks for labels, resets, censoring
├── test_baselines.py       # Checks for predictor allowlist and split boundaries
├── test_evaluation.py      # Checks for eligibility, role boundaries, calibration separation, top-N
├── test_segments.py        # Checks for date boundaries, RFM values, cutoff ties, mapping, flag, timeline date,
│                           #   shared controls, insufficient data (the page checks need streamlit)
├── test_alerts.py          # Checks for lead matching, information boundaries, incomplete follow-up, top-N ties
├── test_sensitivity.py     # Checks for the stored model, eligibility boundary, impossible profiles, page labels
├── test_fixed_window.py    # Checks for window edges, cut-off dates, histories, censoring, fit/evaluation separation
├── test_dashboard.py       # Checks for the Ask the Dashboard answers, parity with the page, Gemini router
│                           #   (mocked: labels, unsupported, timeouts, quota, bad replies), no-key and uploaded data
├── test_cdnow.py           # Checks for the CDNOW split boundaries, fit/test separation, frozen-file round trip
├── test_rhythm.py          # Checks for gap and rhythm values, no future purchases, train-only fitting
├── test_upload.py          # Checks for aggregation, row rules, duplicates, blocking errors, own cutoffs,
│                           #   the minimum template, pages
├── processed/              # invoices.csv.gz (used by the site), cancellations.csv.gz, data_quality.md,
│                           #   snapshot_audit.md, baseline_results.md, model_evaluation.md,
│                           #   reliability_eligible.png, segment_evaluation.md, alert_timing.md,
│                           #   model_sensitivity.md, sensitivity_model.json (read by the site),
│                           #   fixed_window_evaluation.md, cdnow_audit.md, cdnow_refit.md, cdnow_refit_frozen.json,
│                           #   rhythm_evaluation.md
├── requirements.txt        # streamlit, pandas, altair, numpy
├── .streamlit/config.toml  # Theme and upload size limit
├── artifacts/final/        # redesign/: final screenshots of the four destinations (1440 and 1920 px);
│                           #   top-level images: pre-redesign pages and upload flow; rehearsal record
├── artifacts/submission5/  # Screenshots from the previous submission
├── artifacts/submission4/  # Screenshots of the earlier mockup
├── .gitignore              # Ignores data/ (raw workbook, snapshots, models), virtual environments, caches, and secrets
└── README.md
```

---

*Course project for AAI 627 at Stevens Institute of Technology. Dataset source: Online Retail II,
UCI Machine Learning Repository.*

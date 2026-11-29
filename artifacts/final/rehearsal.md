# Final demo rehearsal (28 Nov 2026, local)

App run locally with the project environment (Streamlit 1.66.1, Altair 6.3.0, pandas 3.1.0):

```bash
.venv/bin/python -m streamlit run app.py --client.toolbarMode viewer
```

Driven in headless Chrome (1440 × 900 window, 2× pixel density) by clicking the sidebar, so one browser session ran
through every step, as in a live demo. Every page was checked for Streamlit exceptions and error boxes: none.

## Steps and results

| # | Step | Result |
|---|---|---|
| 1 | Home | Pass |
| 2 | Customer status (Online Retail II) | Pass: recency chart and purchase timeline render; contact list and separate dormant list shown. 5,851 customers: 2,372 engaged, 512 approaching dormancy, 2,967 dormant (as of 09 Dec 2011, 90-day threshold) |
| 3 | Customer segments (Online Retail II) | Pass: 3 charts; 2,884 active customers segmented, 152 recently acquired |
| 4 | Alert timing | Pass: summary → chart → capture definition → caveat → collapsed **Methods and detailed results**, in that order. All 9 bars show a tooltip with ranking, lead, Capture @200, events captured and matched events (3,051 / 3,933 / 4,415), matching `processed/alert_timing.md`. The expander opens to the full report |
| 5 | Model sensitivity | Pass: changing one input (+1 day recency, profile A) moves the output from 84.9% to 85.7% |
| 6 | Download minimum CSV template | Pass: `minimum_template.csv`, header `customer,invoice,date,amount`, 2,460 rows, byte-identical to `upload.template_csv()` |
| 7 | Upload the downloaded template, check | Pass: columns mapped automatically; 2,460 rows read and used, 2,460 invoices, 385 customers; history 04 Jan 2022 – 04 Oct 2023 (638 days); RFM segments available from 02 Feb 2023; “The checks passed” |
| 8 | Use this dataset | Pass: opens Customer status on the uploaded data (385 customers: 188 engaged, 28 approaching, 169 dormant as of 04 Oct 2023); sidebar says “minimum_template (uploaded, this session only)” |
| 9 | Uploaded data on Customer segments; Alert timing | Pass: segments render (3 charts); Alert timing shows “You are using uploaded data on the other pages … does not describe your data” above the summary |
| 10 | Switch back to Online Retail II | Pass: Data page shows “Online Retail II · 5,851 customers · 36,496 invoices · 01 Dec 2009 – 09 Dec 2011”; sidebar back to Online Retail II; Customer status shows the bundled data again |

## Demo blockers

**None found.** Notes for the presenter:

- **Do not reload the browser tab while showing uploaded data.** Uploaded data live in the session only (by design);
  a reload or typing a page URL returns to Online Retail II. Navigate with the sidebar.
- **Hide the local “Deploy” button** by starting the app with `--client.toolbarMode viewer` (as above). It does not
  appear on the hosted site.
- **Customer segments table** is wider than the column at 1440 px: the last column (“Median re…”) needs a horizontal
  scroll. Cosmetic; use `03b_customer_segments_chart.png` for the slide.
- The **Customer status** definitions expander is open by default, so the status counts start below the fold at
  900 px height; scroll or use `02b_customer_status_watchlist.png`.
- The hosted site shows the last deployed version until the next deployment, so the new Alert timing summary and
  chart are only visible locally until then.

## Screenshots (this folder)

Slide-sized (1440 × 900 at 2×) unless marked *full* (whole page height).

| File | Shows |
|---|---|
| `01_home.png` | Home |
| `02_customer_status.png`, `02b_customer_status_watchlist.png`, `02_customer_status_full.png` | Customer status: controls; status counts; full page with watchlist and timeline |
| `03_customer_segments.png`, `03b_customer_segments_chart.png`, `03_customer_segments_full.png` | RFM segments: cutoffs; segment chart and table; full page |
| `04_alert_timing.png` | Alert timing: summary, Capture @200 chart, definition, caveat |
| `04_alert_timing_full.png` | Alert timing with the methods expander open (full report) |
| `05_model_sensitivity.png`, `05_model_sensitivity_full.png` | Model sensitivity |
| `06_data_page.png` | Data page: dataset in use, template download, upload guidelines |
| `07_upload_checked.png`, `07_upload_checked_full.png` | Uploaded template: quality summary and “checks passed” |
| `08_status_uploaded.png` | Customer status on the uploaded data |
| `09_segments_uploaded.png` | Customer segments on the uploaded data |
| `10_alert_timing_uploaded_notice.png` | Alert timing with the uploaded-data notice |
| `11_status_after_switch_back.png` | Customer status after switching back to Online Retail II |

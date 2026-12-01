"""CDNOW refit: the `fw180-days` specification refitted on CDNOW and scored on a later CDNOW period. Offline only.

Usage (two steps, in this order; pandas, numpy, matplotlib through evaluate_models.py):
  python -m analysis.cdnow_audit            # once: downloads and audits the data, writes data/cdnow/invoices.csv.gz
  python -m analysis.cdnow_refit freeze     # fits on training rows only; writes processed/cdnow_refit_frozen.json
  python -m analysis.cdnow_refit evaluate   # checks the frozen file, scores test once, writes processed/cdnow_refit.md

What it tests: whether the modelling approach of fixed_window.py (recency + purchase days + spend in a 180-day window,
capped tenure; logistic regression on eligible rows) beats recency alone at a second retailer AFTER REFITTING.
It does not test the Online Retail II coefficients, which are never applied here (processed/cdnow_audit.md, Section 5).

PROTOCOL (fixed in the frozen file before any test row is scored; `freeze` never reads a test label):
  Data       full audited cohort (cdnow_audit.py mapping), weekly scoring dates anchored on 30 Jun 1998,
             dormancy threshold D = 90, horizon h = 60, 180-day window complete (s >= 29 Jun 1997)
  Split      train  s + 60 <= 31 Dec 1997          (every training outcome known by the split date)
             test   s > 31 Dec 1997 and s + 60 <= 30 Jun 1998
  Rows       eligible: active with recency >= 30 days; all other rows are structural negatives (probability 0)
  Models     fw180-days    logistic on recency, log1p(days_180), log1p(spend_180), log1p(tenure_180), standardised
             recency-elig  logistic on recency (the baseline)
             elig-constant training eligible event rate
             Coefficients and scaling from CDNOW training rows only; no recalibration.
  Metrics    eligible test rows: Brier score, AUC, mean predicted vs observed, calibration slope, deciles;
             Brier differences with a customer-bootstrap 95% interval (1,000 resamples, seed 0);
             weekly top-N capture among eligible rows (N = 50, 100, 200), website rule = recency, then spend
  Decision   fw180-days improves on recency-elig only if (a) its Brier difference has a 95% interval below 0 and
             (b) its top-100 capture is not more than 1 percentage point below the website rule's.
             Reported whatever the outcome.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.cdnow_audit import D, END, H, NO_CANC, OUT as INVOICES, SPLIT, START, W, raw_records, snapshots, to_invoices
from analysis.fixed_window import CAPACITIES, SPECS, TOLERANCE, complete_from, design, evaluate, window_features
from analysis.train_baselines import fit_logit, predict

MODELS = {"fw180-days": SPECS["fw180-days"], "recency-elig": ["days_since_last"]}
FROZEN = Path("processed/cdnow_refit_frozen.json")
REPORT = Path("processed/cdnow_refit.md")
Y = f"y_{H}"


def load():
    """Audited invoices (rebuilt from the checked raw archive if missing) and their SHA-256."""
    if not INVOICES.exists():
        INVOICES.parent.mkdir(parents=True, exist_ok=True)
        to_invoices(raw_records()).to_csv(INVOICES, index=False)
    inv = pd.read_csv(INVOICES, dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    return inv, hashlib.sha256(INVOICES.read_bytes()).hexdigest()


def frame(inv):
    """Snapshot rows on usable dates (full 180-day window) with the window features."""
    snap = snapshots(inv)
    snap = snap[snap["scoring_date"] >= complete_from(START, W)]
    return window_features(inv, NO_CANC, snap, windows=(W,))


def roles(df):
    """Eligible rows per role. Training labels all mature by SPLIT; test starts after it and ends with full follow-up."""
    e = df[df["days_since_last"] >= D - H]
    end = e["scoring_date"] + pd.Timedelta(days=H)
    return {"train": e[end <= SPLIT], "test": e[(e["scoring_date"] > SPLIT) & (end <= END)]}


def fit(train):
    """Frozen parameters from training rows only."""
    out = {"elig-constant": {"rate": float(train[Y].mean())}}
    for name, cols in MODELS.items():
        x, scale = design(train, cols)
        b = fit_logit(x, train[Y].to_numpy(float))
        out[name] = {"cols": cols, "coef": b.tolist(), "scale": {c: [float(m), float(s)] for c, (m, s) in scale.items()}}
    return out


def predictors(params):
    """{name: f(rows) -> probability} from frozen parameters; 0 for rows that cannot reach the threshold in time."""
    elig = lambda d: (d["days_since_last"] >= D - H).to_numpy()
    preds = {"elig-constant": lambda d, r=params["elig-constant"]["rate"]: np.where(elig(d), r, 0.0)}
    for name in MODELS:
        p = params[name]
        preds[name] = lambda d, p=p: np.where(elig(d), predict(design(d, p["cols"], p["scale"])[0], np.array(p["coef"])), 0.0)
    return preds


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def summary(g):
    return {"dates": int(g["scoring_date"].nunique()), "first": f"{g['scoring_date'].min():%Y-%m-%d}",
            "last": f"{g['scoring_date'].max():%Y-%m-%d}", "rows": len(g), "customers": int(g["customer"].nunique()),
            "positives": int(g[Y].sum()), "rate": float(g[Y].mean()),
            "events": len(g.loc[g[Y] == 1, ["customer", "crossing_date"]].drop_duplicates())}


def freeze():
    inv, sha = load()
    tr = roles(frame(inv))["train"]
    body = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "invoices_sha256": sha,
            "protocol": {"threshold_days": D, "horizon_days": H, "window_days": W,
                         "usable_from": f"{complete_from(START, W):%Y-%m-%d}",
                         "train": f"s + {H} <= {SPLIT:%Y-%m-%d}", "test": f"s > {SPLIT:%Y-%m-%d} and s + {H} <= {END:%Y-%m-%d}",
                         "eligible": f"recency >= {D - H} days and < {D}", "capacities": list(CAPACITIES),
                         "bootstrap": "customer, 1000 resamples, seed 0",
                         "decision": "fw180-days improves on recency-elig if its eligible test Brier difference has a 95% "
                                     "interval below 0 and its top-100 capture is not more than "
                                     f"{TOLERANCE * 100:.0f} percentage point below the website rule's"},
            "train": summary(tr), "params": fit(tr)}
    FROZEN.write_text(json.dumps({**body, "sha256": digest(body)}, indent=2) + "\n")
    print(f"frozen {FROZEN} ({digest(body)[:12]}); training rows only:", json.dumps(body["train"]))


def evaluate_frozen():
    frozen = json.loads(FROZEN.read_text())
    body = {k: v for k, v in frozen.items() if k != "sha256"}
    assert digest(body) == frozen["sha256"], "frozen file was edited after freezing"
    inv, sha = load()
    assert sha == frozen["invoices_sha256"], "invoices differ from the ones the model was frozen on"
    r = roles(frame(inv))
    refit = fit(r["train"])
    for name in MODELS:                                          # the frozen numbers are reproducible from the code
        assert np.allclose(refit[name]["coef"], frozen["params"][name]["coef"], rtol=0, atol=1e-9)
    assert summary(r["train"]) == frozen["train"]
    m, topn, g = evaluate(r["test"], H, predictors(frozen["params"]))
    REPORT.write_text(report(frozen, r, m, topn, g))
    print(REPORT.read_text())


def report(frozen, r, m, topn, g):
    from analysis.evaluate_models import reliability
    pct, f3 = (lambda v: f"{v:.1%}"), (lambda v: f"{v:.3f}")
    te = summary(r["test"])
    rule = topn.loc[("website rule", 100), "capture"]
    a = m.loc["fw180-days", "d_inc_hi"] < 0
    b = topn.loc[("fw180-days", 100), "capture"] >= rule - TOLERANCE
    verdict = ("**fw180-days improves on recency-elig** under the frozen rule." if a and b else
               "**fw180-days does not meet the frozen rule** "
               f"({'Brier interval below 0' if a else 'Brier interval not below 0'}; "
               f"{'top-100 check passed' if b else 'top-100 check failed'}). recency-elig remains the reference.")
    L = ["# CDNOW refit: the fixed-window approach at a second retailer", "",
         "Generated by `cdnow_refit.py evaluate`. Do not edit by hand. **Offline only.** A test of the *modelling "
         "approach* after refitting on CDNOW (1997–1998, US online CD retailer), not of the Online Retail II model: "
         "no Online Retail II coefficient is used here.", "",
         "## 1. How to reproduce", "", "```bash",
         "python -m analysis.cdnow_audit            # download (SHA-256 checked) and audit -> processed/cdnow_audit.md",
         "python -m analysis.cdnow_refit freeze     # fit on training rows only -> processed/cdnow_refit_frozen.json",
         "python -m analysis.cdnow_refit evaluate   # verify the frozen file, score test once -> processed/cdnow_refit.md",
         "python -m tests.test_cdnow             # checks: split boundaries, test labels never reach the fit", "```", "",
         f"Frozen on {frozen['frozen_at']} before any test row was scored; file hash `{frozen['sha256'][:16]}…`, "
         f"invoice table hash `{frozen['invoices_sha256'][:16]}…`. `evaluate` refuses to run if either changed, and "
         "checks that refitting reproduces the frozen coefficients.", "",
         "## 2. Frozen protocol", ""]
    P = frozen["protocol"]
    L += [f"- **Outcome:** recency first reaches {P['threshold_days']} days within {P['horizon_days']} days of the "
          f"scoring date (weekly dates, anchored on 30 Jun 1998). **Window:** {P['window_days']} days, complete from "
          f"{P['usable_from']}.",
          f"- **Split:** train {P['train']}; test {P['test']}. Nine dates between them belong to neither.",
          f"- **Rows:** eligible ({P['eligible']}). Every event is in this group; other rows get probability 0.",
          "- **Models:** `fw180-days` (recency, log purchase days, log spend and log capped tenure in the last 180 days), "
          "`recency-elig` (recency only, the baseline), `elig-constant` (training eligible event rate). Logistic "
          "regressions; coefficients and standardisation from CDNOW training rows only; no recalibration.",
          f"- **Metrics:** eligible test Brier score, AUC, calibration (mean predicted vs observed, slope, deciles), "
          f"Brier differences with a 95% interval from a bootstrap over customers ({P['bootstrap'].split(', ', 1)[1]}); weekly top-N capture (N = 50, 100, 200) against the "
          "website rule (recency, then cumulative spend) and a random list.",
          f"- **Decision rule:** {P['decision']}.", "",
          "| Role | Scoring dates | Eligible rows | Customers | Positive rows | Distinct dormancy events | Event rate |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for name, s in [("train", frozen["train"]), ("test", te)]:
        L.append(f"| {name} | {s['dates']} ({s['first']} – {s['last']}) | {s['rows']:,} | {s['customers']:,} | "
                 f"{s['positives']:,} | {s['events']:,} | {pct(s['rate'])} |")
    L += ["", "A customer is eligible on several consecutive weekly dates before one event, so positive rows outnumber "
          "events. The bootstrap resamples customers to account for this.", "",
          "Frozen coefficients (standardised inputs; logistic scale):", "",
          "| Model | Intercept | Recency | Purchase days (180 d) | Spend (180 d) | Capped tenure (180 d) |",
          "|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        c = frozen["params"][name]["coef"]
        L.append(f"| {name} | " + " | ".join(f"{v:+.3f}" for v in c) + " | –" * (5 - len(c)) + " |")
    L += ["", f"`elig-constant` = {frozen['params']['elig-constant']['rate']:.3f}.", "",
          "## 3. Test results (eligible rows, scored once)", "",
          "| Model | AUC | Brier | Mean predicted | Observed | Calibration slope | Δ Brier vs recency-elig [95% CI] | "
          "Δ Brier vs elig-constant [95% CI] |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ci = lambda d, lo, hi: f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    for name in ["elig-constant", "recency-elig", "fw180-days"]:
        x = m.loc[name]
        L.append(f"| {name} | {'–' if name == 'elig-constant' else f3(x.auc_elig)} | {x.brier_elig:.4f} | {f3(x.mean_p)} | "
                 f"{f3(x.observed)} | {'–' if np.isnan(x.slope) else f'{x.slope:.2f}'} | "
                 f"{'–' if name == 'recency-elig' else ci(x.d_inc, x.d_inc_lo, x.d_inc_hi)} | "
                 f"{'–' if name == 'elig-constant' else ci(x.d_const, x.d_const_lo, x.d_const_hi)} |")
    L += ["", "Δ < 0 means the model has the lower (better) Brier score. A calibration slope below 1 means "
          "predictions are too spread out; above 1, too compressed.", "",
          "### Calibration by decile of predicted risk", "",
          "| Decile | recency-elig: mean predicted | observed | fw180-days: mean predicted | observed |",
          "|---:|---:|---:|---:|---:|"]
    e = g[g["days_since_last"] >= D - H]
    near = {n: (e.sort_values(k, ascending=False).groupby("scoring_date").head(100)["days_since_last"] >= 80).mean()
            for n, k in [("fw180-days", ["fw180-days"]), ("website rule", ["days_since_last", "monetary"])]}
    rel = {n: reliability(e[Y].to_numpy(float), e[n].to_numpy(), 10) for n in MODELS}
    for k in range(1, 11):
        L.append(f"| {k} | {f3(rel['recency-elig'].loc[k, 'mean_predicted'])} | {f3(rel['recency-elig'].loc[k, 'observed'])} | "
                 f"{f3(rel['fw180-days'].loc[k, 'mean_predicted'])} | {f3(rel['fw180-days'].loc[k, 'observed'])} |")
    L += ["", "recency-elig takes few distinct values (one per recency day), so its deciles split ties by row order.", "",
          "### Weekly contact lists (top N eligible customers per scoring date, pooled over test weeks)", "",
          "| Ranker | Capture @50 | Capture @100 | Capture @200 | Precision @100 |", "|---|---:|---:|---:|---:|"]
    for name in ["random", "website rule", "recency-elig", "fw180-days"]:
        L.append(f"| {name} | " + " | ".join(pct(topn.loc[(name, n), "capture"]) for n in CAPACITIES) +
                 f" | {pct(topn.loc[(name, 100), 'precision'])} |")
    L += ["", f"Capture = events among the listed customers ÷ all events that week. Each test week has about "
          f"{te['rows'] / te['dates']:,.0f} eligible customers and {te['positives'] / te['dates']:,.0f} of them become "
          "dormant within 60 days, so even a perfect list of 100 captures a small share. Ties at the cut-off share "
          "the remaining places. `recency-elig` ranks by recency only (the website order with random tie-breaks).", "",
          "## 4. Outcome under the frozen rule", "", verdict, "",
          f"- (a) Brier: fw180-days − recency-elig = {ci(*m.loc['fw180-days', ['d_inc', 'd_inc_lo', 'd_inc_hi']])}.",
          f"- (b) Top-100 capture: fw180-days {pct(topn.loc[('fw180-days', 100), 'capture'])} vs website rule "
          f"{pct(rule)} (allowed shortfall {TOLERANCE * 100:.0f} percentage point).", "",
          "### Reading the results", "",
          f"- **Probabilities:** refitted on CDNOW, the fixed-window model has a lower Brier score than recency alone "
          f"({m.loc['fw180-days', 'brier_elig']:.4f} vs {m.loc['recency-elig', 'brier_elig']:.4f}) and ranks eligible "
          f"customers better (AUC {f3(m.loc['fw180-days', 'auc_elig'])} vs {f3(m.loc['recency-elig', 'auc_elig'])}). "
          "The size of the Brier gain is close to the one on the Online Retail II validation period at h = 60 "
          "(about 0.008–0.009, `fixed_window_evaluation.md` Section 8).",
          f"- **Calibration:** both models over-predict slightly on average (mean {f3(m.loc['fw180-days', 'mean_p'])} and "
          f"{f3(m.loc['recency-elig', 'mean_p'])} vs observed {f3(m.loc['fw180-days', 'observed'])}): the test event rate "
          f"is lower than the training rate ({pct(te['rate'])} vs {pct(frozen['train']['rate'])}). The fixed-window "
          f"model's slope is {m.loc['fw180-days', 'slope']:.2f}; its lowest decile is over-predicted the most.",
          f"- **Contact lists:** no gain. Each week's top 100 are customers at 80–89 days without a purchase "
          f"({pct(near['website rule'])} of the website rule's lists, {pct(near['fw180-days'])} of the fixed-window "
          f"model's), and almost all of them cross the threshold (precision @100 "
          f"{pct(topn.loc[('fw180-days', 100), 'precision'])} and {pct(topn.loc[('website rule', 100), 'precision'])}). As on Online Retail II, the "
          "improvement is in probability quality, not in whom a short list would contact.", "",
          "**What this shows:** how the same modelling approach performs at a second non-contractual retailer when its "
          "coefficients are refitted there. It is a transfer test of the approach, one cohort and one later period, "
          "not a confirmation of the Online Retail II model and not a measure of what outreach would achieve.", "",
          "## 5. Limitations", "",
          "- **One cohort.** Every customer first bought in Q1 1997. There are no established customers and no new ones "
          "after March 1997, so the eligible population ages with the calendar: tenure is 98–181 days on the first "
          f"training date and over 180 days for all but {int((r['test']['tenure_180'] < W).sum())} test rows. Capped "
          "tenure varies in training and is almost constant in test, so its coefficient is learned on variation that "
          "hardly exists later.",
          f"- **One season each.** Training covers {frozen['train']['first']} – {frozen['train']['last']} (summer and "
          f"autumn 1997), test {te['first']} – {te['last']} (winter and spring 1998). No month appears in both; a "
          "seasonal shift and a model failure cannot be told apart.",
          "- **A 90-day gap is often followed by a return.** In the audit, 37.1% of dormancy events on or before "
          "31 Dec 1997 were followed by another purchase by 30 Jun 1998. The 90-day threshold was carried over from "
          "Online Retail II and not tuned for CD buyers; “dormant” here means a gap, not a lost customer.",
          "- **Data mapping.** No order IDs (same-day records merged into one purchase day), no cancellations "
          "(`fw180-net` cannot be built), $0 records dropped, identical rows kept (0.17% of spend). See "
          "`processed/cdnow_audit.md`.",
          "- **One look.** Test results were examined once under the frozen rule, and nothing was changed after "
          "(re-running `evaluate` reproduces them exactly; only report wording was edited). Weekly rows repeat customers; intervals are for "
          "Brier differences only, not for AUC or capture.",
          "- **No effect of outreach** is measured: CDNOW customers were never contacted on the basis of any score.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate_frozen}[sys.argv[1] if len(sys.argv) > 1 else "evaluate"]()

"""Personal purchase rhythm and a gradient-boosted comparison (modeling iteration after the redesign). Offline only.

Usage: python -m analysis.rhythm   (pandas, numpy, scikit-learn; matplotlib through evaluate_models.py; a few minutes)
Output: processed/rhythm_evaluation.md   (do not edit by hand)
Nothing here is read by the website, and no individual prediction is written anywhere.

QUESTION. Every customer is held to the same 90-day clock, but 40 silent days mean more for a weekly buyer than for
a quarterly one. Does a feature that measures silence against the customer's OWN rhythm improve the dormancy models,
and does a flexible model class (gradient-boosted trees) add anything over logistic regression?

FEATURES, as of the end of a weekly scoring date s (snapshot rows, labels and windows from build_snapshots.py and
fixed_window.py, unchanged):
  gap_med   median number of days between consecutive distinct purchase days, using purchase days on or before s
            (all observed history: a typical gap is a rate, so it does not grow with tenure the way counts do)
  single    1 if the customer has fewer than two purchase days by s (no gap exists yet), else 0
  rhythm    days_since_last / gap_med: how many usual gaps the customer has been silent; 0 when single = 1
  Purchase days, not invoices, because 18% of invoices share a customer-day with another invoice (fixed_window.py).

CANDIDATES (fixed before any of them was scored on any period; three, to limit the number of comparisons):
  rhythm-lr         logistic regression on days_since_last, log1p(rhythm), single
  fw180-rhythm-lr   logistic regression on the fw180-days inputs (days_since_last, log1p days_180, log1p spend_180,
                    log1p tenure_180) plus log1p(rhythm) and single
  fw180-rhythm-gbt  scikit-learn HistGradientBoostingClassifier on the same inputs, untransformed (trees do not need
                    logs); fixed settings, not tuned: learning_rate 0.05, max_iter 300, max_leaf_nodes 15,
                    min_samples_leaf 200, l2_regularization 1.0, no early stopping, random_state 0
  All are fitted with scikit-learn on ELIGIBLE training rows (recency >= 90 - h) and return 0 for ineligible rows,
  the specification of fixed_window.py. Logistic regressions are unpenalised on standardised inputs (the same model
  as fit_logit). Specs with 180-day inputs use only dates whose window lies inside the data, as fw180 does.
  No recalibration: no period is left to fit a calibrator on without reusing validation.

COMPARATORS (refitted by the earlier code, unchanged): constant, elig-constant, recency-elig, rfm-elig, fw180-days,
  and the website rule (recency, then spend) as a ranker. INCUMBENT per horizon = what fixed_window_evaluation.md
  recommended: recency-elig at 30 days, fw180-days at 60 and 90 days.

ROLES, per horizon h (build_snapshots.split; censored labels dropped, never counted as negative):
  fit       train       s + h <= 2010-12-31
  compare   validation  s > 2010-12-31 and s + h <= 2011-06-30   candidates are selected here and only here
  explore   test        s > 2011-06-30 and s + h <= 2011-12-08   reported after selection, never used to choose
  Neither later period is fresh (see fixed_window.py). All results are exploratory.

SELECTION RULE (written before the first run; implemented in `select`):
  Per horizon, a candidate qualifies if, on validation eligible rows,
    (a) its Brier score is lower than the INCUMBENT's and the customer-bootstrap 95% interval of the difference
        excludes 0, and
    (b) its top-100 capture is not more than 1 percentage point below the website rule's.
  Among qualifying candidates the lowest eligible Brier score is selected; if none qualifies, the incumbent stays.
  Primary horizons are 30 and 60 days; 90 days is exploratory.

PRE-SPECIFIED SECONDARY RESULTS (reported, never used for selection):
  1. Early warning, the question the website's watchlist cannot answer: Alert Timing capture @50/100/200 at leads
     60, 30 and 7 days (alert_timing.py method: events matched to the latest weekly date at least L days before the
     crossing, alert dates after 2010-12-31, weekly lists ranked among ALL active customers, model horizon 90/60/30
     for leads 60/30/7, train-only fits). The rule and rfm-elig rows must reproduce processed/alert_timing.md.
  2. Test-period results for every model.
  3. External check on CDNOW (cdnow_refit.py data, roles and h = 60; refitted there, scored once on its test
     period): fw180-rhythm-lr and fw180-rhythm-gbt against fw180-days and recency-elig, with the same rule (a)+(b)
     against fw180-days. The Online Retail II coefficients are never applied to CDNOW.

ADDED AFTER THE RESULTS ABOVE WERE SEEN (post-hoc, not used for any decision):
  Within-band ranking (alert_timing.py Section 3 method): among customers at the same distance from the threshold
  (recency 24-30 days for lead 60, 54-60 for lead 30, 77-83 for lead 7; alert dates after 2010-12-31; complete
  follow-up only), how well does each train-only score separate who went on to become dormant (AUC)? The
  pre-specified early-warning metric ranks among ALL active customers, which fills every risk list with customers
  days from the threshold, so it cannot show whether a feature helps to spot drifting customers earlier.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.build_snapshots import D, HORIZONS, TRAIN_END
from analysis.fixed_window import CAPACITIES, TOLERANCE, baselines, complete_from, evaluate, fit_models, prepare
from analysis.train_baselines import EXPLORATORY, periods

FW = ["days_since_last", "days_180", "spend_180", "tenure_180"]
CANDIDATES = {"rhythm-lr": ("lr", ["days_since_last", "rhythm", "single"]),
              "fw180-rhythm-lr": ("lr", FW + ["rhythm", "single"]),
              "fw180-rhythm-gbt": ("gbt", FW + ["rhythm", "single"])}
LOG = {"rhythm", "days_180", "spend_180", "tenure_180"}                  # log1p for the logistic regressions only
GBT = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0,
           early_stopping=False, random_state=0)
INCUMBENT = {30: "recency-elig", 60: "fw180-days", 90: "fw180-days"}
COMPARATORS = ["constant", "elig-constant", "recency-elig", "rfm-elig", "fw180-days"]
REPORT = Path("processed/rhythm_evaluation.md")


def rhythm_features(inv, snap):
    """Add gap_med, single and rhythm to the snapshot rows (same rows, same order). Each value uses purchase days on or
    before the row's scoring date only."""
    dates = np.sort(pd.DatetimeIndex(snap["scoring_date"].unique()).to_numpy())
    out = []
    for cust, g in inv.groupby("customer"):
        days = np.unique(g["date"].dt.normalize().to_numpy())
        gaps = np.diff(days) / np.timedelta64(1, "D")
        med = np.r_[np.nan, [np.median(gaps[:k]) for k in range(1, len(gaps) + 1)]]   # med[k-1]: k purchase days
        k = np.searchsorted(days, dates, side="right")                   # purchase days on or before s
        ok = k > 0
        out.append(pd.DataFrame({"customer": cust, "scoring_date": dates[ok], "n_days": k[ok], "gap_med": med[k[ok] - 1],
                                 "last_day": days[k[ok] - 1]}))
    f = snap.merge(pd.concat(out, ignore_index=True), on=["customer", "scoring_date"], how="left", validate="one_to_one")
    assert len(f) == len(snap) and f["n_days"].notna().all()
    assert ((f["scoring_date"] - f["last_day"]).dt.days == f["days_since_last"]).all()   # same last purchase as snapshots
    f["single"] = (f["n_days"] < 2).astype(int)
    f["rhythm"] = (f["days_since_last"] / f["gap_med"]).fillna(0.0)
    return f.drop(columns=["n_days", "last_day"])


def matrix(d, kind, cols):
    x = d[cols].astype(float)
    return x.assign(**{c: np.log1p(x[c]) for c in cols if c in LOG}) if kind == "lr" else x


def fit_rows(tr, h, cols, data_start):
    e = tr[tr["days_since_last"] >= D - h]
    return e[e["scoring_date"] >= complete_from(data_start, 180)] if "days_180" in cols else e


def fit_candidates(df, h, data_start, fit_end=TRAIN_END, y=None):
    """{name: f(rows) -> probability}, fitted on eligible rows with s + h <= fit_end only (0 for ineligible rows)."""
    y = y or f"y_{h}"
    lab = df[df[y].notna()]
    tr = lab[lab["scoring_date"] + pd.Timedelta(days=h) <= pd.Timestamp(fit_end)]
    preds, info = {}, {}
    for name, (kind, cols) in CANDIDATES.items():
        rows = fit_rows(tr, h, cols, data_start)
        model = (make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=2000)) if kind == "lr"
                 else HistGradientBoostingClassifier(**GBT))
        model.fit(matrix(rows, kind, cols), rows[y].astype(int).to_numpy())
        preds[name] = lambda d, m=model, kind=kind, cols=cols: np.where(
            (d["days_since_last"] >= D - h).to_numpy(), m.predict_proba(matrix(d, kind, cols))[:, 1], 0.0)
        info[name] = {"rows": len(rows), "from": rows["scoring_date"].min(), "model": model}
    return preds, info


def with_incumbent(result, h):
    """Add the Brier difference against the horizon's incumbent (customer bootstrap) to fixed_window.evaluate's output."""
    from analysis.evaluate_models import boot_diff
    m, top, g = result
    e = g[g["days_since_last"] >= D - h]
    y, inc = e[f"y_{h}"].to_numpy(float), e[INCUMBENT[h]].to_numpy()
    d = [boot_diff(e["customer"], y, e[n].to_numpy(), inc) if n != INCUMBENT[h] else (0.0, 0.0, 0.0) for n in m.index]
    return m.join(pd.DataFrame(d, index=m.index, columns=["d_best", "d_best_lo", "d_best_hi"])), top, g


def select(metrics, top, incumbent):
    """The selection rule of the module docstring, on one horizon's validation results."""
    rule = top.loc[("website rule", 100), "capture"]
    ok = [n for n in CANDIDATES if metrics.loc[n, "d_best_hi"] < 0 and top.loc[(n, 100), "capture"] >= rule - TOLERANCE]
    return min(ok, key=lambda n: metrics.loc[n, "brier_elig"]) if ok else incumbent


def early_warning(df, models):
    """Alert Timing capture (alert_timing.py method) for the website rule, rfm-elig and the candidates.
    `models[h]` = {name: f(rows)} fitted on train only. Returns rows (lead, events, ranker, N, capture)."""
    from analysis.alert_timing import CAPACITIES as CAPS, HORIZON, LEADS, events, inclusion, match
    snap = df.copy()
    for h in sorted(set(HORIZON.values())):
        for name, f in models[h].items():
            snap[f"{name}_{h}"] = f(snap)
    after = snap[snap["scoring_date"] > TRAIN_END]
    weeks = dict(tuple(after.groupby("scoring_date")))
    ev, dates, out = events(snap), snap["scoring_date"].unique(), []
    for lead in LEADS:
        h = HORIZON[lead]
        m = match(ev, dates, lead)
        m = m[m["scoring_date"] > TRAIN_END]
        idx = m.set_index(["customer", "scoring_date"]).index
        rankers = {"website rule": ["days_since_last", "monetary"], **{n: [f"{n}_{h}"] for n in models[h]}}
        for n in CAPS:
            got = dict.fromkeys(["random", *rankers], 0.0)
            for s in m["scoring_date"].unique():
                w = weeks[s]
                hit = w.set_index(["customer", "scoring_date"]).index.isin(idx)
                got["random"] += min(n / len(w), 1) * hit.sum()
                for name, key in rankers.items():
                    got[name] += inclusion(w, key, n)[hit].sum()
            out += [(lead, len(m), name, n, v / len(m)) for name, v in got.items()]
    return pd.DataFrame(out, columns=["lead", "events", "ranker", "N", "capture"])


def within_band(df, models):
    """Post-hoc: AUC of each train-only score among customers in the same recency band (alert_timing.band)."""
    from analysis.alert_timing import HORIZON, LEADS, auc, band
    snap = df[df["scoring_date"] > TRAIN_END].copy()
    out = []
    for lead in LEADS:
        h = HORIZON[lead]
        b = band(snap, lead)
        b = b[b["complete"]]
        y = b["event"].to_numpy()
        scores = {"lower spend first": -b["monetary"].to_numpy(), **{n: f(b) for n, f in models[h].items()}}
        out += [(lead, len(b), y.mean(), name, auc(y, v)) for name, v in scores.items()]
    return pd.DataFrame(out, columns=["lead", "rows", "rate", "score", "auc"])


def cdnow():
    """External check: the candidates refitted on CDNOW training rows (cdnow_refit.py roles, h = 60), scored once on test."""
    from analysis.cdnow_audit import H, SPLIT, START
    from analysis.cdnow_refit import fit as fit_old, frame, load, predictors, roles
    inv = load()[0]
    df = rhythm_features(inv, frame(inv))
    r = roles(df)                                                         # eligible rows; train outcomes known by SPLIT
    old = predictors(fit_old(r["train"]))
    new, info = fit_candidates(r["train"], H, START, fit_end=SPLIT)
    assert all(i["rows"] == len(r["train"]) for i in info.values())       # every training row, and only those
    preds = {**old, **{n: new[n] for n in ("fw180-rhythm-lr", "fw180-rhythm-gbt")}}
    assert INCUMBENT[H] == "fw180-days"
    res = with_incumbent(evaluate(r["test"], H, preds), H)
    return res, r, df


def report(inv, df):
    start = inv["date"].min().normalize()
    f3, f4, pct = (lambda v: "–" if pd.isna(v) else f"{v:.3f}"), (lambda v: f"{v:.4f}"), (lambda v: f"{v:.1%}")
    ci = lambda r, k: "–" if r[k] == 0 and r[f"{k}_lo"] == 0 else f"{r[k]:+.4f} [{r[f'{k}_lo']:+.4f}, {r[f'{k}_hi']:+.4f}]"
    tag = lambda h: f"{h} (exploratory)" if h in EXPLORATORY else f"{h}"
    res, train_models = {}, {}
    for h in HORIZONS:
        P = periods(df, h)
        fw = fit_models(df, h, start)[0]
        cand, info = fit_candidates(df, h, start)
        preds = {**{n: f for n, f in baselines(df, h).items() if n in COMPARATORS}, "fw180-days": fw["fw180-days"], **cand}
        val = with_incumbent(evaluate(P["validation"], h, preds), h)
        chosen = select(val[0], val[1], INCUMBENT[h])                     # decided on validation, before test is scored
        res[h] = dict(P=P, info=info, val=val, chosen=chosen, test=with_incumbent(evaluate(P["test"], h, preds), h))
        train_models[h] = {"rfm-elig": preds["rfm-elig"], "fw180-days": fw["fw180-days"], **cand}
    early = early_warning(df, train_models)
    bands = within_band(df, train_models)
    from analysis.alert_timing import read_capture                                 # the comparators must match the published report
    pub = read_capture(Path("processed/alert_timing.md").read_text(), 200).set_index(["lead", "ranker"])["capture"]
    mine = early[early["N"] == 200].set_index(["lead", "ranker"])["capture"]
    for lead in (60, 30, 7):
        for a, b in (("website rule (recency, then spend)", "website rule"), ("rfm model", "rfm-elig"), ("random", "random")):
            assert abs(pub[(lead, a)] - mine[(lead, b)]) < 6e-4, (lead, a, pub[(lead, a)], mine[(lead, b)])
    ext = cdnow()

    e60 = {n: g[g["days_since_last"] >= D - 60] for n, g in res[60]["P"].items()}
    L = ["# Personal purchase rhythm and gradient-boosted trees: model comparison", "",
         "Generated by `rhythm.py` from `processed/invoices.csv.gz` (and `data/cdnow/invoices.csv.gz` for Section 5). "
         "Do not edit by hand. Offline only: the website is unchanged and no individual prediction is published.", "",
         "> **Exploratory course analysis.** Validation and test were both examined in earlier iterations. The three "
         "candidates and the selection rule were written in `rhythm.py` before the first run, but the design was informed "
         "by everything seen earlier. Nothing here confirms a model.", "",
         "## 1. Features and candidates", "",
         "| Feature | Definition (purchase days on or before the scoring date) |", "|---|---|",
         "| `gap_med` | Median days between consecutive distinct purchase days |",
         "| `single` | 1 if fewer than two purchase days (no gap yet) |",
         "| `rhythm` | Days since the last purchase ÷ `gap_med`: how many usual gaps the customer has been silent; 0 if single |", "",
         "Eligible rows (h = 60) by period: share with a single purchase day, and median `gap_med` and `rhythm` among the rest:", "",
         "| Period | Rows | Single purchase day | Median gap (days) | Median rhythm | Event rate |", "|---|---:|---:|---:|---:|---:|"]
    for n, g in e60.items():
        m = g[g["single"] == 0]
        L.append(f"| {n} | {len(g):,} | {pct(g['single'].mean())} | {m['gap_med'].median():.0f} | {m['rhythm'].median():.2f} | "
                 f"{pct(g['y_60'].mean())} |")
    L += ["", "| Candidate | Model | Inputs |", "|---|---|---|",
          "| `rhythm-lr` | Logistic regression | recency, log1p(rhythm), single |",
          "| `fw180-rhythm-lr` | Logistic regression | the `fw180-days` inputs + log1p(rhythm), single |",
          "| `fw180-rhythm-gbt` | Gradient-boosted trees (scikit-learn, fixed settings, not tuned) | the same inputs, untransformed |", "",
          "All fitted on eligible training rows (recency ≥ 90 − h), probability 0 otherwise, no recalibration. Comparators "
          "come from the earlier scripts, unchanged. **Incumbent** per horizon (the recommendation of "
          "`fixed_window_evaluation.md`): " + ", ".join(f"{h} days → `{INCUMBENT[h]}`" for h in HORIZONS) + ".", "",
          "Training rows:", "", "| Horizon | Candidate | Eligible training rows | From |", "|---|---|---:|---|"]
    for h in HORIZONS:
        for n, i in res[h]["info"].items():
            L.append(f"| {tag(h)} | {n} | {i['rows']:,} | {i['from']:%d %b %Y} |")

    def table(m, order, inc):
        both = inc != "recency-elig"
        rows = ["| Model | AUC eligible | Brier eligible | Mean predicted | Observed | Cal. slope | "
                f"Δ Brier vs `{inc}` (incumbent) [95% CI] |" + (" Δ Brier vs recency-elig [95% CI] |" if both else ""),
                "|---|---:|---:|---:|---:|---:|---|" + ("---|" if both else "")]
        for n in order:
            r = m.loc[n]
            rows.append(f"| {n} | {f3(r.auc_elig)} | {f4(r.brier_elig)} | {f3(r.mean_p)} | {f3(r.observed)} | "
                        f"{'–' if pd.isna(r.slope) else f'{r.slope:.2f}'} | {ci(r, 'd_best')} |" + (f" {ci(r, 'd_inc')} |" if both else ""))
        return rows

    def toptable(t, order):
        rows = ["| Ranker | " + " | ".join(f"Capture @{n}" for n in CAPACITIES) + " | " + " | ".join(f"Precision @{n}" for n in CAPACITIES) + " |",
                "|---|" + "---:|" * (2 * len(CAPACITIES))]
        for n in ["random", "website rule", *order]:
            rows.append(f"| {n} | " + " | ".join(pct(t.loc[(n, k), "capture"]) for k in CAPACITIES) + " | "
                        + " | ".join(pct(t.loc[(n, k), "precision"]) for k in CAPACITIES) + " |")
        return rows

    order = [*[c for c in COMPARATORS if c != "constant"], *CANDIDATES]
    L += ["", "## 2. Validation (selection period)", ""]
    for h in HORIZONS:
        m, t, _ = res[h]["val"]
        L += [f"### {h}-day horizon" + (" (exploratory)" if h in EXPLORATORY else ""), "", *table(m, order, INCUMBENT[h]), "", "Weekly top-N among eligible customers:", "",
              *toptable(t, [o for o in order if o != "elig-constant"]), "",
              f"**Selected by the rule:** `{res[h]['chosen']}`" + (" (the incumbent: no candidate qualified)."
                                                                 if res[h]["chosen"] == INCUMBENT[h] else "."), ""]
    L += ["## 3. Early warning (Alert Timing method)", "",
          "Share of observed dormancy events whose customer was in that week's top N, ranked among **all** active customers "
          "on the alert date 60, 30 and 7 days before the event (alert dates after 31 Dec 2010, train-only fits; model "
          "horizon 90, 60 and 30 days). The website rule and `rfm-elig` rows reproduce `processed/alert_timing.md`.", "",
          "| Lead | Events | Ranker | " + " | ".join(f"Capture @{n}" for n in sorted(early["N"].unique())) + " |",
          "|---|---:|---|" + "---:|" * early["N"].nunique()]
    for (lead, name), g in early.groupby(["lead", "ranker"], sort=False):
        L.append(f"| {lead} days | {g['events'].iloc[0]:,} | {name} | " + " | ".join(pct(v) for v in g.sort_values("N")["capture"]) + " |")
    L += ["", "### Post-hoc: ranking customers at the same distance from the threshold", "",
          "**Added after the results above were seen; not pre-specified and not used for any decision.** The list above "
          "ranks all active customers, so every risk score puts customers days from the threshold first. Here each score "
          "is compared only among customers in the same recency band on the alert date (`alert_timing.py` Section 3 "
          "method, alert dates after 31 Dec 2010, complete follow-up): AUC 0.5 = no information about who goes on to "
          "become dormant.", "",
          "| Lead band | Recency band | Rows | Became dormant | " + " | ".join(f"AUC: {n}" for n in bands["score"].unique()) + " |",
          "|---|---|---:|---:|" + "---:|" * bands["score"].nunique()]
    for lead, g in bands.groupby("lead", sort=False):
        L.append(f"| {lead}–{lead + 6} days | {D - lead - 6}–{D - lead} days | {g['rows'].iloc[0]:,} | {pct(g['rate'].iloc[0])} | "
                 + " | ".join(f3(v) for v in g["auc"]) + " |")
    L += ["", "## 4. Test period (exploratory, after selection)", ""]
    for h in HORIZONS:
        m, t, _ = res[h]["test"]
        L += [f"### {h}-day horizon" + (" (exploratory)" if h in EXPLORATORY else ""), "", *table(m, order, INCUMBENT[h]), "",
              *toptable(t, [o for o in order if o != "elig-constant"]), ""]
    (m, t, _), r, cd = ext
    cand = ["fw180-rhythm-lr", "fw180-rhythm-gbt"]
    rule = t.loc[("website rule", 100), "capture"]
    passed = [n for n in cand if m.loc[n, "d_best_hi"] < 0 and t.loc[(n, 100), "capture"] >= rule - TOLERANCE]
    L += ["## 5. External check on CDNOW (refitted, h = 60)", "",
          f"CDNOW roles and data from `cdnow_refit.py` (train: {len(r['train']):,} eligible rows; test: {len(r['test']):,} "
          f"eligible rows from {r['test']['scoring_date'].min():%d %b %Y}). Single purchase day among eligible test rows: "
          f"{pct(r['test']['single'].mean())} (every CDNOW customer joined in early 1997, so anyone still active in 1998 has "
          "bought at least twice). The Online Retail II coefficients are not applied here.", "",
          *table(m, ["elig-constant", "recency-elig", "fw180-days", *cand], "fw180-days"), "",
          *toptable(t, ["recency-elig", "fw180-days", *cand]), "",
          "**Rule (a)+(b) against `fw180-days`:** " + (", ".join(f"`{n}`" for n in passed) + " qualifies." if passed
                                                       else "no candidate qualifies."), ""]
    chosen = {h: res[h]["chosen"] for h in HORIZONS}
    stale = [] if chosen == INTERPRETED else [
        f"> **Warning: the selections above ({chosen}) differ from those Section 6 was written for ({INTERPRETED}). "
        "Re-read the tables before relying on the text below.**", ""]
    return "\n".join(L + ["", *stale, INTERPRETATION]), res, early, ext


INTERPRETED = {30: "recency-elig", 60: "fw180-days", 90: "fw180-rhythm-lr"}   # the selection Section 6 was written for
INTERPRETATION = """## 6. Interpretation

**The personal-rhythm feature adds nothing measurable.**

- *On top of the best earlier model* (`fw180-days`), adding rhythm changes the eligible Brier score by at most 0.0004
  at any horizon, on validation, on test and on CDNOW. At 90 days (exploratory) `fw180-rhythm-lr` meets the letter of
  the selection rule (interval −0.0005 to −0.0002), but the difference is 0.25% of the score. The interval is narrow
  only because the two models make almost identical predictions. Read it as no gain.
- *On its own, instead of the 180-day features* (`rhythm-lr`), it is no better than recency alone at 30 and 60 days
  on validation, and clearly worse than `fw180-days`.
- *Why:* at a fixed recency, "days silent ÷ usual gap" mostly encodes the usual gap, which the purchase-day count in
  the 180-day window already carries. And many rows have no gap at all: 42% of eligible training rows (h = 60) are
  customers with a single purchase day, because the data start in December 2009 and early dates are dominated by
  first-time buyers.

**Gradient-boosted trees do not beat logistic regression with the same inputs.** Their Brier score is worse than the
incumbent's on validation at every horizon, and their calibration slopes are below 1 (0.82–0.91 on validation):
predictions too extreme, the usual sign of fitting the training season too closely. On CDNOW they tie. The settings
were fixed, not tuned, by design: tuning on validation would have been one more look at an already-used period.

**Contact lists do not change.** On validation every candidate is within half a percentage point of the website
rule's top-N capture, and within 1.2 points on test, as `fw180-days` already was. The top of every list is customers
days from the threshold, where recency decides.

**Early warning: the signal exists, but it is not in the rhythm, and a top-N list cannot use it.**

- Ranked among all active customers, no model reaches customers 60 days before dormancy (at most 1.7% at N = 200,
  against 10.3% for a random list). Any risk score puts the customers closest to the threshold first.
- Compared only with customers at the same distance from the threshold (post-hoc table), purchase-history models
  separate who will go dormant 60 days ahead with an AUC of about 0.74, against 0.72 for lower spend alone. Rhythm
  adds nothing there either (0.744 with it, 0.745 without).
- So an earlier warning would need a different list design: for example, "customers 30 days into their silence, most
  at risk first", rather than one list ranked by risk. That is a product decision as much as a modelling one, and it
  would need its own prospective evaluation.

**Recommendation.**

- Keep the references from `fixed_window_evaluation.md`: `recency-elig` at 30 days, `fw180-days` at 60 and 90 days.
  Do not add the rhythm feature or the boosted trees.
- The website stays as it is: the recency-based watchlist for outreach; models offline only.
- Future work, in order of promise: a within-band early-warning list evaluated prospectively; a survival or
  buy-till-you-die model (BG/NBD) as an external benchmark; information beyond transactions (engagement, returns,
  service contacts), which is what would let a model see a customer drifting before the silence grows.

**Not addressed:** whether contacting anyone changes what they do. Every number here describes who became dormant,
not who could have been kept.
"""


if __name__ == "__main__":
    inv, canc, df = prepare()
    df = rhythm_features(inv, df)
    text = report(inv, df)[0]
    REPORT.write_text(text)
    print(text)

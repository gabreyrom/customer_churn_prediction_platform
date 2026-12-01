"""Checks for rhythm.py: gap and rhythm values, no future purchases, one count per purchase day, train-only fitting.
Run: python -m tests.test_rhythm   (pandas, numpy, scikit-learn; matplotlib through evaluate_models.py)"""
import numpy as np
import pandas as pd

from analysis.build_snapshots import TRAIN_END
from analysis.rhythm import CANDIDATES, fit_candidates, rhythm_features


def invoices(rows):
    return pd.DataFrame(rows, columns=["customer", "date", "amount"]).assign(date=lambda d: pd.to_datetime(d["date"]))


def snap(rows):
    return pd.DataFrame(rows, columns=["customer", "scoring_date", "days_since_last"]).assign(
        scoring_date=lambda d: pd.to_datetime(d["scoring_date"]))


def test_values_single_and_same_day_invoices():
    inv = invoices([("A", "2011-01-01 09:00", 10), ("A", "2011-01-11 10:00", 5), ("A", "2011-01-11 15:00", 5),  # 2 invoices, 1 day
                    ("A", "2011-01-31 08:00", 7), ("B", "2011-01-20 12:00", 3)])
    f = rhythm_features(inv, snap([("A", "2011-01-15", 4), ("A", "2011-02-05", 5), ("B", "2011-02-05", 16)]))
    a1, a2, b = f.iloc[0], f.iloc[1], f.iloc[2]
    assert a1["gap_med"] == 10 and a1["single"] == 0 and abs(a1["rhythm"] - 0.4) < 1e-12      # gaps: 10
    assert a2["gap_med"] == 15 and abs(a2["rhythm"] - 5 / 15) < 1e-12                          # gaps: 10, 20
    assert b["single"] == 1 and b["rhythm"] == 0 and np.isnan(b["gap_med"])


def test_no_future_purchases():
    base = invoices([("A", "2011-01-01", 1), ("A", "2011-01-21", 1)])
    s = snap([("A", "2011-02-01", 11)])
    later = pd.concat([base, invoices([("A", "2011-02-03", 1), ("A", "2011-03-01", 1)])], ignore_index=True)
    assert rhythm_features(base, s).equals(rhythm_features(later, s))
    same_day_late = pd.concat([base, invoices([("A", "2011-02-01 23:30", 1)])], ignore_index=True)   # end of day s counts
    try:
        rhythm_features(same_day_late, s)
    except AssertionError:
        pass                                    # its recency would be 0, not 11: the consistency check must catch it
    else:
        raise AssertionError("a purchase on the scoring date must change the last purchase day")


def test_fit_uses_training_rows_only_and_zero_when_ineligible():
    rng = np.random.default_rng(0)
    n = 4000
    s = pd.to_datetime("2010-06-03") + pd.to_timedelta(rng.integers(0, 70, n) * 7, unit="D")
    df = pd.DataFrame({"customer": rng.integers(0, 500, n).astype(str), "scoring_date": s,
                       "days_since_last": rng.integers(0, 90, n), "days_180": rng.integers(1, 20, n),
                       "spend_180": rng.gamma(2, 300, n), "tenure_180": rng.integers(1, 181, n),
                       "rhythm": rng.gamma(1, 1, n), "single": rng.integers(0, 2, n)})
    df["y_60"] = (rng.random(n) < 1 / (1 + np.exp(-(df["days_since_last"] - 60) / 10))).astype(float)
    later = df["scoring_date"] + pd.Timedelta(days=60) > TRAIN_END
    flipped = df.assign(y_60=np.where(later, 1 - df["y_60"], df["y_60"]))      # change every non-training label
    p1, _ = fit_candidates(df, 60, pd.Timestamp("2009-12-01"))
    p2, _ = fit_candidates(flipped, 60, pd.Timestamp("2009-12-01"))
    for name in CANDIDATES:
        a, b = p1[name](df), p2[name](df)
        assert np.allclose(a, b), name
        assert (a[df["days_since_last"] < 30] == 0).all() and (a[df["days_since_last"] >= 30] > 0).all(), name


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all rhythm checks passed")

"""Checks for cdnow_refit.py: split boundaries, test labels never reach the fit, frozen parameters round-trip.
Run: python -m tests.test_cdnow (or pytest). Needs pandas and numpy only; no download."""
import json

import numpy as np
import pandas as pd

from analysis.cdnow_refit import fit, predictors, roles


def rows(dates, n=40, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s in pd.to_datetime(dates):
        rec = rng.integers(0, 90, n)
        out.append(pd.DataFrame({"customer": [f"c{i}" for i in range(n)], "scoring_date": s, "days_since_last": rec,
                                 "days_180": rng.integers(1, 6, n), "spend_180": rng.uniform(10, 200, n).round(2),
                                 "tenure_180": rng.integers(30, 181, n), "monetary": rng.uniform(10, 500, n).round(2),
                                 "crossing_date": s + pd.to_timedelta(90 - rec, unit="D"),
                                 "y_60": ((rec >= 30) & (rng.random(n) < 0.8)).astype(int)}))
    return pd.concat(out, ignore_index=True)


def test_split_boundaries():
    df = rows(["1997-10-28", "1997-11-01", "1997-11-02", "1997-12-31", "1998-01-01", "1998-05-01", "1998-05-02"])
    r = roles(df)
    # train: label matures by 31 Dec 1997 (s + 60 <= split); test: after the split, follow-up complete by 30 Jun 1998
    assert set(r["train"]["scoring_date"].dt.strftime("%m-%d")) == {"10-28", "11-01"}
    assert set(r["test"]["scoring_date"].dt.strftime("%m-%d")) == {"01-01", "05-01"}
    for g in r.values():
        assert (g["days_since_last"] >= 30).all()


def test_fit_ignores_test_labels_and_round_trips():
    df = rows(["1997-08-05", "1997-09-02", "1998-02-03", "1998-03-03"], n=300)
    before = fit(roles(df)["train"])
    flipped = df.copy()
    t = flipped["scoring_date"] > "1997-12-31"
    flipped.loc[t, "y_60"] = 1 - flipped.loc[t, "y_60"]              # change every test label
    assert fit(roles(flipped)["train"]) == before
    frozen = json.loads(json.dumps(before))                          # as written to and read from the frozen file
    for name, f in predictors(frozen).items():
        p = f(df)
        assert ((p > 0) == (df["days_since_last"] >= 30)).all() and (p < 1).all(), name
    assert np.allclose(predictors(frozen)["elig-constant"](df[df["days_since_last"] >= 30]), before["elig-constant"]["rate"])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all CDNOW refit checks passed")

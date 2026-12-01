"""Checks for segments.py on hand-made invoices and the real data. Run: python -m tests.test_segments (or pytest)."""
import itertools

import pandas as pd

from core import segments as sg

T0 = pd.Timestamp("2010-01-01")
day = lambda n, hour=12: T0 + pd.Timedelta(days=n, hours=hour)
CUTS = {"recency": 30, "frequency": 3, "monetary": 100.0}


def invoices(rows):
    """rows: (customer, day or timestamp, amount)"""
    return pd.DataFrame([(c, f"{i:06d}", d if isinstance(d, pd.Timestamp) else day(d), a) for i, (c, d, a) in enumerate(rows)],
                        columns=["customer", "invoice", "date", "amount"])


def test_rfm_and_date_boundary():
    inv = invoices([("00042", 0, 10.0), ("00042", 400, 20.0), ("00042", day(500, 23), 30.0), ("00042", 501, 999.0),
                    ("00007", 501, 5.0)])
    t = sg.rfm_table(inv, day(500, 0))
    assert list(t.index) == ["00042"]                      # IDs stay strings; a customer first seen later is absent
    r = t.loc["00042"]
    # 23:00 on the as-of day counts, day 501 does not; day 0 is outside the 365-day window but still sets tenure
    assert (r.recency, r.tenure, r.frequency, r.monetary) == (0, 500, 2, 50.0)
    assert sg.rfm_table(inv, day(136, 0)).loc["00042", "frequency"] == 1   # window (as_of - 365, as_of] ...
    assert sg.rfm_table(inv, day(365, 0)).loc["00042", "frequency"] == 0   # ... drops a purchase exactly 365 days old


def test_ties_and_mapping():
    t = pd.DataFrame({"recency": [30, 31, 30, 0, 89, 90], "frequency": [3, 3, 2, 9, 1, 9], "monetary": [100.0, 99.99, 100.0, 5.0, 1.0, 9e9],
                      "tenure": 400, "new": [False, True, False, True, False, True]}, index=list("abcdef"))
    a = sg.assign(t, CUTS, 90)
    assert a["code"].to_dict() == {"a": "HHH", "b": "LHL", "c": "HLH", "d": "HHL", "e": "LLL"}   # equal to cutoff = high
    assert "f" not in a.index                                                               # dormant: no segment
    assert a.loc["e", "segment"] == "Low activity" and a.loc["a", "segment"] == "Core customers"
    assert a["new"].to_dict() == {"a": False, "b": True, "c": False, "d": True, "e": False}   # flag passes through
    assert a.loc["b", "segment"] == sg.NAMES["LHL"] and a.loc["d", "segment"] == sg.NAMES["HHL"]   # ... and never renames
    assert set(sg.NAMES) == {"".join(p) for p in itertools.product("HL", repeat=3)}
    assert len(set(sg.ORDER)) == 8 and sg.NEW not in sg.ORDER and sg.NAMES["LLL"] == "Low activity"


def test_recently_acquired_flag():
    inv = invoices([("old", 0, 1.0), ("old", 390, 1.0), ("new", 390, 1.0), ("early", 100, 1.0)])
    flag = lambda cust, d: bool(sg.rfm_table(inv, day(d, 0)).loc[cust, "new"])
    assert sg.NEW_DAYS == 30 and sg.MIN_PRIOR == 270
    assert flag("new", 390) and flag("new", 419) and not flag("new", 420)   # tenure 0 and 29 flagged, 30 is not
    assert not flag("old", 400)                                             # a later purchase does not make a customer new
    assert not flag("early", 110)                                           # only 100 days of data before it
    inv2 = invoices([("x", 0, 1.0), ("edge", 270, 1.0), ("short", 269, 1.0)])
    t = sg.rfm_table(inv2, day(275, 0))
    assert t.loc["edge", "new"] and not t.loc["short", "new"]               # exactly 270 days of prior data is enough
    a = sg.assign(sg.rfm_table(inv, day(400, 0)), CUTS, 90)
    assert a.loc["new", "new"] and a.loc["new", "segment"] == sg.NAMES["HLL"]   # flagged, still in an RFM segment
    assert sg.summary(a).loc[sg.NAMES["HLL"], "new"] == 1


def test_dormancy_date():
    assert sg.dormancy_date(day(10, 15), 90) == day(100, 0)                 # purchase day + threshold, time dropped
    assert sg.dormancy_date(day(10), 60) == day(70, 0) and sg.dormancy_date(day(10), 120) == day(130, 0)
    inv = invoices([("a", 0, 1.0), ("a", 50, 1.0), ("a", 200, 1.0)])
    last = lambda d: sg.rfm_table(inv, day(d, 0)).loc["a", "last"]
    assert sg.dormancy_date(last(60), 90) == day(140, 0)                    # the day-200 purchase is not known on day 60
    assert sg.dormancy_date(last(200), 90) == day(290, 0)


def test_insufficient_data():
    inv = invoices([("a", 0, 1.0), ("a", 300, 1.0)])
    ref = pd.DatetimeIndex([day(310, 0)])
    assert sg.cutoffs(inv, day(309, 0), 90, ref) is None            # as-of before the reference date
    assert sg.cutoffs(inv, day(320, 0), 90, ref) is None            # too few reference customers
    s = sg.summary(sg.assign(sg.rfm_table(inv, day(320, 0)), CUTS, 90))
    assert s["customers"].sum() == 1 and (s["customers"] == 0).sum() == 7   # missing groups stay, with zero


def test_real_data_no_future_and_one_segment():
    inv = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    assert sg.cutoffs(inv, "2010-12-29", 90) is None
    for d in ["2011-03-31", "2011-09-08"]:
        cut = inv[inv["date"] < pd.Timestamp(d) + pd.Timedelta(days=1)]   # everything after the date removed
        full, trunc = sg.assign(sg.rfm_table(inv, d), sg.cutoffs(inv, d, 90), 90), sg.assign(sg.rfm_table(cut, d), sg.cutoffs(cut, d, 90), 90)
        pd.testing.assert_frame_equal(full, trunc)
        assert sg.cutoffs(inv, d, 90) == sg.cutoffs(inv, "2011-12-09", 90)   # cutoffs do not move with the date
        assert full["segment"].isin(sg.ORDER).all() and full.index.is_unique and sg.summary(full)["customers"].sum() == len(full)
        assert 0 < full["new"].sum() < len(full) and (full.loc[full["new"], "tenure"] < 30).all()
        assert (full["last"] <= pd.Timestamp(d)).all() and (full["frequency"] >= 1).all()


def test_sections_share_controls_and_respect_reference_period():
    import datetime as dt

    from streamlit.testing.v1 import AppTest
    texts = lambda at: " ".join(e.value for e in [*at.caption, *at.error, *at.info, *at.warning])
    status = AppTest.from_file("../app_pages/analytics_page.py", default_timeout=120).run()
    status.date_input[0].set_value(dt.date(2011, 3, 31)).run()
    status.selectbox[0].set_value(60).run()
    assert not status.exception and ("Dormancy date if there is no further purchase" in texts(status)
                                     or "Dormancy threshold reached on" in texts(status))
    seg = AppTest.from_file("../app_pages/analytics_page.py", default_timeout=120)
    seg.session_state["as_of"], seg.session_state["threshold"] = status.session_state["as_of"], status.session_state["threshold"]
    seg.run()                                    # a new session picks up both settings from the shared state
    assert not seg.exception and seg.date_input[0].value == dt.date(2011, 3, 31) and seg.selectbox[0].value == 60
    assert any("**Cutoffs** from the reference dates" in c.value for c in seg.caption)
    inv = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    members = lambda t: sg.assign(sg.rfm_table(inv, "2011-03-31"), sg.cutoffs(inv, "2011-03-31", t), t)
    top = lambda a: a[a["segment"] == sg.ORDER[0]].sort_values("monetary", ascending=False).iloc[0]   # default timeline
    act = members(60)
    tiles = {m.label: m.value for m in seg.metric}
    assert tiles["Active (segmented)"] == f"{len(act):,}" and tiles["Recently acquired (flag)"] == f"{act['new'].sum():,}"
    assert f"Dormancy date if there is no further purchase: {sg.dormancy_date(top(act)['last'], 60):%d %b %Y}" in texts(seg)
    seg.selectbox[0].set_value(120).run()        # the date follows the threshold
    assert f"Dormancy date if there is no further purchase: {sg.dormancy_date(top(members(120))['last'], 120):%d %b %Y}" in texts(seg)
    seg.date_input[0].set_value(dt.date(2010, 6, 30)).run()   # before the reference period: explained, date untouched
    assert not seg.exception and "No segments for 30 Jun 2010" in seg.error[0].value
    assert "Active (segmented)" not in [m.label for m in seg.metric] and seg.metric   # status still shown
    assert seg.session_state["as_of"] == dt.date(2010, 6, 30)
    status.session_state["as_of"], status.session_state["threshold"] = seg.session_state["as_of"], seg.session_state["threshold"]
    status.run()                                 # the status page still works for that early date
    assert not status.exception and status.date_input[0].value == dt.date(2010, 6, 30) and status.metric


def test_clusters_cover_the_segmented_customers():
    inv = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    act = sg.assign(sg.rfm_table(inv, "2011-12-09"), sg.cutoffs(inv, "2011-12-09", 90), 90)
    res, reason = sg.clusters(act)
    pts, prof = res["points"], res["profile"]
    assert reason is None and list(pts.index) == list(act.index)                       # same customers, same order
    assert list(prof.index) == [f"Cluster {i}" for i in range(1, 5)] and prof["customers"].sum() == len(act)
    assert prof["customers"].is_monotonic_decreasing and abs(prof["share"].sum() - 1) < 1e-9
    assert prof.loc["Cluster 1", "monetary"] == pts.loc[pts["cluster"] == "Cluster 1", "monetary"].median()
    assert 0 < res["explained"][1] <= res["explained"][0] < 1
    again = sg.clusters(act)[0]                                                         # fixed seed: same result
    assert (again["points"]["cluster"] == pts["cluster"]).all() and (again["points"]["pc1"] == pts["pc1"]).all()
    assert sg.clusters(act.head(sg.MIN_CLUSTER_CUSTOMERS - 1)) == (None, "too_few_customers")
    same = pd.concat([act.iloc[[0, 1, 2]]] * 20)                                        # 60 rows, 3 distinct profiles
    assert sg.clusters(same) == (None, "too_few_profiles")


def test_scatter_axes_swap_and_filter():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app_pages/analytics_page.py", default_timeout=120).run()
    x, y = at.selectbox(key="scatter-x"), at.selectbox(key="scatter-y")
    assert (x.value, y.value) == ("monetary", "recency") and not at.exception
    cap = lambda: next(c.value for c in at.caption if "active customer (" in c.value)
    assert "Dashed line: 60 days since the last purchase" in cap() and "top right" in cap() and "(2,884 of 2,884 shown)" in cap()
    at.selectbox(key="scatter-y").set_value("monetary").run()                           # same field as X: the axes swap
    assert (at.selectbox(key="scatter-x").value, at.selectbox(key="scatter-y").value) == ("recency", "monetary")
    at.button[[b.label for b in at.button].index("Swap axes")].click().run()
    assert (at.selectbox(key="scatter-x").value, at.selectbox(key="scatter-y").value) == ("monetary", "recency")
    at.selectbox(key="scatter-x").set_value("tenure").run()
    at.selectbox(key="scatter-y").set_value("frequency").run()                          # no recency axis: no dashed line
    assert "Dashed line" not in cap()
    pills = next(b for b in at.button_group if b.label == "RFM groups shown")
    pills.set_value(["Low activity"]).run()
    assert "(893 of 2,884 shown)" in cap() and not at.exception
    next(b for b in at.button_group if b.label == "RFM groups shown").set_value([]).run()
    assert any("Choose at least one RFM group" in i.value for i in at.info)
    prof = next(t for t in at.table if "Name" in t.value.columns).value                  # the clusters still cover everyone
    assert prof["Customers"].str.replace(",", "").astype(int).sum() == 2884 and len(prof) == 4
    saved, sg.MIN_CLUSTER_CUSTOMERS = sg.MIN_CLUSTER_CUSTOMERS, 10 ** 6                 # too few customers to cluster
    try:
        at = AppTest.from_file("../app_pages/analytics_page.py", default_timeout=120).run()
    finally:
        sg.MIN_CLUSTER_CUSTOMERS = saved
    assert not at.exception and any("No clusters for this snapshot" in i.value for i in at.info)
    assert at.selectbox(key="scatter-x").value == "monetary" and any(m.label == "Active (segmented)" for m in at.metric)
    assert not any("Name" in t.value.columns for t in at.table)                         # no profile table, the rest stays


def test_tabs_and_customer_history():
    import datetime as dt

    from core import dashboard as db
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app_pages/analytics_page.py", default_timeout=120).run()
    assert [t.label for t in at.tabs] == ["Status & Outreach", "Customer History", "RFM Segments", "PCA Clusters"]
    inv = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    rfm = db.status_table(inv, at.session_state["as_of"], at.session_state["threshold"])
    pick = rfm[rfm["status"] == "Dormant"].index[0]                       # any customer, chosen in Customer History only
    at.selectbox(key="history-customer").set_value(pick).run()
    tiles = {m.label: m.value for m in at.metric}
    assert not at.exception and tiles["Days since last purchase"] == f"{rfm.loc[pick, 'recency']:,}" and tiles["Status"] == "Dormant"
    assert any(f"Customer {pick} purchase timeline" in h.value for h in at.subheader)
    last = inv[inv["customer"] == pick]["date"].max().normalize()
    assert tiles["Most recent purchase"] == f"{last:%d %b %Y}"
    assert tiles["Reached dormancy threshold on"] == f"{sg.dormancy_date(last, 90):%d %b %Y}"     # already dormant
    near = rfm[rfm["status"] == "Approaching dormancy"]
    md = " ".join(m.value for m in at.markdown)
    stake = near["monetary"].sum()                                          # past spend of the approaching customers
    assert (f"**{len(near) / len(rfm):.1%} of customers are approaching dormancy, with £{stake:,.0f} in past gross spend "
            f"({stake / rfm['monetary'].sum():.1%} of all customers' spend).**" in md
            and f"{(near['recency'] >= 83).sum():,} of them within the next 7 days" in md and "not revenue at risk" in md)
    act = sg.assign(sg.rfm_table(inv, at.session_state["as_of"]), sg.cutoffs(inv, at.session_state["as_of"], 90), 90)
    summ = sg.summary(act)
    spend = act.groupby("segment")["monetary"].sum()                         # spend concentration leads RFM Segments
    lead, drift = spend.idxmax(), sg.NAMES["LHH"]
    assert lead == sg.NAMES["HHH"]
    assert (f"**{lead}: {len(act[act['segment'] == lead]) / len(act):.0%} of active customers, "
            f"{spend[lead] / spend.sum():.0%} of active customers' spend over the last {sg.WINDOW} days.**") in md
    assert f"Another {(act['segment'] == drift).sum():,} **{drift}** customers" in md and f"hold {spend[drift] / spend.sum():.0%}:" in md
    top = summ["customers"].idxmax()
    assert f"Largest segment by count: **{top}**, {summ.loc[top, 'customers']:,} of {len(act):,} active customers" in md
    prof = sg.clusters(act)[0]["profile"]                                    # the highest-spending cluster leads PCA
    star = prof["monetary"].idxmax()
    assert f"**{star} · " in md and f"{prof.loc[star, 'share']:.0%} of active customers and the highest-spending cluster**" in md
    assert f"The {len(act):,} active customers in 4 clusters" in md
    # the Info links sit near the top of each tab, styled as links (inside an infolink-* container)
    keys = [c.key for c in at.container if c.key and c.key.startswith("infolink-")]
    assert {"infolink-questions", "infolink-data", "infolink-segments", "infolink-clusters"} <= set(keys), keys
    assert any("Cluster numbers and names can change across snapshots" in w.value for w in at.warning)
    for gone in ("Reading the clusters", "Definitions", "The eight groups and key limitations"):
        assert gone not in md + " ".join(h.value for h in at.subheader)
    assert "Key limitations" in [h.value for h in at.subheader]
    # readable customer tables: labelled columns, no repeated status column
    watch, dormant = (d.value for d in at.dataframe[:2])
    assert list(watch.columns) == list(dormant.columns) == ["customer", "recency", "frequency", "monetary"]
    assert list(watch["customer"]) == list(near.sort_values(["recency", "monetary"], ascending=False).index[:10])
    btn = next(b for b in at.button if "Customer History" in b.label or "open its history" in b.label)
    assert btn.disabled and btn.label == "Select a row to open its history"          # nothing selected yet
    segs = next(t.value for t in at.table if "Description" in t.value.columns)
    assert dict(zip(segs["RFM"], segs["Description"])) == sg.DESCRIPTIONS and len(segs) == 8
    assert [m.label for m in at.metric if m.label in ("Active (segmented)", "Recently acquired (flag)",
                                                      "Dormant (not segmented)")] == ["Active (segmented)", "Recently acquired (flag)"]
    # PCA: names agree with the profile medians and the active customers' thirds; axes follow the signed loadings
    res = sg.clusters(act)[0]
    prof, load = res["profile"], res["loadings"]
    q = act[["recency", "frequency", "monetary"]].quantile([1 / 3, 2 / 3])
    table = next(t.value for t in at.table if "Name" in t.value.columns).rename(columns={"Name": "name"})
    for c, r in prof.iterrows():
        words = set(table.at[c, "name"].lower().split(", "))
        expect = {w for w, hit in (("recent", r.recency < q.at[1 / 3, "recency"]), ("less recent", r.recency > q.at[2 / 3, "recency"]),
                                   ("infrequent", r.frequency < q.at[1 / 3, "frequency"]), ("frequent", r.frequency > q.at[2 / 3, "frequency"]),
                                   ("low spend", r.monetary < q.at[1 / 3, "monetary"]), ("high spend", r.monetary > q.at[2 / 3, "monetary"])) if hit}
        assert words == (expect or {"mid-range"}), (c, words, expect)
    assert table.loc["Cluster 4", "name"] == "Recent, frequent, high spend" and table.loc["Cluster 1", "name"] == "Mid-range"
    axes = next(m.value for m in at.markdown if m.value.startswith("**Moving right (PC1)**"))
    assert load.at["pc1", "frequency"] > 0.4 and "more invoices" in axes.split("**Moving up")[0]
    assert load.at["pc2", "recency"] > 0.4 and "a longer time since the last purchase" in axes.split("**Moving up")[1]
    # Customer History: labels show status; a customer missing from a new snapshot falls back to the watchlist top
    options = at.selectbox(key="history-customer").options
    assert f"{pick} · Dormant" in options
    late = inv.groupby("customer")["date"].min().idxmax()                            # first purchase is the latest
    at.selectbox(key="history-customer").set_value(late).run()
    at.date_input[0].set_value(dt.date(2011, 6, 30)).run()
    early = db.status_table(inv, dt.date(2011, 6, 30), 90)
    top = early[early["status"] == "Approaching dormancy"].sort_values(["recency", "monetary"], ascending=False).index[0]
    assert not at.exception and late not in early.index and at.selectbox(key="history-customer").value == top
    model = AppTest.from_file("../app_pages/model_page.py", default_timeout=120).run()
    assert not model.exception and [t.label for t in model.tabs] == ["Alert Timing", "Model Sensitivity"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all segment checks passed")

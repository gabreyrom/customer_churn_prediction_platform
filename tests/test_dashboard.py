"""Checks for the Ask the Dashboard handlers (dashboard.py), the Gemini router (gemini_router.py, always mocked: no
network call is made) and the Customer status page. Run: python -m tests.test_dashboard (or pytest). The page checks need
streamlit."""
import datetime as dt
import io
import json
import os
import socket
import urllib.error
from contextlib import contextmanager

import pandas as pd

from core import dashboard as db
from core import gemini_router as gr
from core import segments as sg
from core import upload

INFO = {"name": "Test data"}
T0 = pd.Timestamp("2010-01-01")


def inv(rows):
    return pd.DataFrame([(c, f"{i:06d}", T0 + pd.Timedelta(days=d, hours=12), a) for i, (c, d, a) in enumerate(rows)],
                        columns=["customer", "invoice", "date", "amount"])


def test_dormant_count_matches_status_table():
    x = inv([("a", 0, 5.0), ("b", 50, 5.0), ("c", 100, 5.0), ("d", 141, 5.0)])
    as_of = T0 + pd.Timedelta(days=140)           # a: 140 days, b: 90 (dormant at T=90), c: 40, d: after the date
    a = db.answer("dormant_count", x, INFO, as_of, 90)
    assert a["value"] == 2 == (db.status_table(x, as_of, 90)["status"] == "Dormant").sum()
    assert db.answer("dormant_count", x, INFO, as_of, 120)["value"] == 1
    assert a["context"] == "Dataset: Test data · As of: 21 May 2010 · Dormancy threshold: 90 days"


def test_largest_segment_unavailable_and_ties():
    x = inv([("a", 0, 5.0), ("a", 10, 5.0)])                 # history far shorter than the 365-day window
    a = db.answer("largest_rfm_segment", x, INFO, T0 + pd.Timedelta(days=10), 90)
    assert a["segments"] is None and "ends on" in a["text"] and "dormant count is unaffected" in a["text"]
    # a tie: two customers each in Core customers (HHH) and Low activity (LLL), one dormant customer left out
    table = pd.DataFrame({"recency": [1, 2, 50, 60, 95], "frequency": 5 * [3], "monetary": [200.0, 300.0, 1.0, 2.0, 9.0],
                          "tenure": 400, "new": False}, index=list("abcde"))
    table.loc[["c", "d"], "frequency"] = 1
    saved = sg.availability, sg.rfm_table
    sg.availability, sg.rfm_table = (lambda *_: ({"recency": 30, "frequency": 3, "monetary": 100.0}, None)), (lambda *_: table)
    try:
        a = db.answer("largest_rfm_segment", x, INFO, T0, 90)
    finally:
        sg.availability, sg.rfm_table = saved
    assert a["segments"] == [("Core customers", 2, 0.5), ("Low activity", 2, 0.5)]
    assert a["text"].startswith("2 RFM segments tie for largest: **Core customers**, 2 of 4") and "(50.0%)" in a["text"]


def test_template_matches_segments_page_gate():
    raw = upload.read_table(upload.template_csv().encode())
    x = upload.to_invoices(raw, upload.guess_mapping(list(raw.columns)), grain="invoice")["invoices"]
    end = x["date"].max().normalize()
    cuts, reason = sg.availability(x, end, 90)          # the uploaded file's own cutoffs, as on Customer segments
    assert reason is None
    top = sg.assign(sg.rfm_table(x, end), cuts, 90)["segment"].value_counts()
    a = db.answer("largest_rfm_segment", x, INFO, end, 90)
    assert {s for s, *_ in a["segments"]} == set(top[top == top.max()].index)
    early = sg.reference_dates(x["date"].min().date()).max() - pd.Timedelta(days=1)
    assert sg.availability(x, early, 90) == (None, "date_too_early")
    assert "segments start on" in db.answer("largest_rfm_segment", x, INFO, early, 90)["text"]
    assert db.answer("dormant_count", x, INFO, early, 90)["value"] == (db.status_table(x, early, 90)["status"] == "Dormant").sum()


def test_real_data():
    x = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    assert db.answer("dormant_count", x, INFO, "2011-12-09", 90)["value"] == 2967
    a = db.answer("largest_rfm_segment", x, INFO, "2011-12-09", 90)
    assert a["segments"] == [("Low activity", 893, 893 / 2884)] and "(31.0%)" in a["text"]


def reply(label):
    return {"candidates": [{"content": {"parts": [{"text": label}]}, "finishReason": "STOP"}]}


@contextmanager
def gemini(fake, key="test-key"):
    """Replace the HTTP call with `fake(body, key)` and set (or, with key=None, remove) GEMINI_API_KEY."""
    saved_post, saved_key = gr._post, os.environ.pop("GEMINI_API_KEY", None)
    calls = []
    gr._post = lambda body, k: calls.append(body) or fake(body, k)
    if key:
        os.environ["GEMINI_API_KEY"] = key
    try:
        yield calls
    finally:
        gr._post = saved_post
        os.environ.pop("GEMINI_API_KEY", None)
        if saved_key is not None:
            os.environ["GEMINI_API_KEY"] = saved_key


def raise_(e):
    raise e


def test_router_labels_and_failures():
    for label in gr.LABELS:
        with gemini(lambda b, k, label=label: reply(label)):
            assert gr.route("anything", "k") == label
    with gemini(lambda b, k: reply(' "dormant_count" ')):            # quoted or padded enum text is accepted
        assert gr.route("q", "k") == "dormant_count"
    failures = {
        "label outside the enum": lambda b, k: reply("delete_customers"),
        "empty reply": lambda b, k: {"candidates": []},
        "blocked, no content": lambda b, k: {"candidates": [{"finishReason": "SAFETY"}]},
        "not JSON": lambda b, k: raise_(json.JSONDecodeError("x", "", 0)),
        "quota (429)": lambda b, k: raise_(urllib.error.HTTPError(gr.URL, 429, "Too Many Requests", {}, io.BytesIO(b"{}"))),
        "server error (503)": lambda b, k: raise_(urllib.error.HTTPError(gr.URL, 503, "Unavailable", {}, io.BytesIO(b"{}"))),
        "read timeout": lambda b, k: raise_(socket.timeout("timed out")),
        "connect timeout": lambda b, k: raise_(urllib.error.URLError(socket.timeout("timed out"))),
    }
    for name, fake in failures.items():
        with gemini(fake):
            try:
                gr.route("q", "k")
            except gr.Unavailable as e:
                assert e.__cause__ is None and (e.__context__ is None or e.__suppress_context__), name   # nothing chained from the request
            else:
                raise AssertionError(f"{name}: no Unavailable")


def test_request_holds_only_question_and_instructions():
    with gemini(lambda b, k: reply("dormant_count")) as calls:
        gr.route("How many lapsed customers are there?", "secret-key")
    body = calls[0]
    assert set(body) == {"systemInstruction", "contents", "generationConfig"}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "How many lapsed customers are there?"}]}]
    assert body["systemInstruction"] == {"parts": [{"text": gr.INSTRUCTIONS}]}
    assert body["generationConfig"]["responseSchema"]["enum"] == gr.LABELS and "secret-key" not in json.dumps(body)


def page(as_of=None, threshold=None, uploaded=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app_pages/analytics_page.py", default_timeout=120)
    if "GEMINI_API_KEY" not in os.environ:   # gemini(key=None): also hide a real key in .streamlit/secrets.toml
        at.secrets["GEMINI_API_KEY"] = ""
    if uploaded:
        at.session_state["uploaded"] = uploaded
    if as_of:
        at.session_state["as_of"], at.session_state["threshold"] = as_of, threshold
    return at.run()


def shown(at):
    """(answer markdown, caption lines) inside the Ask the Dashboard panel."""
    ex = next(c for c in at.container if c.key == "ask")
    md = [m.value for m in ex.markdown]
    return (md[-1] if md else None), [c.value for c in ex.caption]


def ask(at, question):
    at.text_input[0].set_value(question)
    at.button(key="FormSubmitter:ask-form-Ask").click()
    return at.run()


def tiles(at):
    return {m.label: m.value for m in at.metric}


def test_page_parity_all_intents():
    """Every typed intent (router mocked) against the summary tiles, shared controls and segments, 2 dates x 2 thresholds."""
    x = pd.read_csv("processed/invoices.csv.gz", dtype={"customer": str, "invoice": str}, parse_dates=["date"])
    order = iter([])
    with gemini(lambda b, k: reply(next(order))):
        for as_of in (dt.date(2011, 12, 9), dt.date(2011, 6, 30)):
            for threshold in (90, 120):
                at = page(as_of, threshold)
                t = tiles(at)
                n = {k: int(t[k].replace(",", "")) for k in ("Customers with a purchase so far", "Dormant")}
                total, dormant = n["Customers with a purchase so far"], n["Dormant"]
                cuts = sg.availability(x, as_of, threshold)[0]
                segs = sg.summary(sg.assign(sg.rfm_table(x, as_of), cuts, threshold))
                biggest = segs[segs["customers"] == segs["customers"].max()]
                expect = {
                    "dormant_count": f"**{t['Dormant']}** customers are dormant",
                    "approaching_count": f"**{t['Approaching dormancy']}** customers are approaching dormancy",
                    "engaged_count": f"**{t['Engaged']}** customers are engaged",
                    "total_customers": f"**{t['Customers with a purchase so far']}** customers have at least one",
                    "dormant_percentage": f"**{dormant / total:.1%}** of customers are dormant ({dormant:,} of {total:,}",
                    "dormancy_threshold": f"**{at.session_state['threshold']} days**",
                    "snapshot_date": f"**{at.session_state['as_of']:%d %b %Y}**",
                    "largest_rfm_segment": "; ".join(f"**{seg}**, {int(r.customers):,} of {int(segs['customers'].sum()):,} "
                                                     f"segmented active customers ({r.share:.1%})" for seg, r in biggest.iterrows()),
                }
                order = iter(expect)
                for intent, part in expect.items():
                    md, caps = shown(ask(at, f"typed paraphrase for {intent}"))
                    assert md.startswith(f"**{db.INTENTS[intent][0]}**") and part in md, (as_of, threshold, intent, md)
                    assert f"As of: {as_of:%d %b %Y} · Dormancy threshold: {threshold} days" in caps[-1]
                    assert not at.exception
                    print(f"  {as_of} T={threshold} {intent}: {md.split('**', 3)[3].split('**')[0]}")
                assert int(segs["customers"].sum()) + dormant == total            # segmented = active customers
        at = page(dt.date(2010, 6, 30), 90)                                       # before the segment reference period
        order = iter(["largest_rfm_segment", "dormant_count"])
        md, _ = shown(ask(at, "biggest segment?"))
        assert "RFM segments are not available" in md and "segments start on" in md, md
        md, _ = shown(ask(at, "dormant?"))
        assert f"**{tiles(at)['Dormant']}** customers are dormant" in md


def test_page_unsupported_failures_and_clearing():
    with gemini(lambda b, k: reply("unsupported")) as calls:
        at = page()
        md, _ = shown(ask(at, "What will sales be next year, and who should I email?"))
        assert md.startswith("That question isn't one I can answer") and "*How many customers are dormant?*" in md
        assert len(calls) == 1
    for name, fake in {"timeout": lambda b, k: raise_(socket.timeout()), "quota": lambda b, k: raise_(
            urllib.error.HTTPError(gr.URL, 429, "Too Many Requests", {}, io.BytesIO(b""))), "invalid": lambda b, k: reply("drop")}.items():
        with gemini(fake):
            at = page()
            md, _ = shown(ask(at, "How many customers are dormant?"))
            assert md.startswith("Typed questions are unavailable right now"), (name, md)
            at.button(key="ask-dormant_count").click().run()                     # the shortcut still answers
            assert f"**{tiles(at)['Dormant']}**" in shown(at)[0] and not at.exception
    with gemini(lambda b, k: reply("dormant_count")):
        at = page()
        assert "customers are dormant" in shown(ask(at, "lapsed customers?"))[0]
        at.selectbox(key="threshold").set_value(120).run()                        # a new threshold clears the answer
        assert shown(at)[0] is None and not at.exception


def test_page_without_key_and_on_uploaded_data():
    with gemini(lambda b, k: raise_(AssertionError("Gemini called")), key=None) as calls:
        at = page()
        assert not at.text_input and any("no Gemini API key" in c for c in shown(at)[1])
        for intent in db.SHORTCUTS:
            at.button(key=f"ask-{intent}").click().run()
            assert shown(at)[0].startswith(f"**{db.INTENTS[intent][0]}**") and not at.exception
    raw = upload.read_table(upload.template_csv().encode())
    x = upload.to_invoices(raw, upload.guess_mapping(list(raw.columns)), grain="invoice")["invoices"]
    up = {"invoices": x, "info": {"name": "minimum_template", "source": "Uploaded", "currency": "", "bundled": False}}
    with gemini(lambda b, k: raise_(AssertionError("Gemini called"))) as calls:   # a key is set, but data are uploaded
        at = page(uploaded=up)
        assert not at.text_input and any("only for the Online Retail II demo" in c for c in shown(at)[1])
        at.button(key="ask-dormant_count").click().run()
        assert f"**{tiles(at)['Dormant']}** customers are dormant" in shown(at)[0]
        at.button(key="ask-largest_rfm_segment").click().run()
        assert "Core customers" in shown(at)[0] and "Dataset: minimum_template" in shown(at)[1][-1]
        assert calls == [] and not at.exception


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all dashboard answer checks passed")

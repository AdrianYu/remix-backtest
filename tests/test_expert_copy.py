"""Copying an investor's reported holdings: the SEC filings, what a copy may know and when, and the
backtest that trades only when a new filing appears."""
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import load_bars_tolerant
from remix_backtest.data.provider import FIELDS, Bars
from remix_backtest.data.sec13f import Sec13F, amendment_type, parse_info_table, visible_day
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate as validate_graph
from remix_backtest.schema import Strategy


def table(*rows):
    body = "".join(
        f"<infoTable><nameOfIssuer>{n}</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>{c}</cusip><value>{v}</value>"
        f"<shrsOrPrnAmt><sshPrnamt>{s}</sshPrnamt><sshPrnamtType>{k}</sshPrnamtType></shrsOrPrnAmt>{f'<putCall>{pc}</putCall>' if pc else ''}</infoTable>"
        for n, c, v, s, k, pc in rows)
    return f'<?xml version="1.0"?><informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">{body}</informationTable>'


def primary(amend=None):
    return f"<edgarSubmission><coverPage>{f'<isAmendment>true</isAmendment><amendmentInfo><amendmentType>{amend}</amendmentType></amendmentInfo>' if amend else ''}</coverPage></edgarSubmission>"


CIK = "0000000042"
FILINGS = [  # accession, form, quarter end, accepted (UTC)
    ("0000000042-24-000001", "13F-HR", "2023-12-31", "2024-02-14T20:30:00.000Z"),  # 15:30 New York: public that day
    ("0000000042-24-000002", "13F-HR", "2024-03-31", "2024-05-15T21:30:00.000Z"),  # 17:30 New York: public the next day
    ("0000000042-24-000003", "13F-HR/A", "2024-03-31", "2024-05-20T14:00:00.000Z"),  # adds a holding to that quarter
    ("0000000042-24-000004", "13F-HR", "2024-06-30", "2024-08-14T14:00:00.000Z"),
    ("0000000042-24-000005", "13F-HR/A", "2024-06-30", "2024-08-20T14:00:00.000Z"),  # restates that quarter
]
TABLES = {
    "0000000042-24-000001": table(("APPLE INC", "037833100", 600, 10, "SH", None), ("COCA COLA", "191216100", 400, 10, "SH", None)),
    "0000000042-24-000002": table(("APPLE INC", "037833100", 500, 10, "SH", None), ("COCA COLA", "191216100", 300, 10, "SH", None),
                                  ("APPLE INC", "037833100", 999, 5, "SH", "Put"), ("SOME BOND", "000000AA1", 100, 100, "PRN", None),
                                  ("FOREIGN CO", "G0000X104", 200, 5, "SH", None)),
    "0000000042-24-000003": table(("CHEVRON", "166764100", 200, 10, "SH", None)),
    "0000000042-24-000004": table(("APPLE INC", "037833100", 100, 10, "SH", None)),
    "0000000042-24-000005": table(("COCA COLA", "191216100", 300, 10, "SH", None), ("AMERICAN EXPRESS", "025816109", 100, 10, "SH", None)),
}
AMEND = {"0000000042-24-000003": "NEW HOLDINGS", "0000000042-24-000005": "RESTATEMENT"}
TICKERS = {"037833100": "AAPL", "191216100": "KO", "166764100": "CVX", "025816109": "AXP"}


def sec_transport(calls, agents=None):
    def handle(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if agents is not None:
            agents.append(req.headers["user-agent"])
        path = req.url.path
        if path.endswith(f"CIK{CIK}.json"):
            rec = {"form": [f[1] for f in FILINGS], "accessionNumber": [f[0] for f in FILINGS], "reportDate": [f[2] for f in FILINGS], "acceptanceDateTime": [f[3] for f in FILINGS]}
            return httpx.Response(200, json={"name": "TEST CAPITAL", "filings": {"recent": rec, "files": []}})
        for acc, xml in TABLES.items():
            folder = acc.replace("-", "")
            if path.endswith(f"{folder}/index.json"):
                return httpx.Response(200, json={"directory": {"item": [{"name": "primary_doc.xml"}, {"name": "infotable.xml"}, {"name": "x-index.html"}]}})
            if path.endswith(f"{folder}/infotable.xml"):
                return httpx.Response(200, text=xml)
            if path.endswith(f"{folder}/primary_doc.xml"):
                return httpx.Response(200, text=primary(AMEND.get(acc)))
        return httpx.Response(404)
    return httpx.MockTransport(handle)


def figi_transport(asked, fail_first=False):
    state = {"failed": not fail_first}

    def handle(req: httpx.Request) -> httpx.Response:
        if not state["failed"]:
            state["failed"] = True
            return httpx.Response(500)
        jobs = json.loads(req.content)
        asked.extend(j["idValue"] for j in jobs)
        return httpx.Response(200, json=[{"data": [{"ticker": TICKERS[j["idValue"]], "exchCode": "US", "securityType": "Common Stock"}]} if j["idValue"] in TICKERS
                                         else {"warning": "No identifier found."} for j in jobs])
    return httpx.MockTransport(handle)


def make(tmp_path, fail_first=False):
    calls, asked = [], []
    s = Sec13F(tmp_path, transport=sec_transport(calls), figi_transport=figi_transport(asked, fail_first), pause=0, contact="")
    return s, calls, asked


def test_requests_to_the_sec_declare_who_is_asking(tmp_path, monkeypatch):
    """The SEC's fair-access policy asks for "Sample Company Name AdminContact@<sample company domain>.com"."""
    agents = []
    Sec13F(tmp_path / "a", transport=sec_transport([], agents), figi_transport=figi_transport([]), pause=0, contact="ops@example.com").filings(CIK)
    assert agents[-1] == "remix-backtest ops@example.com"
    monkeypatch.setenv("SEC_CONTACT", "admin@example.org")
    Sec13F(tmp_path / "b", transport=sec_transport([], agents), figi_transport=figi_transport([]), pause=0).filings(CIK)
    assert agents[-1] == "remix-backtest admin@example.org"  # the environment variable
    monkeypatch.delenv("SEC_CONTACT")
    Sec13F(tmp_path / "c", transport=sec_transport([], agents), figi_transport=figi_transport([]), pause=0).filings(CIK)
    assert agents[-1] == "remix-backtest research client"
    Sec13F(tmp_path / "d", transport=sec_transport([], agents), figi_transport=figi_transport([]), pause=0, contact="ops@example.com", app="ExampleSite").filings(CIK)
    assert agents[-1] == "ExampleSite ops@example.com"  # a site that runs the engine names itself


def test_a_filing_counts_from_the_first_close_after_it_became_public():
    assert visible_day("2024-02-14T20:30:00.000Z") == pd.Timestamp("2024-02-14")  # 15:30 in New York
    assert visible_day("2024-05-15T21:30:00.000Z") == pd.Timestamp("2024-05-16")  # 17:30: after the close
    assert visible_day("2024-11-15T21:05:00.000Z") == pd.Timestamp("2024-11-16")  # 16:05 in winter time
    assert visible_day("2024-11-15T20:55:00.000Z") == pd.Timestamp("2024-11-15")


def test_the_information_table_and_amendments_are_read():
    rows = parse_info_table(TABLES["0000000042-24-000002"])
    assert [(r["cusip"], r["kind"], r["put_call"]) for r in rows] == [("037833100", "SH", None), ("191216100", "SH", None), ("037833100", "SH", "PUT"),
                                                                     ("000000AA1", "PRN", None), ("G0000X104", "SH", None)]
    assert amendment_type(primary("RESTATEMENT")) == "RESTATEMENT" and amendment_type(primary()) is None


def test_history_is_what_was_public_and_in_what_proportions(tmp_path):
    s, calls, asked = make(tmp_path)
    h = s.history(CIK, "2024-03-01", "2024-12-31")
    assert [e["visible"] for e in h] == ["2024-02-14", "2024-05-16", "2024-05-20", "2024-08-14", "2024-08-20"]  # the one in force at the start, then each
    assert h[0]["weights"] == {"AAPL": 0.6, "KO": 0.4}
    second = h[1]  # the put, the bond and the code with no US ticker are left out; the foreign holding's share is reported
    assert second["weights"] == pytest.approx({"AAPL": 500 / 800, "KO": 300 / 800}) and second["skipped_options"] == 1 and second["unmapped"] == pytest.approx(200 / 1000)
    assert h[2]["weights"] == pytest.approx({"AAPL": 0.5, "KO": 0.3, "CVX": 0.2})  # NEW HOLDINGS adds to the quarter, from its own day
    assert h[3]["weights"] == {"AAPL": 1.0} and h[4]["weights"] == pytest.approx({"KO": 0.75, "AXP": 0.25})  # RESTATEMENT replaces it
    assert s.history(CIK, "2024-06-01", "2024-08-15")[-1]["visible"] == "2024-08-14"  # nothing after the window's end
    # everything is kept: asking again calls neither the archive nor the ticker service
    n_calls, n_asked = len(calls), len(asked)
    s2 = Sec13F(tmp_path, transport=sec_transport(calls), figi_transport=figi_transport(asked), pause=0)
    assert s2.history(CIK, "2024-03-01", "2024-12-31") == h and len(calls) == n_calls and len(asked) == n_asked
    assert s2.name(CIK) == "TEST CAPITAL"


def test_a_failed_ticker_lookup_is_asked_again_not_kept_as_a_miss(tmp_path):
    s, _, asked = make(tmp_path, fail_first=True)
    first = s.history(CIK, "2024-03-01", "2024-04-01")
    assert first[0]["weights"] == {} and first[0]["unmapped"] == 1.0  # the lookup failed: nothing known yet
    known = json.loads((tmp_path / "cusip_tickers.json").read_text()) if (tmp_path / "cusip_tickers.json").exists() else {}
    assert all(v is not None for v in known.values())  # and nothing stored as "no ticker"
    assert s.history(CIK, "2024-03-01", "2024-04-01")[0]["weights"] == {"AAPL": 0.6, "KO": 0.4}  # the next time asks again


def copy_strategy(rebalance="on_change", top=0):
    return Strategy.model_validate({
        "schema_version": "0.1", "id": "copy_test", "name": "Copy test", "version": 1, "author": "t",
        "lineage": {"parent_id": None, "parent_version": None}, "description": "Copies a made-up investor's filings.",
        "nodes": [{"id": "h", "op": "source.expert_holdings", "params": {"cik": "0001067983", "top": top}},
                  {"id": "x", "op": "execution.rebalance", "params": {"rebalance": rebalance, "fill": "next_open"}}],
        "edges": [{"source": "h", "target": "x", "input": "weights"}]})


def test_a_copy_trades_only_when_a_new_filing_becomes_public():
    s = copy_strategy()
    assert validate_graph(s) == []
    p = SyntheticProvider()
    r = run_backtest(s, p, BacktestParams(start="2024-01-01", end="2025-10-31", benchmark="SPY"))
    filings = p.expert_holdings("0001067983", "2024-01-01", "2025-10-31")  # the one in force at the start, then each new one
    public = [pd.Timestamp(f["visible"]) for f in filings if pd.Timestamp(f["visible"]) >= pd.Timestamp("2024-01-01")]
    dates = pd.DatetimeIndex(sorted({e["date"] for e in r["equity"]}))
    # decided at the first close on or after each filing became public, bought at the next open; and on the first day
    expected = {str(dates[min(int(dates.searchsorted(d)) + 1, len(dates) - 1)].date()) for d in public} | {str(dates[1].date())}
    assert {t["date"] for t in r["trades"]} <= expected and len({t["date"] for t in r["trades"]}) >= 6
    # every position after a filing is in that filing's proportions
    first_buys = [t for t in r["trades"] if t["date"] == str(dates[1].date())]
    assert {t["ticker"] for t in first_buys} == set(filings[0]["weights"])
    # a monthly rebalance of the same weights trades more often: on_change is what keeps it a copy
    monthly = run_backtest(copy_strategy("monthly"), p, BacktestParams(start="2024-01-01", end="2025-10-31", benchmark="SPY"))
    assert len({t["date"] for t in monthly["trades"]}) > len({t["date"] for t in r["trades"]})


def test_top_keeps_the_largest_positions_reweighted():
    p = SyntheticProvider()
    r = run_backtest(copy_strategy(top=2), p, BacktestParams(start="2024-01-01", end="2024-03-31", benchmark="SPY"))
    first = p.expert_holdings("0001067983", "2024-01-01", "2024-03-31")[0]["weights"]  # the filing in force on the first day
    biggest = {t for t, _ in sorted(first.items(), key=lambda kv: -kv[1])[:2]}
    assert {t["ticker"] for t in r["trades"] if t["side"] == "buy"} <= biggest | {t["ticker"] for t in r["trades"][2:]}
    assert {t["ticker"] for t in r["trades"][:2]} == biggest


def test_a_holding_that_stops_trading_keeps_its_last_price_and_one_with_no_history_is_left_out():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")

    def frame(ix):
        return {f: pd.DataFrame({"X": np.linspace(10, 20, len(ix))}, index=ix) for f in FIELDS}

    class P:
        def get_bars(self, tickers, start, end):
            (t,) = tickers
            if t == "GONE":
                raise KeyError("no daily bars for GONE")
            ix = idx if t != "TAKEN" else idx[:20]
            fr = frame(ix)
            return Bars(**{f: fr[f].rename(columns={"X": t}) for f in FIELDS})

    bars, missing, notes = load_bars_tolerant(P(), ["AAPL", "TAKEN", "GONE"], "2024-01-01", "2024-03-29", "SPY")
    assert missing == ["GONE"] and list(bars.close.columns) == ["SPY", "AAPL", "TAKEN"] and len(bars.dates) == len(idx)
    assert bars.close["TAKEN"].iloc[-1] == bars.close["TAKEN"].iloc[19]  # held at its last price after it stopped
    assert any(n.startswith("EXPERT_NO_PRICES: no price history for GONE") for n in notes) and any(n.startswith("EXPERT_ENDED: TAKEN") for n in notes)


def test_the_operator_describes_itself_in_plain_words():
    from remix_backtest.operators import REGISTRY

    words = REGISTRY.get("source.expert_holdings").describe({"cik": "1067983", "top": 0})
    assert words.startswith("holds what Berkshire Hathaway reported holding in its latest quarterly filing to the SEC")
    assert "its 10 largest positions" in REGISTRY.get("source.expert_holdings").describe({"cik": "0001647251", "top": 10})
    assert "only on the days they change" in REGISTRY.get("execution.rebalance").describe({"rebalance": "on_change", "fill": "next_open"})


def test_a_ticker_is_held_only_when_the_price_source_confirms_the_same_company(tmp_path):
    """Nov 18, 2026: DFS (Discover, taken over) resolved on a price feed to DFS Furniture in London, WBD to Webuild in Milan, X (US
    Steel) to TMX Group in Toronto. A copy priced that way would be silently wrong."""
    from remix_backtest.data.sec13f import same_company

    assert same_company("GE AEROSPACE", "GE Aerospace") and same_company("COCA-COLA CO/THE", "Coca-Cola Co") and same_company("MOODY'S CORP", "Moody's Corporation")
    assert not same_company("DISCOVER FINANCIAL SERVICES", "DFS Furniture PLC") and not same_company("UNITED STATES STEEL CORP", "TMX Group Ltd")
    s, _, _ = make(tmp_path)
    asked = []
    h = s.history(CIK, "2024-03-01", "2024-04-01", confirm=lambda t, name: asked.append((t, name)) or t != "KO")
    assert h[0]["weights"] == {"AAPL": 1.0} and h[0]["unmapped"] == pytest.approx(0.4)  # KO refused: left out and counted as unmapped
    assert ("AAPL", "") in asked or any(t == "AAPL" for t, _ in asked)


def test_a_filing_the_record_learns_of_a_day_late_is_traded_a_day_late_not_skipped():
    """Decision 117. A paper record adds each day once and never redoes it. If the list of filings was fetched before a
    filing was accepted, the evening that should have acted on it does not see it; the next evening does. The copy must
    then trade, one day late, even though by then the weights did not change between those two days."""
    import json as _json

    from remix_backtest.backtest.receipts import ReceiptStore
    from remix_backtest.testing import Steady

    class LateList(Steady):
        hide_after = None  # a filing that became public after this day is not in the list yet

        def expert_holdings(self, cik, start, end):
            out = super().expert_holdings(cik, start, end)
            return [f for f in out if self.hide_after is None or pd.Timestamp(f["visible"]) <= pd.Timestamp(self.hide_after)] or out[:1]

    s, p = copy_strategy(), LateList()
    params = lambda end: BacktestParams("2024-01-02", end, 10_000, "SPY")  # noqa: E731
    whole = run_backtest(s, p, params("2024-06-28"), receipts=ReceiptStore())
    filings = p.expert_holdings("0001067983", "2024-01-02", "2024-06-28")
    late = pd.Timestamp(filings[1]["visible"])  # the first filing that becomes public inside the window
    days = pd.DatetimeIndex([pd.Timestamp(e["date"]) for e in whole["equity"]])
    on = days[days.searchsorted(late)]  # the evening that should act on it
    nxt = days[days.get_loc(on) + 1]
    state, after = None, None
    trades = []
    for end in [d for d in days if d >= days[1]]:
        p.hide_after = on - pd.Timedelta(days=1) if end == on else None  # on that one evening the list is stale
        add = run_backtest(s, p, params(str(end.date())), receipts=ReceiptStore(),
                           carry={"state": _json.loads(_json.dumps(state)) if state else None, "after": after})
        trades += add["trades"]
        state, after = add["state"], str(end.date())
    acted = sorted({t["date"] for t in trades})
    whole_days = sorted({t["date"] for t in whole["trades"]})
    on_time = str(days[days.get_loc(on) + 1].date())  # the open after the evening it became public
    one_late = str(days[days.get_loc(nxt) + 1].date())
    assert on_time in whole_days and on_time not in acted  # the stale evening could not act
    assert one_late in acted  # but the next one did: a day late, not a quarter late
    assert {t["ticker"] for t in trades if t["date"] == one_late and t["side"] == "buy"} <= set(filings[1]["weights"])


def test_a_record_saved_before_the_target_was_kept_does_not_trade_again():
    from remix_backtest.backtest.receipts import ReceiptStore
    from remix_backtest.testing import Steady

    s, p = copy_strategy(), Steady()
    first = run_backtest(s, p, BacktestParams("2024-01-02", "2024-01-10", 10_000, "SPY"), receipts=ReceiptStore(), carry={"state": None, "after": None})
    old_state = {**first["state"], "pending": {k: v for k, v in first["state"]["pending"].items() if k != "target"}}  # as saved before targets were stored
    nxt = run_backtest(s, p, BacktestParams("2024-01-02", "2024-01-31", 10_000, "SPY"), receipts=ReceiptStore(), carry={"state": old_state, "after": "2024-01-10"})
    assert nxt["trades"] == [] and "target" in nxt["state"]["pending"]  # no filing in between: nothing to do, and the target is kept from now on


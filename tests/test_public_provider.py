"""AlpacaProvider: the engine on real prices from public sources. No network: every call goes to a mock transport."""

import httpx
import pandas as pd
import pytest

from remix_backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.alpaca import AlpacaClient
from remix_backtest.data.fred import FredClient
from remix_backtest.data.provider import MACRO_CATALOG, get_provider, register_provider
from remix_backtest.data.public import AlpacaProvider

DAYS = pd.bdate_range("2026-01-02", "2026-11-30")


class FakeAlpaca:
    """Answers the three endpoints the provider uses, and remembers what it was asked."""

    def __init__(self, dividends=None):
        self.calls: list[dict] = []
        self.dividends = dividends or []

    def handler(self, request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        self.calls.append({"path": request.url.path, **q})
        if request.url.path == "/v2/stocks/bars":
            bars = {}
            for i, sym in enumerate(q["symbols"].split(",")):
                if sym == "NOPE":
                    continue
                last = pd.Timestamp(q["end"]).tz_convert("America/New_York").normalize().tz_localize(None)
                days = [d for d in DAYS if pd.Timestamp(q["start"]) <= d <= last]
                # stamped at New York midnight in UTC, as Alpaca stamps a daily bar
                bars[sym] = [{"t": pd.Timestamp(d, tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                              "o": 100.0 + i + n * 0.1, "h": 101.0 + i + n * 0.1, "l": 99.0 + i + n * 0.1, "c": 100.5 + i + n * 0.1, "v": 1000.0}
                             for n, d in enumerate(days)]
            return httpx.Response(200, json={"bars": bars, "next_page_token": None})
        if request.url.path == "/v1beta3/crypto/us/bars":
            days = pd.date_range(q["start"], q["end"])
            return httpx.Response(200, json={"bars": {s: [{"t": d.strftime("%Y-%m-%dT00:00:00Z"), "o": 50.0, "h": 51.0, "l": 49.0, "c": 50.5, "v": 1.0} for d in days]
                                                      for s in q["symbols"].split(",")}, "next_page_token": None})
        if request.url.path == "/v1/corporate-actions":
            return httpx.Response(200, json={"corporate_actions": {"cash_dividends": self.dividends}, "next_page_token": None})
        return httpx.Response(404, text="unexpected")


def make(tmp_path, now="2026-12-01 10:00", fake=None, fred=None):
    fake = fake or FakeAlpaca()
    p = AlpacaProvider(client=AlpacaClient("key", "secret", transport=httpx.MockTransport(fake.handler)), cache=tmp_path, fred=fred)
    p.now = lambda: pd.Timestamp(now, tz="America/New_York")
    return p, fake


def test_only_finished_days_are_served(tmp_path):
    """During a session the day's bar is a price, not a close: it is not asked for, and the request stops short of the
    last minutes, which the free plan refuses."""
    p, fake = make(tmp_path, now="2026-12-01 10:00")
    assert p.last_session() == "2026-11-30"
    b = p.get_bars(["SPY"], "2026-11-02", "2026-12-31")
    assert str(b.dates[-1].date()) == "2026-11-30"
    assert fake.calls[-1]["end"] == "2026-12-01T05:00:00Z"  # the start of Dec 1 in New York: every bar of Nov 30, none of Dec 1
    after, fake2 = make(tmp_path, now="2026-12-01 17:00")
    assert after.last_session() == "2026-12-01"
    after.get_bars(["SPY"], "2026-11-02", "2026-12-31")
    assert fake2.calls[-1]["end"] == "2026-12-01T21:40:00Z"  # 20 minutes before now (17:00 New York is 22:00 UTC)


def test_a_ticker_is_fetched_once_and_a_backtest_runs_on_it(tmp_path, tech_dip):
    p, fake = make(tmp_path)
    receipt = run_backtest(tech_dip, p, BacktestParams("2026-03-02", "2026-11-27", 10_000, "SPY"), receipts=ReceiptStore())
    assert receipt["equity"][-1]["date"] == "2026-11-27" and receipt["summary"]["total_return"] is not None
    asked = [s for c in fake.calls if c["path"] == "/v2/stocks/bars" for s in c["symbols"].split(",")]
    assert len(asked) == len(set(asked)), "each ticker's history is fetched once per run"


def test_what_the_sources_do_not_have_is_refused_in_words(tmp_path):
    p, _ = make(tmp_path)
    with pytest.raises(KeyError, match="stocks, funds and coins only"):
        p.get_bars(["index:SPX"], "2026-03-02", "2026-11-27")
    with pytest.raises(KeyError, match="no daily bars for NOPE"):
        p.get_bars(["NOPE"], "2026-03-02", "2026-11-27")
    with pytest.raises(KeyError, match="no public source"):
        p.get_macro("inflation", "2026-01-01", "2026-11-27")
    with pytest.raises(KeyError, match="not available"):
        p.get_events("earnings", ["SPY"], "2026-01-01", "2026-11-27")
    with pytest.raises(KeyError, match="not available"):
        p.get_fundamentals("roe", ["SPY"], "2026-01-01", "2026-11-27")


def test_stocks_next_to_a_coin_keep_only_the_days_both_traded(tmp_path):
    p, _ = make(tmp_path)
    b = p.get_bars(["SPY", "crypto:BTC"], "2026-11-02", "2026-11-30")
    assert all(d.weekday() < 5 for d in b.dates) and len(b.dates) == len(pd.bdate_range("2026-11-02", "2026-11-30"))
    assert str(p.get_bars(["crypto:BTC"], "2026-11-02", "2026-12-31").dates[-1].date()) == "2026-11-30"  # yesterday on UTC time: today's coin bar is not finished


def test_dividends_are_paid_and_read_as_events(tmp_path):
    fake = FakeAlpaca(dividends=[{"symbol": "SPY", "ex_date": "2026-06-19", "rate": 1.5, "special": False}, {"symbol": "SPY", "ex_date": "2026-09-18", "rate": 1.6, "special": False}])
    p, _ = make(tmp_path, fake=fake)
    paid = p.get_dividends(["SPY", "QQQ", "crypto:BTC"], "2026-06-01", "2026-06-30")
    assert list(paid) == ["SPY"] and float(paid["SPY"]["amount"].iloc[0]) == 1.5
    ev = p.get_events("dividend", ["SPY", "QQQ"], "2026-01-01", "2026-11-27")
    assert [str(d.date()) for d in ev["SPY"]["date"]] == ["2026-06-19", "2026-09-18"] and ev["QQQ"].empty
    assert len([c for c in fake.calls if c["path"] == "/v1/corporate-actions"]) == 1, "dividend records are fetched once per run"


def test_fred_series_come_from_fred(tmp_path):
    def fred(request: httpx.Request) -> httpx.Response:
        assert request.url.params["id"] == MACRO_CATALOG["treasury_10y"]["id"]
        return httpx.Response(200, text="observation_date,DGS10\n2026-11-24,4.10\n2026-11-25,4.12\n2026-11-26,.\n2026-11-27,4.08\n")
    p, _ = make(tmp_path, fred=FredClient(tmp_path / "fred", transport=httpx.MockTransport(fred), api_key=""))
    df = p.get_macro("treasury_10y", "2026-11-01", "2026-11-27")
    assert list(df["value"]) == [4.10, 4.12, 4.08]


def test_the_standard_period_is_five_years_or_what_the_history_holds(tmp_path):
    p, _ = make(tmp_path)
    assert p.default_window() == ("2026-01-02", "2026-11-30")  # this fake's history starts in 2026


def test_another_source_is_plugged_in_by_name(monkeypatch, provider):
    register_provider("my-feed", lambda: provider)
    monkeypatch.setenv("REMIX_DATA_PROVIDER", "my-feed")
    assert get_provider() is provider
    monkeypatch.setenv("REMIX_DATA_PROVIDER", "nowhere")
    with pytest.raises(RuntimeError, match="Known: synthetic, alpaca, my-feed"):
        get_provider()

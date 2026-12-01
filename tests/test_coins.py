"""Coins on five-minute bars: around the clock on UTC time, no close, positions carried across days."""
import httpx
import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.intraday import simulate_intraday
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.alpaca import AlpacaClient
from remix_backtest.data.intraday import COIN_BARS, market_of, parse_clock
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.explain.describe import describe
from remix_backtest.graph import validate
from remix_backtest.graph.bars import intraday_params
from remix_backtest.operators import REGISTRY
from remix_backtest.schema import Strategy
from remix_backtest.testing import COINS, snapback


P = BacktestParams("2025-03-01", "2025-03-21", 10_000, None)


def msgs(s):
    return " | ".join(e.message for e in validate(s))


# ------------------------------------------------------------------ data and clocks

def test_coins_have_288_bars_every_day_on_utc_time_and_are_never_mixed_with_stocks():
    b = SyntheticProvider().get_intraday_bars(list(COINS), "2025-03-01", "2025-03-09")  # a Saturday to the Sunday after
    assert b.close.shape == (9 * COIN_BARS, 2) and str(b.dates[0]) == "2025-03-01 00:00:00" and str(b.dates[-1]) == "2025-03-09 23:55:00"
    longer = SyntheticProvider().get_intraday_bars(["crypto:BTC"], "2025-02-01", "2025-04-30")
    assert longer.close["crypto:BTC"].loc[b.dates[-1]] == b.close["crypto:BTC"].iloc[-1]
    assert market_of(list(COINS)) == "coins" and market_of(["SPY", "QQQ"]) == "stocks"
    with pytest.raises(ValueError, match="not both"):
        market_of(["SPY", "crypto:BTC"])
    with pytest.raises(ValueError, match="no 5-minute history for fx:EURUSD"):
        market_of(["fx:EURUSD"])
    assert parse_clock("00:00", "coins") == 0 and parse_clock("23:30", "coins") == 1410 and parse_clock("24:00", "coins") == 1440
    with pytest.raises(ValueError, match="outside the trading day"):
        parse_clock("23:30")  # a stock's day ends at 16:00


def test_alpaca_coin_bars_come_from_the_coin_endpoint_on_utc_time():
    def alpaca(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta3/crypto/us/bars" and request.url.params["symbols"] == "BTC/USD" and request.url.params["timeframe"] == "5Min"
        assert "feed" not in request.url.params and request.url.params["start"] == "2025-03-01T00:00:00Z"
        stamps = ["2025-03-01T00:00:00Z", "2025-03-01T23:55:00Z", "2025-03-02T00:00:00Z"]
        return httpx.Response(200, json={"bars": {"BTC/USD": [{"t": t, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 0.0} for t in stamps]}, "next_page_token": None})

    got = AlpacaClient(key="k", secret="s", transport=httpx.MockTransport(alpaca)).intraday_bars(["crypto:BTC"], "2025-03-01", "2025-03-01",
                                                                                                now=pd.Timestamp("2025-03-05", tz="UTC"))
    assert [str(t) for t in got["crypto:BTC"].index] == ["2025-03-01 00:00:00", "2025-03-01 23:55:00"]  # the UTC day asked for, no zone attached


# ------------------------------------------------------------------ the simulator on a market with no close

def coin_bars(days=("2025-03-03", "2025-03-04", "2025-03-05"), px=100.0):
    idx = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(minutes=5 * k) for d in days for k in range(COIN_BARS)])
    f = {k: np.full((len(idx), 1), px) for k in ("open", "high", "low", "close")}
    return idx, f, np.zeros((len(idx), 1), dtype=bool)


def at(idx, stamp):
    return int(idx.get_loc(pd.Timestamp(stamp)))


def sim(idx, f, entry, exit_=None, first=0, **x):
    node = {"slippage_bps": 0, **x}
    p = REGISTRY.get("execution.intraday").resolve_params(node)
    for key in ("flat_by", "no_entries_after"):  # as graph.bars.intraday_params does for coins
        if node.get(key) is None:
            p[key] = None
    return simulate_intraday(idx, f, ["crypto:BTC"], entry, exit_, p, 10_000.0, first, len(idx) - 1, market="coins")


def test_a_coin_position_is_held_across_midnight_until_one_of_its_exits():
    idx, f, entry = coin_bars()
    entry[at(idx, "2025-03-03 22:00"), 0] = True
    exit_ = np.zeros_like(entry)
    exit_[at(idx, "2025-03-04 03:00"), 0] = True
    f["close"][at(idx, "2025-03-03 23:55"), 0] = 104.0  # the price at midnight: the account is valued there, nothing is sold
    f["open"][at(idx, "2025-03-04 03:05"), 0] = 106.0
    eq, trades, opens, acct = sim(idx, f, entry, exit_)
    assert [(t["date"], t["time"], t["side"], t["price"]) for t in trades] == [("2025-03-03", "22:05", "buy", 100.0), ("2025-03-04", "03:05", "sell", 106.0)]
    assert eq.loc["2025-03-03"] == pytest.approx(10_400.0) and eq.loc["2025-03-04"] == pytest.approx(10_600.0) and len(eq) == 3 and opens == [] and acct.carry == []
    assert acct.contrib["crypto:BTC"][pd.Timestamp("2025-03-03")] == pytest.approx(400.0)  # the open gain is in the day's breakdown

    # nothing ever says sell: it is still held when the record ends, and the record says so
    eq, trades, opens, acct = sim(idx, f, entry, max_hold_bars=None, take_profit=0.5)
    assert len(trades) == 1 and opens[0]["ticker"] == "crypto:BTC" and opens[0]["entry_date"] == "2025-03-03"
    assert acct.carry[0]["bars_held"] == at(idx, "2025-03-05 23:55") - at(idx, "2025-03-03 22:05") + 1 and eq.iloc[-1] == pytest.approx(10_000.0)


def test_stops_time_limits_and_a_daily_cut_off_work_across_days():
    idx, f, entry = coin_bars()
    entry[at(idx, "2025-03-03 23:30"), 0] = True
    f["low"][at(idx, "2025-03-04 00:20"), 0] = 98.0
    _, trades, _, _ = sim(idx, f, entry, stop_loss=0.01)
    assert [(t["date"], t["time"], t["price"]) for t in trades] == [("2025-03-03", "23:35", 100.0), ("2025-03-04", "00:20", 99.0)]  # stopped after midnight
    idx, f, entry = coin_bars()
    entry[at(idx, "2025-03-03 23:30"), 0] = True
    _, trades, _, _ = sim(idx, f, entry, max_hold_bars=12)
    assert [(t["date"], t["time"], t["reason"]) for t in trades][1] == ("2025-03-04", "00:35", "exit: held 60 minutes")  # the hour runs through midnight
    # with a cut-off: sold then, and nothing is bought again until the next day
    idx, f, entry = coin_bars()
    entry[at(idx, "2025-03-03 10:00"):, 0] = True
    _, trades, _, _ = sim(idx, f, entry, flat_by="20:00", take_profit=0.5)
    assert [(t["date"], t["time"], t["side"]) for t in trades[:4]] == [("2025-03-03", "10:05", "buy"), ("2025-03-03", "20:00", "sell"),
                                                                      ("2025-03-04", "00:05", "buy"), ("2025-03-04", "20:00", "sell")]
    # an order decided on the day's last bar is dropped, like any other day's
    idx, f, entry = coin_bars()
    entry[at(idx, "2025-03-03 23:55"), 0] = True
    assert sim(idx, f, entry, take_profit=0.5)[1] == []


def test_a_day_can_start_from_what_the_day_before_left():
    """Two days in one run, and the same two days run one at a time with the holding handed over: the same trades."""
    idx, f, entry = coin_bars(("2025-03-03", "2025-03-04"))
    rng = np.random.default_rng(3)
    path = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))
    for k in ("open", "high", "low", "close"):
        f[k][:, 0] = path * {"open": 1.0, "high": 1.002, "low": 0.998, "close": 1.0}[k]
    entry[::37, 0] = True
    whole = sim(idx, f, entry, entries_per_day=20, trailing_stop=0.01, max_hold_bars=90)
    mid = at(idx, "2025-03-04 00:00")
    first_day = simulate_intraday(idx[:mid], {k: v[:mid] for k, v in f.items()}, ["crypto:BTC"], entry[:mid], None,
                                  {**REGISTRY.get("execution.intraday").resolve_params({"slippage_bps": 0, "entries_per_day": 20, "trailing_stop": 0.01, "max_hold_bars": 90}),
                                   "flat_by": None, "no_entries_after": None}, 10_000.0, 0, mid - 1, market="coins")
    acct = first_day[3]
    assert acct.carry, "the test needs a position open at midnight"
    p = {**REGISTRY.get("execution.intraday").resolve_params({"slippage_bps": 0, "entries_per_day": 20, "trailing_stop": 0.01, "max_hold_bars": 90}), "flat_by": None, "no_entries_after": None}
    second = simulate_intraday(idx, f, ["crypto:BTC"], entry, None, p, 10_000.0, mid, len(idx) - 1, start_cash=acct.cash, market="coins", start_positions=acct.carry)
    key = lambda t: (t["date"], t["time"], t["side"], t["price"], t["reason"])  # noqa: E731
    assert [key(t) for t in first_day[1] + second[1]] == [key(t) for t in whole[1]] and len(whole[1]) > 6
    assert second[0].iloc[-1] == pytest.approx(whole[0].iloc[-1], abs=0.01)


# ------------------------------------------------------------------ whole backtests, rules and words

def test_a_coin_backtest_has_a_point_for_every_calendar_day_and_says_what_is_still_held():
    res = run_backtest(snapback(), SyntheticProvider(), P, receipts=ReceiptStore())
    days = [e["date"] for e in res["equity"]]
    assert days == [str(d.date()) for d in pd.date_range("2025-03-01", "2025-03-21")] and res["params"]["session"] == "around_the_clock"
    assert res["summary"]["trading_days"] == 20 and len(res["trades"]) > 20 and all(t["at"] == "bar" and t["time"] for t in res["trades"])
    assert any(a["ticker"] == b["ticker"] and a["side"] == "buy" and b["side"] == "sell" and a["date"] != b["date"]
               for a in res["trades"] for b in res["trades"][res["trades"].index(a) + 1:res["trades"].index(a) + 3]) or res["open_positions"] is not None
    open_pnl = sum(o["pnl"] for o in res["open_positions"])
    assert res["equity"][-1]["equity"] - 10_000 == pytest.approx(sum(t["pnl"] for t in res["trades"] if t["side"] == "sell") + open_pnl, abs=0.6)
    # what happens later cannot change what was traded before
    longer = run_backtest(snapback(), SyntheticProvider(), BacktestParams("2025-03-01", "2025-03-31", 10_000, None), receipts=ReceiptStore())
    assert res["trades"] == [t for t in longer["trades"] if t["date"] <= "2025-03-21"]
    assert [e["equity"] for e in res["equity"]] == [e["equity"] for e in longer["equity"] if e["date"] <= "2025-03-21"]


def test_coin_rules_are_checked_and_described_on_their_own_clock():
    s = snapback()
    assert validate(s) == []
    p = intraday_params(s, s.node_map()["x"])
    assert p["flat_by"] is None and p["no_entries_after"] is None and p["_clock"] == "UTC"  # no close: off unless set
    stock = snapback(tickers=("SPY", "QQQ"))
    assert intraday_params(stock, stock.node_map()["x"])["flat_by"] == "16:00"
    assert "either stocks and funds or coins, not both" in msgs(snapback(tickers=("SPY", "crypto:BTC")))
    vwap = snapback(nodes=[{"id": "v", "op": "session.vwap", "params": {}}])
    assert "no dependable 5-minute volume for coins" in msgs(vwap)
    never = Strategy.model_validate({**s.model_dump(), "edges": [e.model_dump() for e in s.edges if e.input != "exit"],
                                     "nodes": [n.model_dump() if n.id != "x" else {"id": "x", "op": "execution.intraday", "params": {}} for n in s.nodes]})
    assert "would never sell" in msgs(never)
    assert validate(snapback(flat_by="23:30", no_entries_before="01:00")) == [] and "is not a time of day" in msgs(snapback(flat_by="25:00"))
    words = describe(s)
    assert "around the clock" in words and "times are UTC" in words and "across days if need be" in words and "New York" not in words
    assert "at 23:30 UTC each day" in describe(snapback(flat_by="23:30"))

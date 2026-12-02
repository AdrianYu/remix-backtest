"""Behaviours that came with the simulation core, checked through whole backtests: an index is never bought, a data
source that fails to give dividends is reported, every receipt says how it was made and what the price penalty took,
and a five-minute holding with no closing price on the day's last bar is sold at the last price seen for it, an open included."""
import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import DIVIDENDS_UNAVAILABLE, ENGINE_REV, collect_tickers
from remix_backtest.backtest.intraday import INTRADAY_REV, simulate_intraday
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.intraday import SESSION_BARS
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate
from remix_backtest.operators import REGISTRY
from remix_backtest.schema import Strategy
from remix_backtest.testing import CASES, Steady, breakout

P = BacktestParams("2024-01-01", "2024-06-28", 10_000.0, "SPY")


def daily(s, provider, params=P, **more):
    assert validate(s) == [], [e.message for e in validate(s)]
    return run_backtest(s, provider, params, receipts=ReceiptStore(), iterations=1, **more)


# ------------------------------------------------------------------ an index is never bought

class WithIndex(Steady):
    """Serves `index:SPX` as a made-up series, so a rule can see a price for it and try to buy it."""

    def get_bars(self, tickers, start, end):
        b = super().get_bars([("SPXSERIES" if t == "index:SPX" else t) for t in tickers], start, end)
        rename = {"SPXSERIES": "index:SPX"}
        return type(b)(**{f: getattr(b, f).rename(columns=rename) for f in ("open", "high", "low", "close", "volume")})


def equal_weights(tickers, execution="execution.rebalance", params=None):
    params = params or {"rebalance": "monthly", "fill": "same_close"}
    return Strategy.model_validate({
        "id": "ix", "name": "ix", "version": 1, "author": "demo", "lineage": {}, "description": "t",
        "nodes": [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
                  {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
                  {"id": "x", "op": execution, "params": params}],
        "edges": [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}]})


@pytest.mark.parametrize("execution, params", [
    ("execution.rebalance", {"rebalance": "monthly", "fill": "same_close"}),
    ("execution.rebalance", {"rebalance": "weekly", "fill": "next_open"}),
    ("execution.accumulate", {"amount": 300, "every": "monthly", "fill": "same_close"}),
])
def test_an_index_in_the_universe_is_never_bought_and_the_receipt_says_why(execution, params):
    r = daily(equal_weights(["XLK", "index:SPX"], execution, params), WithIndex())
    assert any(t["ticker"] == "XLK" and t["side"] == "buy" for t in r["trades"])  # the rest is traded as usual
    assert not any(t["ticker"] == "index:SPX" for t in r["trades"])
    assert not any(o["ticker"] == "index:SPX" for o in r["open_positions"])
    notes = [w for w in r["warnings"] if w.startswith("NOT_TRADABLE:")]
    assert len(notes) == 1 and "index:SPX" in notes[0] and "an index is a published number" in notes[0]
    assert r["instruments"]["index:SPX"]["tradable"] is False and r["instruments"]["index:SPX"]["kind"] == "index"
    assert r["instruments"]["XLK"]["tradable"] is True


def test_a_carried_record_also_says_an_index_was_never_bought():
    out = daily(equal_weights(["XLK", "index:SPX"]), WithIndex(), carry={"state": None, "after": None})
    assert not any(t["ticker"] == "index:SPX" for t in out["trades"])
    assert any(w.startswith("NOT_TRADABLE: index:SPX") for w in out["warnings"])


# ------------------------------------------------------------------ dividends a source could not give

class Refuses(Steady):
    def get_dividends(self, tickers, start, end):
        raise RuntimeError("the source is down")


class Pays(Steady):
    """A quarterly dividend on every ticker asked for."""

    def get_dividends(self, tickers, start, end):
        days = pd.date_range("2023-01-15", end, freq="91D")
        return {t: pd.DataFrame({"date": days, "amount": 0.25}) for t in tickers}


STRATEGY = CASES["weekly rebalance at the close"]


def test_a_source_that_fails_to_give_dividends_is_reported_as_unavailable():
    r = daily(STRATEGY, Refuses())
    assert r["params"]["dividends"] == "unavailable"
    assert DIVIDENDS_UNAVAILABLE in r["warnings"] and DIVIDENDS_UNAVAILABLE.startswith("DIVIDENDS_UNAVAILABLE:")
    assert r["dividends"] == [] and r["summary"]["dividends_received"] == 0.0


def test_a_source_without_dividend_records_says_none_and_warns_nothing():
    r = daily(STRATEGY, Steady())
    assert not hasattr(Steady(), "get_dividends")
    assert r["params"]["dividends"] == "none"
    assert not any(w.startswith("DIVIDENDS_UNAVAILABLE") for w in r["warnings"])


def test_a_source_that_gives_dividends_says_paid_and_pays_them():
    r = daily(STRATEGY, Pays())
    assert r["params"]["dividends"] == "paid"
    assert r["dividends"] and r["summary"]["dividends_received"] > 0
    assert not any(w.startswith("DIVIDENDS_UNAVAILABLE") for w in r["warnings"])


def test_a_carried_record_says_when_dividends_were_unavailable():
    out = daily(STRATEGY, Refuses(), carry={"state": None, "after": None})
    assert out["dividends_status"] == "unavailable" and DIVIDENDS_UNAVAILABLE in out["warnings"]
    out = daily(STRATEGY, Pays(), carry={"state": None, "after": None})
    assert out["dividends_status"] == "paid" and DIVIDENDS_UNAVAILABLE not in out["warnings"]
    out = daily(STRATEGY, Steady(), carry={"state": None, "after": None})
    assert out["dividends_status"] == "none"


class RefusesInsideTheDay(SyntheticProvider):
    def get_dividends(self, tickers, start, end):
        raise RuntimeError("the source is down")


FIVE = BacktestParams("2025-03-03", "2025-03-14", 10_000.0, "SPY")


def test_a_five_minute_record_says_when_the_benchmark_s_dividends_were_unavailable():
    r = daily(breakout(), RefusesInsideTheDay(), FIVE)
    assert r["params"]["dividends"] == "unavailable" and DIVIDENDS_UNAVAILABLE in r["warnings"]


# ------------------------------------------------------------------ what every receipt says about itself

def penalty_from_trades(trades, bps):
    """A trade lists the price after the penalty: a buy at p x (1 + rate), a sell at p x (1 - rate). The penalty is
    the market price times the rate, so value x rate / (1 + rate) for a buy and value x rate / (1 - rate) for a sell."""
    rate = bps / 10_000.0
    return sum(t["value"] * rate / (1 + rate) if t["side"] == "buy" else t["value"] * rate / (1 - rate) for t in trades)


def slippage_of(s):
    node = next(n for n in s.nodes if n.op.startswith("execution."))
    return REGISTRY.get(node.op).resolve_params(node.params)["slippage_bps"]


def check_stamp(r, s, revision):
    from remix_backtest import __version__

    assert r["receipt_version"] == 2
    assert set(r["engine"]) == {"package", "version", "commit", "revision"}
    assert r["engine"]["package"] == "remix-backtest" and r["engine"]["version"] == __version__ and r["engine"]["revision"] == revision
    assert r["engine"]["commit"] is None or isinstance(r["engine"]["commit"], str)
    assert set(r["instruments"]) == set(collect_tickers(s))
    assert set(r["costs"]) == {"price_penalty"}
    assert r["trades"], "the case must trade for the penalty check to mean anything"
    # each listed value is rounded to the cent, so the recomputed sum may be off by a few cents over many trades
    assert r["costs"]["price_penalty"] == pytest.approx(penalty_from_trades(r["trades"], slippage_of(s)), abs=0.01 + 0.0001 * len(r["trades"]))


DAILY_CASES = [k for k in CASES if k != "a copy of an investor's filings"]


@pytest.mark.parametrize("case", DAILY_CASES)
def test_a_daily_receipt_says_how_it_was_made_and_what_the_penalty_took(case):
    s = CASES[case]
    r = daily(s, Steady())
    check_stamp(r, s, ENGINE_REV)


def test_a_daily_receipt_with_a_larger_penalty_lists_it_too():
    s = equal_weights(["XLK", "XLE"], params={"rebalance": "weekly", "fill": "next_open", "slippage_bps": 50})
    r = daily(s, Steady())
    check_stamp(r, s, ENGINE_REV)
    assert r["costs"]["price_penalty"] > 1.0


@pytest.mark.parametrize("s", [breakout(), breakout(take_profit=0.003, stop_loss=0.002, slippage_bps=12)], ids=["plain", "with exits"])
def test_a_five_minute_receipt_says_how_it_was_made_and_what_the_penalty_took(s):
    r = daily(s, SyntheticProvider(), FIVE)
    check_stamp(r, s, INTRADAY_REV)
    assert r["summary"]["price_penalty_paid"] == r["costs"]["price_penalty"]


# ------------------------------------------------------------------ a five-minute close that is missing on the day's last bar

def one_day(n_tickers=1):
    """One session of 78 five-minute bars, every price 100."""
    idx = pd.DatetimeIndex([pd.Timestamp("2025-03-03") + pd.Timedelta(minutes=570 + 5 * k) for k in range(SESSION_BARS)])
    f = {k: np.full((len(idx), n_tickers), 100.0) for k in ("open", "high", "low", "close")}
    return idx, f, np.zeros((len(idx), n_tickers), dtype=bool)


def simulate(idx, f, entry, tickers, **x):
    p = REGISTRY.get("execution.intraday").resolve_params({"slippage_bps": 0, **x})
    return simulate_intraday(idx, f, tickers, entry, None, p, 10_000.0, 0, len(idx) - 1)


def test_a_holding_without_a_close_on_the_last_bar_is_sold_at_that_bar_s_open_the_last_price_seen():
    idx, f, entry = one_day()
    entry[0, 0] = True                          # bought at the 09:35 open, at 100
    f["close"][76, 0] = 102.0                   # 15:50 closes at 102
    f["high"][76, 0] = 102.0
    for k in ("open", "high", "low"):
        f[k][77, 0] = 105.0                     # 15:55 opens at 105 ...
    f["close"][77, 0] = np.nan                  # ... and has no close: 105 is the last price seen
    _, trades, _, acct = simulate(idx, f, entry, ["AAA"])
    sell = [t for t in trades if t["side"] == "sell"]
    # 100 shares bought at 100 (10000 / 100); sold at 105: value 10500, profit (105 - 100) x 100 = 500
    assert sell == [{"date": "2025-03-03", "ticker": "AAA", "side": "sell", "qty": 100.0, "price": 105.0, "value": 10500.0,
                     "reason": "exit: end of day +5.0%", "at": "bar", "pnl": 500.0, "time": "16:00"}]
    assert acct.cash == pytest.approx(10_500.0) and acct.positions == {}


def test_a_holding_with_no_price_at_all_on_the_last_bar_is_sold_at_the_open_of_an_earlier_bar_without_a_close():
    idx, f, entry = one_day(2)
    entry[0, 0] = True                          # AAA bought at the 09:35 open, at 100
    entry[75, 1] = True                         # BBB decided at 15:45, bought at the 15:50 open
    f["close"][75, 0] = 101.0                   # 15:45: AAA closes at 101
    f["open"][76, 0] = 103.0                    # 15:50: AAA opens at 103 and has no close
    f["close"][76, 0] = np.nan
    for k in ("open", "high", "low", "close"):
        f[k][77, 0] = np.nan                    # 15:55: no price for AAA at all
    _, trades, _, acct = simulate(idx, f, entry, ["AAA", "BBB"], max_positions=2, no_entries_after="16:00")
    assert [t["ticker"] for t in trades if t["side"] == "buy"] == ["AAA", "BBB"]
    # BBB's slice at the 15:50 open: (cash 5000 + 50 x 103) / 2 = 5075, cut to the 5000 of cash: 50 shares at 100
    assert [t["qty"] for t in trades if t["ticker"] == "BBB" and t["side"] == "buy"] == [50.0]
    aaa = [t for t in trades if t["side"] == "sell" and t["ticker"] == "AAA"]
    # AAA: 10000 / 2 / 100 = 50 shares at 100; sold at 103, the last price seen: profit (103 - 100) x 50 = 150
    assert len(aaa) == 1 and aaa[0]["price"] == 103.0 and aaa[0]["pnl"] == 150.0 and aaa[0]["time"] == "16:00"
    assert acct.positions == {}

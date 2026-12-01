"""Strategies on five-minute bars: the data, the session operators, what a rule may and may not see,
and the simulator's conventions, each pinned to a hand-made bar."""
import httpx
import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.intraday import simulate_intraday
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.alpaca import AlpacaClient
from remix_backtest.data.intraday import SESSION_BARS, daily_from_intraday, early_closes, parse_clock, regular_hours, to_bars
from remix_backtest.data.provider import Bars
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.explain.describe import describe
from remix_backtest.graph import validate
from remix_backtest.graph.compile import evaluate
from remix_backtest.operators import REGISTRY, EvalContext
from remix_backtest.schema import Strategy
from remix_backtest.testing import breakout, intraday_strategy as strategy


P = BacktestParams("2025-03-03", "2025-06-30", 10_000, None)


SLIP = 0.0005


def run(s, p=P, provider=None):
    assert validate(s) == [], [e.message for e in validate(s)]
    return run_backtest(s, provider or SyntheticProvider(), p, receipts=ReceiptStore())


def out_of(node_id, s, start="2025-03-03", end="2025-03-14", bars=None):
    bars = bars or SyntheticProvider().get_intraday_bars(["SPY", "QQQ"], start, end)
    ctx = EvalContext(bars=bars.as_dict(), dates=bars.dates, tickers=["SPY", "QQQ"], bar="5m")
    return evaluate(s, ctx).outputs[node_id], bars


def only(op, params, extra=()):
    """A graph that is just one operator feeding an always-false entry, to read that operator's output."""
    return strategy([{"id": "n", "op": op, "params": params},
                     {"id": "never", "op": "signal.less_than", "params": {"threshold": -1e9}},
                     {"id": "x", "op": "execution.intraday", "params": {}}, *extra],
                    [{"source": "n", "target": "never", "input": "x"}, {"source": "never", "target": "x", "input": "entry"}])


# ------------------------------------------------------------------ data

def test_five_minute_bars_are_78_a_day_on_new_york_time_and_the_same_whatever_range_is_asked():
    b = SyntheticProvider().get_intraday_bars(["SPY", "QQQ"], "2025-03-03", "2025-03-14")
    assert b.close.shape == (10 * SESSION_BARS, 2) and str(b.dates[0]) == "2025-03-03 09:30:00" and str(b.dates[-1]) == "2025-03-14 15:55:00"
    wide = SyntheticProvider().get_intraday_bars(["SPY"], "2024-01-02", "2025-06-30")
    assert wide.close["SPY"].loc[b.dates[-1]] == b.close["SPY"].iloc[-1]  # a bar's price does not depend on the window fetched, at either end
    assert wide.volume["SPY"].loc[b.dates[5]] == b.volume["SPY"].iloc[5] and wide.high["SPY"].loc[b.dates[5]] == b.high["SPY"].iloc[5]
    assert (b.high >= b.low).all().all() and ((b.open <= b.high) & (b.open >= b.low) & (b.close <= b.high) & (b.close >= b.low)).all().all()
    d = daily_from_intraday(b.as_dict())
    day = b.close.loc["2025-03-05"]
    assert d["close"].loc["2025-03-05", "SPY"] == day["SPY"].iloc[-1] and d["high"].loc["2025-03-05", "SPY"] == b.high.loc["2025-03-05", "SPY"].max()


def test_a_quiet_ticker_gets_flat_bars_inside_a_day_and_nothing_carried_overnight():
    idx = pd.DatetimeIndex(["2025-03-03 09:30", "2025-03-03 09:35", "2025-03-03 09:40", "2025-03-04 09:30", "2025-03-04 09:35"])
    busy = pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}, index=idx)
    quiet = pd.DataFrame({"open": [20.0, 21.0], "high": [20.5, 21.5], "low": [19.5, 20.5], "close": [20.2, 21.2], "volume": [50.0, 60.0]}, index=idx[[0, 4]])
    b = to_bars({"BUSY": busy, "QUIET": quiet})
    q = b.close["QUIET"]
    assert list(q.iloc[:3]) == [20.2, 20.2, 20.2] and list(b.high["QUIET"].iloc[1:3]) == [20.2, 20.2] and list(b.volume["QUIET"].iloc[1:3]) == [0.0, 0.0]
    assert np.isnan(q.iloc[3]) and q.iloc[4] == 21.2  # the next morning, before its first trade: no value, not yesterday's


def test_alpaca_bars_keep_the_regular_session_on_new_york_time_summer_and_winter():
    def alpaca(request: httpx.Request) -> httpx.Response:
        assert request.url.params["timeframe"] == "5Min" and request.url.params["feed"] == "sip" and request.url.params["adjustment"] == "split,spin-off"
        stamps = ["2025-01-15T09:00:00Z",  # 04:00 in New York: before the open
                  "2025-01-15T14:30:00Z", "2025-01-15T20:55:00Z", "2025-01-15T21:00:00Z",  # winter: 09:30, 15:55, 16:00
                  "2025-07-15T13:30:00Z", "2025-07-15T19:55:00Z", "2025-07-15T20:00:00Z"]  # summer: 09:30, 15:55, 16:00
        return httpx.Response(200, json={"bars": {"SPY": [{"t": t, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10} for t in stamps]}, "next_page_token": None})

    got = AlpacaClient(key="k", secret="s", transport=httpx.MockTransport(alpaca)).intraday_bars(["SPY", "index:SPX"], "2025-01-15", "2025-07-15")
    assert list(got) == ["SPY"]  # an index has no 5-minute history
    assert [str(t) for t in got["SPY"].index] == ["2025-01-15 09:30:00", "2025-01-15 15:55:00", "2025-07-15 09:30:00", "2025-07-15 15:55:00"]


def test_half_days_end_at_one_oclock_whatever_the_data_source_prints_after_it():
    every = pd.bdate_range("2021-01-01", "2026-12-31")
    assert [str(d.date()) for d in early_closes(every)] == [
        "2021-11-26", "2021-12-24", "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24",
        "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"]  # 2021-12-24 was a holiday: it has no bars to cut
    stamps = pd.date_range("2025-11-28 14:30", "2025-11-28 20:55", freq="5min", tz="UTC").append(pd.date_range("2025-12-01 14:30", "2025-12-01 20:55", freq="5min", tz="UTC"))
    got = regular_hours(pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=stamps))
    friday, monday = got.loc["2025-11-28"], got.loc["2025-12-01"]
    assert len(friday) == 42 and str(friday.index[-1].time()) == "12:55:00" and len(monday) == 78  # 09:30 to 13:00, then a full day


# ------------------------------------------------------------------ operators

def test_the_opening_range_is_unknown_until_it_has_finished_then_fixed_for_the_day():
    hi, b = out_of("n", only("session.opening_range", {"minutes": 30, "side": "high"}))
    lo, _ = out_of("n", only("session.opening_range", {"minutes": 30, "side": "low"}))
    day = "2025-03-06"
    assert hi.loc[day, "SPY"].iloc[:6].isna().all() and hi.loc[day, "SPY"].iloc[6:].nunique() == 1
    assert hi.loc[day, "SPY"].iloc[6] == b.high.loc[day, "SPY"].iloc[:6].max() and lo.loc[day, "QQQ"].iloc[-1] == b.low.loc[day, "QQQ"].iloc[:6].min()


def test_vwap_the_days_open_and_the_high_so_far_start_again_each_morning():
    vwap, b = out_of("n", only("session.vwap", {}))
    day = "2025-03-07"
    typical = (b.high.loc[day, "SPY"] + b.low.loc[day, "SPY"] + b.close.loc[day, "SPY"]) / 3
    vol = b.volume.loc[day, "SPY"]
    assert vwap.loc[day, "SPY"].iloc[0] == pytest.approx(typical.iloc[0]) and vwap.loc[day, "SPY"].iloc[40] == pytest.approx((typical * vol).iloc[:41].sum() / vol.iloc[:41].sum())
    opened, _ = out_of("n", only("session.day_open", {}))
    assert (opened.loc[day, "QQQ"] == b.open.loc[day, "QQQ"].iloc[0]).all()
    so_far, _ = out_of("n", only("session.high_low", {"side": "high"}))
    assert np.isnan(so_far.loc[day, "SPY"].iloc[0]) and so_far.loc[day, "SPY"].iloc[10] == b.high.loc[day, "SPY"].iloc[:10].max()  # the bars before, not this one
    window = strategy([{"id": "n", "op": "session.time_between", "params": {"start": "10:00", "end": "11:30"}}, {"id": "x", "op": "execution.intraday", "params": {}}],
                      [{"source": "n", "target": "x", "input": "entry"}])
    mask, _ = out_of("n", window)
    on = mask.loc[day, "SPY"]
    assert [str(t.time()) for t in on[on].index[[0, -1]]] == ["10:00:00", "11:25:00"] and int(on.sum()) == 18


def test_daily_figures_are_yesterdays_and_todays_bars_cannot_change_them():
    close, b = out_of("n", only("source.daily", {"field": "close", "stat": "value", "days": 1}))
    high, _ = out_of("n", only("source.daily", {"field": "high", "stat": "highest", "days": 3}))
    avg, _ = out_of("n", only("source.daily", {"field": "close", "stat": "average", "days": 3}))
    chg, _ = out_of("n", only("source.daily", {"field": "close", "stat": "change", "days": 2}))
    d = daily_from_intraday(b.as_dict())
    day = "2025-03-07"
    assert (close.loc[day, "SPY"] == d["close"].loc["2025-03-06", "SPY"]).all()  # all day long, the previous close
    assert high.loc[day, "QQQ"].iloc[0] == d["high"].loc["2025-03-04":"2025-03-06", "QQQ"].max()
    assert avg.loc[day, "SPY"].iloc[-1] == pytest.approx(d["close"].loc["2025-03-04":"2025-03-06", "SPY"].mean())
    assert chg.loc[day, "SPY"].iloc[5] == pytest.approx(d["close"].loc["2025-03-06", "SPY"] / d["close"].loc["2025-03-04", "SPY"] - 1)
    assert close.loc["2025-03-03"].isna().all().all()  # the first day has no yesterday in the data

    # double today's prices: what the rule is told about "daily" today must not move
    moved = {f: getattr(b, f).copy() for f in ("open", "high", "low", "close", "volume")}
    for f in ("open", "high", "low", "close"):
        moved[f].loc[day] = moved[f].loc[day] * 2
    for node, params in (("value", {"field": "close", "stat": "value", "days": 1}), ("avg", {"field": "high", "stat": "average", "days": 3})):
        before, _ = out_of("n", only("source.daily", params))
        after, _ = out_of("n", only("source.daily", params), bars=Bars(**moved))
        pd.testing.assert_series_equal(before.loc[day, "SPY"], after.loc[day, "SPY"])


# ------------------------------------------------------------------ the simulator, bar by bar

def bars3(days=("2025-03-03", "2025-03-04", "2025-03-05"), n=SESSION_BARS, px=100.0):
    idx = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(minutes=570 + 5 * k) for d in days for k in range(n)])
    f = {k: np.full((len(idx), 1), px) for k in ("open", "high", "low", "close")}
    return idx, f, np.zeros((len(idx), 1), dtype=bool)


def at(idx, day, clock):
    return int(idx.get_loc(pd.Timestamp(f"{day} {clock}")))


def sim(idx, f, entry, exit_=None, **x):
    p = REGISTRY.get("execution.intraday").resolve_params({"slippage_bps": 0, **x})
    return simulate_intraday(idx, f, ["AAA"], entry, exit_, p, 10_000.0, 0, len(idx) - 1)


def test_a_rule_fires_on_a_finished_bar_buys_the_next_open_and_is_out_at_the_close():
    idx, f, entry = bars3()
    i = at(idx, "2025-03-04", "10:00")
    entry[i, 0] = True
    f["open"][i + 1, 0] = 101.0   # the next bar opens higher than the bar that fired closed
    f["close"][at(idx, "2025-03-04", "15:55"), 0] = 103.0
    eq, trades, opens, acct = sim(idx, f, entry)
    assert [(t["side"], t["time"], t["price"]) for t in trades] == [("buy", "10:05", 101.0), ("sell", "16:00", 103.0)]
    assert trades[1]["reason"].startswith("exit: end of day") and trades[0]["at"] == "bar" and opens == []
    assert eq.loc["2025-03-04"] == pytest.approx(10_000 * 103 / 101) and eq.loc["2025-03-05"] == eq.loc["2025-03-04"] and len(eq) == 3


def test_inside_one_bar_the_stop_is_taken_before_the_target():
    idx, f, entry = bars3()
    i = at(idx, "2025-03-04", "10:00")
    entry[i, 0] = True
    j = i + 3
    f["high"][j, 0], f["low"][j, 0] = 102.0, 98.0   # the bar's range holds both the +1% target and the -1% stop
    _, trades, _, _ = sim(idx, f, entry, take_profit=0.01, stop_loss=0.01)
    assert [(t["side"], t["price"], t["time"]) for t in trades] == [("buy", 100.0, "10:05"), ("sell", 99.0, "10:15")] and "stop loss -1.0%" in trades[1]["reason"]
    # the target alone, reached inside a bar, sells at the target; opened beyond it, at that open
    idx, f, entry = bars3()
    entry[i, 0] = True
    f["high"][j, 0] = 101.5
    assert sim(idx, f, entry, take_profit=0.01)[1][1]["price"] == 101.0
    f["open"][j, 0], f["high"][j, 0] = 102.0, 102.5
    assert sim(idx, f, entry, take_profit=0.01)[1][1]["price"] == 102.0


def test_a_price_that_opens_through_a_stop_sells_at_that_open_and_a_stop_can_fire_in_the_bar_it_was_bought_in():
    idx, f, entry = bars3()
    i = at(idx, "2025-03-04", "10:00")
    entry[i, 0] = True
    j = i + 4
    f["open"][j, 0], f["low"][j, 0] = 97.0, 96.5   # opens 3% lower, past the 1% stop
    assert [(t["price"], t["time"]) for t in sim(idx, f, entry, stop_loss=0.01)[1]] == [(100.0, "10:05"), (97.0, "10:20")]
    idx, f, entry = bars3()
    entry[i, 0] = True
    f["low"][i + 1, 0] = 98.5   # bought at this bar's open, and the same bar trades down through the stop
    assert [(t["side"], t["price"], t["time"]) for t in sim(idx, f, entry, stop_loss=0.01)[1]] == [("buy", 100.0, "10:05"), ("sell", 99.0, "10:05")]


def test_a_trailing_stop_follows_the_highs_of_earlier_bars():
    idx, f, entry = bars3()
    i = at(idx, "2025-03-04", "10:00")
    entry[i, 0] = True
    f["high"][i + 2, 0] = 104.0                                  # a new high: the stop rises to 2% under it
    f["open"][i + 3, 0], f["high"][i + 3, 0], f["low"][i + 3, 0] = 103.0, 110.0, 101.5  # this bar's own high does not lift the stop it is checked against
    _, trades, _, _ = sim(idx, f, entry, trailing_stop=0.02)
    assert trades[1]["price"] == pytest.approx(104.0 * 0.98) and trades[1]["time"] == "10:15" and "trailing stop" in trades[1]["reason"]


def test_exit_signals_hold_limits_time_windows_and_one_buy_a_day():
    idx, f, entry = bars3()
    i = at(idx, "2025-03-04", "10:00")
    entry[i:, 0] = True                      # the rule stays true for the rest of the record
    exit_ = np.zeros_like(entry)
    exit_[i + 5, 0] = True
    _, trades, _, _ = sim(idx, f, entry, exit_)
    assert [(t["side"], t["date"], t["time"]) for t in trades] == [("buy", "2025-03-04", "10:05"), ("sell", "2025-03-04", "10:30"),
                                                                  ("buy", "2025-03-05", "09:35"), ("sell", "2025-03-05", "16:00")]  # once a day
    _, trades, _, _ = sim(idx, f, entry, exit_, entries_per_day=2)
    assert [t["time"] for t in trades if t["date"] == "2025-03-04"] == ["10:05", "10:30", "10:35", "16:00"]
    _, trades, _, _ = sim(idx, f, entry, max_hold_bars=6)
    assert [(t["time"], t["reason"]) for t in trades[:2]] == [("10:05", "entry: signal true"), ("10:35", "exit: held 30 minutes")]
    # a rule that only turns true late: no buy after 15:30, and none that could not be held for a bar before the close
    idx, f, entry = bars3()
    entry[at(idx, "2025-03-04", "15:30"):at(idx, "2025-03-04", "15:55") + 1, 0] = True
    assert sim(idx, f, entry)[1] == []
    late = sim(idx, f, entry, no_entries_after="16:00")[1]
    assert [t["time"] for t in late] == ["15:35", "16:00"]
    entry[:, 0] = False
    entry[at(idx, "2025-03-04", "15:45"):at(idx, "2025-03-04", "15:55") + 1, 0] = True
    assert [t["time"] for t in sim(idx, f, entry, no_entries_after="16:00")[1]] == ["15:50", "16:00"]  # 15:50 is the last bar a buy can be made in
    idx, f, entry = bars3()
    entry[at(idx, "2025-03-04", "09:30"):, 0] = True
    assert [t["time"] for t in sim(idx, f, entry, no_entries_before="11:00", flat_by="13:00")[1][:2]] == ["11:00", "13:00"]


def test_a_short_day_ends_at_its_own_last_bar_and_nothing_is_carried_into_the_next_morning():
    days = ("2025-03-03", "2025-03-04", "2025-03-05")
    idx, f, entry = bars3(days)
    keep = ~((idx.normalize() == pd.Timestamp("2025-03-04")) & (idx.hour >= 13))  # the middle day closes at 13:00
    idx, entry = idx[keep], entry[keep]
    f = {k: v[keep] for k, v in f.items()}
    entry[at(idx, "2025-03-04", "12:00"), 0] = True
    entry[at(idx, "2025-03-04", "12:55"), 0] = True   # fires on the day's last bar: there is no next bar today
    _, trades, opens, _ = sim(idx, f, entry, entries_per_day=5)
    assert [(t["date"], t["side"], t["time"]) for t in trades] == [("2025-03-04", "buy", "12:05"), ("2025-03-04", "sell", "13:00")] and opens == []


def test_the_money_adds_up_and_the_price_penalty_is_counted():
    idx, f, entry = bars3()
    i = at(idx, "2025-03-04", "10:00")
    entry[i, 0] = True
    f["close"][at(idx, "2025-03-04", "15:55"), 0] = 102.0
    eq, trades, _, acct = sim(idx, f, entry, slippage_bps=5)
    buy, sell = trades
    assert buy["price"] == pytest.approx(100 * (1 + SLIP)) and sell["price"] == pytest.approx(102 * (1 - SLIP))
    assert eq.iloc[-1] == pytest.approx(10_000 + sell["pnl"], abs=0.01) and sell["pnl"] == pytest.approx(buy["qty"] * (sell["price"] - buy["price"]), abs=0.01)
    assert acct.penalty == pytest.approx(buy["qty"] * (100 + 102) * SLIP)


# ------------------------------------------------------------------ whole backtests

def test_a_five_minute_backtest_gives_a_receipt_of_the_usual_shape_with_one_point_a_day():
    res = run(breakout(stop_loss=0.005, take_profit=0.01))
    daily = run(Strategy.model_validate({"id": "d", "name": "d", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": [
        {"id": "u", "op": "universe.static", "params": {"tickers": ["SPY"]}}, {"id": "c", "op": "source.prices", "params": {"field": "close"}},
        {"id": "on", "op": "signal.greater_than", "params": {"threshold": 0.0}}, {"id": "x", "op": "execution.entry_exit", "params": {"max_positions": 1}}],
        "edges": [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "on", "input": "x"}, {"source": "on", "target": "x", "input": "entry"}]}))
    assert set(daily) <= set(res) and res["params"]["bar"] == "5m" and "bar" not in daily["params"]
    days = [e["date"] for e in res["equity"]]
    assert days[0] == "2025-03-03" and days[-1] == "2025-06-30" and len(days) == len(set(days)) == len(pd.bdate_range("2025-03-03", "2025-06-30"))
    assert res["equity"][0]["equity"] == 10_000.0 and all(t["date"] > days[0] for t in res["trades"])  # the first day only starts the record
    assert res["open_positions"] == [] and res["summary"]["n_open"] == 0 and res["dividends"] == [] and res["pending_orders"] is None
    assert all(set(t) >= {"date", "time", "ticker", "side", "qty", "price", "value", "reason", "at"} and t["at"] == "bar" for t in res["trades"])
    s = res["summary"]
    assert s["trading_days"] == len(days) - 1 and 0 < s["days_traded"] <= s["trading_days"] and s["price_penalty_paid"] > 0
    assert s["buys_per_day"] == pytest.approx(sum(t["side"] == "buy" for t in res["trades"]) / s["trading_days"], abs=0.001)
    # every sell's profit, added up, is the change in the account
    assert res["equity"][-1]["equity"] - 10_000 == pytest.approx(sum(t["pnl"] for t in res["trades"] if t["side"] == "sell"), abs=0.5)
    assert sum(a["total"] for a in res["attribution"]) == pytest.approx(res["equity"][-1]["equity"] - 10_000, abs=0.5)
    assert res["robustness"]["walk_forward"] and {"c", "hi", "brk"} <= set(res["node_outputs"]) and len(res["node_outputs"]["c"]["preview"]) == len(days)
    # at most one buy per ticker per day, none in the first half hour, none after 15:30
    per = {}
    for t in res["trades"]:
        if t["side"] == "buy":
            per[(t["date"], t["ticker"])] = per.get((t["date"], t["ticker"]), 0) + 1
            assert "10:05" <= t["time"] <= "15:30"
    assert max(per.values()) == 1


def test_what_happens_later_cannot_change_what_was_traded_before():
    short = run(breakout(stop_loss=0.005), BacktestParams("2025-03-03", "2025-04-30", 10_000, None))
    longer = run(breakout(stop_loss=0.005), BacktestParams("2025-03-03", "2025-06-30", 10_000, None))
    cut = short["equity"][-1]["date"]
    assert short["trades"] == [t for t in longer["trades"] if t["date"] <= cut] and len(short["trades"]) > 20
    assert short["equity"] == [e for e in longer["equity"] if e["date"] <= cut]


def test_a_benchmark_and_a_daily_filter_work_beside_five_minute_rules():
    s = strategy([{"id": "c", "op": "source.prices", "params": {"field": "close"}},
                  {"id": "hi", "op": "session.opening_range", "params": {"minutes": 15, "side": "high"}},
                  {"id": "brk", "op": "signal.cross_above", "params": {}},
                  {"id": "y", "op": "source.daily", "params": {"field": "close", "stat": "value", "days": 1}},
                  {"id": "avg", "op": "source.daily", "params": {"field": "close", "stat": "average", "days": 20}},
                  {"id": "up", "op": "signal.cross_above", "params": {}},
                  {"id": "trend", "op": "signal.latch", "params": {}},
                  {"id": "x", "op": "execution.intraday", "params": {"max_positions": 2, "take_profit": 0.01}}],
                 [{"source": "c", "target": "brk", "input": "fast"}, {"source": "hi", "target": "brk", "input": "slow"},
                  {"source": "y", "target": "up", "input": "fast"}, {"source": "avg", "target": "up", "input": "slow"},
                  {"source": "brk", "target": "x", "input": "entry"}])
    s.nodes = [n for n in s.nodes if n.id not in ("up", "trend")]
    s.edges = [e for e in s.edges if e.target != "up"]
    res = run(s, BacktestParams("2025-03-03", "2025-06-30", 10_000, "SPY"))
    assert res["equity"][0]["benchmark"] == 10_000.0 and res["summary"]["benchmark_total_return"] is not None and len(res["trades"]) > 10
    assert len(res["node_outputs"]["avg"]["preview"]) == len(res["equity"])


# ------------------------------------------------------------------ what may be built

def test_bar_size_rules_are_explained_in_plain_words():
    msgs = lambda s: " | ".join(e.message for e in validate(s))  # noqa: E731
    daily = breakout()
    daily.bar = "1d"
    assert "works only in a 5-minute strategy" in msgs(daily)
    rebalance = strategy([{"id": "c", "op": "source.prices", "params": {}}, {"id": "w", "op": "portfolio.equal_weight", "params": {}},
                          {"id": "top", "op": "portfolio.top_n", "params": {"n": 1}}, {"id": "x", "op": "execution.rebalance", "params": {}}],
                         [{"source": "c", "target": "top", "input": "score"}, {"source": "top", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}])
    assert "'execution.rebalance' is not available in a 5-minute strategy yet: use execution.intraday" in msgs(rebalance)
    assert "'portfolio.equal_weight' is not available" in msgs(rebalance) and "portfolio.top_n" not in msgs(rebalance)
    assert "at most 10 tickers" in msgs(breakout(tickers=[f"T{i}" for i in range(11)]))
    assert "either stocks and funds or coins, not both" in msgs(breakout(tickers=["SPY", "crypto:BTC"]))
    assert "no 5-minute history for commodity:Gold" in msgs(breakout(tickers=["SPY", "commodity:Gold"]))
    assert "is not a time like 10:30" in msgs(breakout(flat_by="soon")) and "outside the trading day" in msgs(breakout(no_entries_after="18:00"))
    assert "could never buy" in msgs(breakout(no_entries_before="14:00", no_entries_after="11:00"))
    bad = breakout()
    next(n for n in bad.nodes if n.id == "hi").params["minutes"] = 12
    assert "multiple of 5" in msgs(bad)
    assert parse_clock("09:30") == 570 and parse_clock("16:00") == 960


def test_the_description_speaks_in_bars_and_a_daily_strategy_is_written_as_before():
    s = strategy([{"id": "c", "op": "source.prices", "params": {"field": "close"}}, {"id": "avg", "op": "transform.rolling_mean", "params": {"window": 12}},
                  {"id": "brk", "op": "signal.cross_above", "params": {}}, {"id": "x", "op": "execution.intraday", "params": {"stop_loss": 0.004, "flat_by": "15:45"}}],
                 [{"source": "c", "target": "avg", "input": "x"}, {"source": "c", "target": "brk", "input": "fast"}, {"source": "avg", "target": "brk", "input": "slow"},
                  {"source": "brk", "target": "x", "input": "entry"}])
    words = describe(s)
    assert "works on 5-minute bars during the trading day" in words and "takes 5-minute close prices" in words and "12-bar moving average" in words
    assert "buys at the opening price of the 5-minute bar after its rule fires" in words and "sells whatever it still holds at 15:45 New York time" in words
    assert "with the loss taken first when both are possible" in words and " day moving" not in words
    assert s.model_dump()["bar"] == "5m" and Strategy.model_validate(s.model_dump()).bar == "5m"
    d = Strategy.model_validate({"id": "d", "name": "d", "nodes": []})
    assert d.bar == "1d" and "bar" not in d.model_dump() and "bar" not in d.model_dump_json()

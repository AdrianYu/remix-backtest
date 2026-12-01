"""Day trades on daily prices: buy at the morning's open, sell at that day's close, nothing held overnight;
gap conditions measured at the open; and the orders kept for the next morning matching what the record does."""
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import WARMUP_DAYS, apply_open_orders
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.explain import describe
from remix_backtest.graph import validate
from remix_backtest.schema import Strategy
from remix_backtest.testing import SLIP


P = BacktestParams("2024-01-01", "2025-06-30", 10_000, "SPY")


def always(tickers=("QQQ", "SPY"), **exec_params):
    return Strategy.model_validate({
        "id": "x", "name": "x", "version": 1, "author": "demo", "lineage": {}, "description": "t",
        "nodes": [
            {"id": "u", "op": "universe.static", "params": {"tickers": list(tickers)}},
            {"id": "c", "op": "source.prices", "params": {"field": "close"}},
            {"id": "on", "op": "signal.greater_than", "params": {"threshold": 0.0}},
            {"id": "x", "op": "execution.entry_exit", "params": {"max_positions": len(tickers), "fill": "next_open", "slippage_bps": 5, "fractional": True, **exec_params}},
        ],
        "edges": [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "on", "input": "x"}, {"source": "on", "target": "x", "input": "entry"}],
    })


def run(s, p=P):
    assert validate(s) == []
    return run_backtest(s, SyntheticProvider(), p, receipts=ReceiptStore())


def bars(tickers=("QQQ", "SPY")):
    start = (pd.Timestamp(P.start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    return SyntheticProvider().get_bars(list(tickers), start, P.end)


def test_a_day_trade_buys_the_open_and_sells_the_same_close_and_holds_nothing_overnight():
    res = run(always(exit_same_close=True))
    b = bars()
    by_day: dict[str, list[dict]] = {}
    for t in res["trades"]:
        by_day.setdefault(t["date"], []).append(t)
    days = [e["date"] for e in res["equity"]]
    assert days[0] not in by_day  # the first close only decides; the first trades are the next morning's
    for d in days[1:]:
        made = by_day[d]
        assert [(t["side"], t["at"]) for t in made] == [("buy", "open"), ("buy", "open"), ("sell", "close"), ("sell", "close")]
        for t in made:
            ref = float((b.open if t["side"] == "buy" else b.close)[t["ticker"]].loc[d])
            assert t["price"] == pytest.approx(ref * (1 + SLIP if t["side"] == "buy" else 1 - SLIP), abs=1e-3)
    assert res["open_positions"] == [] and res["summary"]["n_open"] == 0
    # each day's result is that day's open-to-close move on everything, less the price penalty both ways
    eq = {e["date"]: e["equity"] for e in res["equity"]}
    d0, d1 = days[0], days[1]
    move = sum(0.5 * float(b.close[tk].loc[d1]) * (1 - SLIP) / (float(b.open[tk].loc[d1]) * (1 + SLIP)) for tk in ("QQQ", "SPY"))
    assert eq[d0] == 10_000.0 and eq[d1] == pytest.approx(10_000.0 * move, abs=0.05)
    assert all(t["reason"].startswith("exit: same-day close") for t in res["trades"] if t["side"] == "sell")
    # the orders for the morning after the last day are kept for the live picture
    assert res["pending_orders"]["orders"] == [{"ticker": "QQQ", "side": "buy", "reason": "entry: signal true"}, {"ticker": "SPY", "side": "buy", "reason": "entry: signal true"}]
    assert res["pending_orders"]["params"]["exit_same_close"] is True and res["pending_orders"]["initial_cash"] == 10_000


def test_the_day_and_the_night_add_up_to_holding():
    """Owning only the day and owning only the night are the two halves of always owning it: without the price
    penalty, the day's growth times the night's growth is the growth of the price itself."""
    day = run(always(("SPY",), exit_same_close=True, slippage_bps=0))
    night = run(always(("SPY",), fill="same_close", exit_next_open=True, slippage_bps=0))
    c = bars(("SPY",)).close["SPY"]
    days = [e["date"] for e in day["equity"]]
    held = float(c.loc[days[-1]]) / float(c.loc[days[0]])
    # the night account buys at the first close and is still holding at the last; the day account starts the next morning
    product = (day["equity"][-1]["equity"] / 10_000) * (night["equity"][-1]["equity"] / 10_000)
    assert product == pytest.approx(held, rel=1e-3)


def test_a_gap_rule_buys_only_when_the_open_stands_far_enough_from_the_previous_close():
    b = bars()
    down = run(always(exit_same_close=True, gap_below=0.004))
    up = run(always(exit_same_close=True, gap_above=0.004))
    every = run(always(exit_same_close=True))
    n_all = sum(t["side"] == "buy" for t in every["trades"])
    for res, sign in ((down, -1), (up, 1)):
        buys = [t for t in res["trades"] if t["side"] == "buy"]
        assert 0 < len(buys) < n_all
        for t in buys:
            i = b.close.index.get_loc(pd.Timestamp(t["date"]))
            gap = float(b.open[t["ticker"]].iloc[i]) / float(b.close[t["ticker"]].iloc[i - 1]) - 1.0
            assert sign * gap >= 0.004 - 1e-9 and f"opened {gap:+.1%} from the previous close" in t["reason"]
    # every qualifying morning was taken: the count equals the gaps in the data (after the first day, which only decides)
    days = [pd.Timestamp(e["date"]) for e in down["equity"]][1:]
    gaps = b.open.loc[days] / b.close.shift(1).loc[days] - 1.0
    assert sum(t["side"] == "buy" for t in down["trades"]) == int((gaps[["QQQ", "SPY"]] <= -0.004).sum().sum())


def test_options_that_cannot_work_are_refused_in_plain_words_and_the_rest_is_described():
    msgs = lambda s: " | ".join(e.message for e in validate(s))  # noqa: E731
    assert "needs fill: next_open" in msgs(always(fill="same_close", exit_same_close=True))
    assert "cannot both be on" in msgs(always(exit_same_close=True, exit_next_open=True))
    assert "need fill: next_open" in msgs(always(fill="same_close", gap_below=0.01))
    assert "cannot both be set" in msgs(always(gap_below=0.01, gap_above=0.01))
    words = describe(always(exit_same_close=True, gap_below=0.01))
    assert "never overnight" in words and "opens at least 1.0% below the previous day's close" in words


def test_an_ordinary_next_open_strategy_trades_exactly_as_before_and_says_when():
    res = run(always(max_hold_days=3))
    assert {t["at"] for t in res["trades"]} == {"open"}  # decided at a close, filled the next morning, both ways
    close_fills = run(always(fill="same_close", max_hold_days=3))
    assert {t["at"] for t in close_fills["trades"]} == {"close"} and close_fills["pending_orders"] is None


def test_a_real_record_feeds_the_live_picture():
    """End to end on the engine's own receipt: the backtest's pending orders, filled at a live open, are the trades
    the next day's backtest makes."""
    short = BacktestParams("2025-01-02", "2025-03-14", 10_000, "SPY")
    longer = BacktestParams("2025-01-02", "2025-03-17", 10_000, "SPY")
    s = always(exit_same_close=True)
    today, tomorrow = run(s, short), run(s, longer)
    day = tomorrow["equity"][-1]["date"]
    assert today["equity"][-1]["date"] < day
    # the synthetic walk starts where the fetch starts, so fetch the window the backtest did
    b = SyntheticProvider().get_bars(["QQQ", "SPY"], (pd.Timestamp(longer.start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d"), longer.end)
    opens = {tk: float(b.open[tk].loc[day]) for tk in ("QQQ", "SPY")}
    prev = {tk: float(b.close[tk].iloc[-2]) for tk in ("QQQ", "SPY")}
    # (the synthetic opens depend on the window fetched, so the money at the previous close is read from the longer run;
    # a day-trade account is all cash then)
    cash, qty, made = apply_open_orders(tomorrow["equity"][-2]["equity"], today["open_positions"], today["pending_orders"], opens, prev, day)
    recorded = [t for t in tomorrow["trades"] if t["date"] == day and t["at"] == "open"]
    assert [(t["ticker"], t["side"], t["price"]) for t in made] == [(t["ticker"], t["side"], t["price"]) for t in recorded] and len(made) == 2
    # the receipt keeps money to the cent, so the sizes agree to a few millionths of a share
    assert [t["qty"] for t in made] == pytest.approx([t["qty"] for t in recorded], rel=1e-5)

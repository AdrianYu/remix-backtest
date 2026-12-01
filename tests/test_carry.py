"""Carrying a paper record on from its last close: the days are simulated once each, from how the day
before ended, and add up to exactly what one unbroken run makes."""
import json

import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.schema import Strategy
from remix_backtest.testing import CASES, Steady, make  # noqa: F401

P = BacktestParams("2024-01-02", "2024-06-28", 10_000, "SPY")


KEY = lambda t: (t["date"], t["ticker"], t["side"], t["qty"], t["price"], t["value"], t["reason"], t["at"], t.get("pnl"))  # noqa: E731


@pytest.mark.parametrize("name", list(CASES))
def test_a_record_carried_on_a_day_at_a_time_is_the_unbroken_run(name):
    s, p = CASES[name], Steady()
    whole = run_backtest(s, p, P, receipts=ReceiptStore())
    assert len(whole["trades"]) > 10, "the case must trade"
    days = [e["date"] for e in whole["equity"]]
    state, after = None, None
    equity: dict[str, float] = {}
    trades, dividends, flows = [], [], []
    contribution: dict[str, dict[str, float]] = {}
    step = 0
    while after != days[-1]:
        # a few days at a time, then one at a time, so both a batch and a single day are exercised; the state goes through JSON as it does on disk
        end = days[min(len(days) - 1, (days.index(after) if after else -1) + (7 if step % 3 == 0 else 1))]
        add = run_backtest(s, p, BacktestParams(P.start, end, P.initial_cash, P.benchmark), receipts=ReceiptStore(),
                           carry={"state": json.loads(json.dumps(state)) if state else None, "after": after})
        assert [d["date"] for d in add["days"]] == [d for d in days if (after is None or d > after) and d <= end]
        for d in add["days"]:
            equity[d["date"]] = d["equity"]
        trades += add["trades"]
        dividends += add["dividends"]
        flows += add["cash_flows"]
        for tk, series in add["contribution"].items():
            contribution.setdefault(tk, {}).update({c["date"]: c["pnl"] for c in series})
        state, after, step = add["state"], end, step + 1
    assert [KEY(t) for t in trades] == [KEY(t) for t in whole["trades"]]
    assert [round(equity[d], 2) for d in days] == [e["equity"] for e in whole["equity"]]
    assert dividends == whole["dividends"] and flows == whole["cash_flows"]
    assert add["open_positions"] == whole["open_positions"] and add["pending_orders"] == whole["pending_orders"]
    for tk, series in whole["contribution"].items():
        assert [round(contribution[tk][c["date"]], 2) for c in series] == [c["pnl"] for c in series]
    # asked again with nothing new: nothing is added and the state is untouched
    again = run_backtest(s, p, BacktestParams(P.start, days[-1], P.initial_cash, P.benchmark), receipts=ReceiptStore(), carry={"state": state, "after": after})
    assert again["days"] == [] and again["trades"] == [] and again["state"] == state


def test_a_restated_price_history_restates_the_holding_not_its_value():
    """After a 2-for-1 split the history shows half the old prices everywhere; the record still has the old share count."""
    s = CASES["weekly rebalance at the close"]
    p = Steady()
    days = [e["date"] for e in run_backtest(s, p, P, receipts=ReceiptStore())["equity"]]
    cut = days[40]
    first = run_backtest(s, p, BacktestParams(P.start, cut, P.initial_cash, P.benchmark), receipts=ReceiptStore(), carry={"state": None, "after": None})
    held = first["state"]["positions"][0]["ticker"]

    class Split(Steady):
        def get_bars(self, tickers, start, end):
            b = super().get_bars(tickers, start, end)
            if held in b.close.columns:
                for f in ("open", "high", "low", "close"):
                    getattr(b, f)[held] = getattr(b, f)[held] / 2.0
            return b

    plain = run_backtest(s, p, P, receipts=ReceiptStore(), carry={"state": first["state"], "after": cut})
    split = run_backtest(s, Split(), P, receipts=ReceiptStore(), carry={"state": first["state"], "after": cut})
    assert any("share split" in w and held in w for w in split["warnings"]) and not any("share split" in w for w in plain["warnings"])
    assert [d["equity"] for d in split["days"]] == pytest.approx([d["equity"] for d in plain["days"]], rel=1e-9)  # twice the shares at half the price
    a = next(t for t in plain["trades"] if t["ticker"] == held)
    b = next(t for t in split["trades"] if t["ticker"] == held)
    assert b["qty"] == pytest.approx(2 * a["qty"], rel=1e-4) and b["price"] == pytest.approx(a["price"] / 2, rel=1e-4)  # as far as six decimals of a share go


def test_carrying_on_can_stop_at_the_day_a_revision_takes_over():
    s, p = CASES["entry_exit at the close, with stops"], Steady()
    add = run_backtest(s, p, P, receipts=ReceiptStore(), carry={"state": None, "after": None, "stop": "2024-02-10"})  # a Saturday
    assert add["days"][-1]["date"] == "2024-02-12" and add["days"][0]["date"] == "2024-01-02"  # through the first trading day on or after it
    assert pd.Timestamp(add["days"][-1]["date"]).weekday() == 0

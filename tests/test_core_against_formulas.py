"""Three strategies simple enough to have a closed form, computed here with plain pandas on the provider's prices and
compared with the receipt to within a cent, on an account of 10,000 over a year of made-up prices.

(a) buy and hold one ticker from the first close, with a price penalty;
(b) a daily rebalance to fixed equal weights, no penalty, fractional shares;
(c) recurring purchases of one ticker, no penalty.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.provider import Bars
from remix_backtest.graph import validate
from remix_backtest.schema import Strategy

CASH = 10_000.0
START, END = "2024-01-02", "2024-12-31"
CALENDAR = pd.bdate_range("2023-01-02", END)  # a year of warm-up before the period, as a real history has


def walk(seed: int, n: int, p0: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return p0 * np.cumprod(1 + rng.normal(0.0003, 0.015, n))


def diverging(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Two price paths whose daily returns differ by at least half a percent every day, in either direction.

    Why: a rebalance trade worth under 0.1% of the portfolio is skipped as drift (docs: "Rebalance"). With two
    tickers at 50% each, a day's trade is a quarter of the gap between their returns, so a gap of at least 0.4% makes
    every day's trade big enough to be made, and the closed form below holds exactly."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0003, 0.01, n)
    gap = rng.uniform(0.005, 0.02, n) * rng.choice([-1.0, 1.0], n)
    return 80 * np.cumprod(1 + base + gap / 2), 40 * np.cumprod(1 + base - gap / 2)


class YearOfPrices:
    """Made-up daily bars on business days. Each day opens 0.3% away from the day before's close, so a fill at an
    open would show; these strategies all fill at the close."""

    def __init__(self) -> None:
        n = len(CALENDAR)
        a, b = diverging(7, n)
        self.close = pd.DataFrame({"AAA": walk(1, n, 100.0), "BBB": walk(2, n, 37.0), "UPA": a, "UPB": b}, index=CALENDAR)
        self.open = self.close.shift(1).bfill() * 1.003

    def get_bars(self, tickers, start, end):
        keep = (CALENDAR >= pd.Timestamp(start)) & (CALENDAR <= pd.Timestamp(end))
        c, o = self.close.loc[keep, tickers], self.open.loc[keep, tickers]
        return Bars(open=o, high=np.maximum(o, c), low=np.minimum(o, c), close=c, volume=c * 0 + 1e6)


PROVIDER = YearOfPrices()
PERIOD = PROVIDER.close.loc[START:END]


def run(s: Strategy) -> dict:
    assert validate(s) == [], [e.message for e in validate(s)]
    return run_backtest(s, PROVIDER, BacktestParams(START, END, CASH, None), receipts=ReceiptStore(), iterations=1)


def doc(nodes, edges) -> Strategy:
    return Strategy.model_validate({"id": "f", "name": "f", "version": 1, "lineage": {}, "nodes": nodes, "edges": edges})


def receipt_equity(r) -> pd.Series:
    return pd.Series([e["equity"] for e in r["equity"]], index=pd.DatetimeIndex([e["date"] for e in r["equity"]]))


def within_a_cent(got: pd.Series, want: pd.Series) -> None:
    assert got.index.equals(want.index)
    worst = (got - want).abs()
    assert worst.max() <= 0.01 + 1e-9, f"{worst.idxmax().date()}: receipt {got[worst.idxmax()]}, formula {want[worst.idxmax()]:.4f}"


@pytest.mark.parametrize("fractional", [True, False])
def test_buy_and_hold_is_the_cash_left_plus_the_shares_times_each_close(fractional):
    # One slot, a signal true every day (the close is above zero), no exit: one buy at the first close, held to the end.
    bps = 5
    s = doc([{"id": "u", "op": "universe.static", "params": {"tickers": ["AAA"]}},
             {"id": "c", "op": "source.prices", "params": {"field": "close"}},
             {"id": "on", "op": "signal.greater_than", "params": {"threshold": 0.0}},
             {"id": "x", "op": "execution.entry_exit", "params": {"max_positions": 1, "fill": "same_close", "slippage_bps": bps, "fractional": fractional}}],
            [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "on", "input": "x"}, {"source": "on", "target": "x", "input": "entry"}])
    r = run(s)
    close = PERIOD["AAA"]
    paid = close.iloc[0] * (1 + bps / 10_000)
    qty = CASH / paid if fractional else math.floor(CASH / paid)
    cash_left = CASH - qty * paid
    within_a_cent(receipt_equity(r), (cash_left + qty * close).round(2))
    assert len(r["trades"]) == 1 and r["trades"][0]["qty"] == round(qty, 6)
    assert r["summary"]["total_return"] == pytest.approx((cash_left + qty * close.iloc[-1]) / (cash_left + qty * close.iloc[0]) - 1, abs=2e-6)


def test_a_daily_rebalance_to_equal_weights_grows_by_the_mean_of_the_days_returns():
    # Equal weights every day, no penalty: at each close the account is split evenly, so the next day it grows by the
    # average of the two tickers' close-to-close returns. The first close buys at no cost: equity starts at 10,000.
    s = doc([{"id": "u", "op": "universe.static", "params": {"tickers": ["UPA", "UPB"]}},
             {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
             {"id": "x", "op": "execution.rebalance", "params": {"rebalance": "daily", "fill": "same_close", "slippage_bps": 0, "fractional": True}}],
            [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}])
    r = run(s)
    daily = PERIOD[["UPA", "UPB"]].pct_change().mean(axis=1).fillna(0.0)
    within_a_cent(receipt_equity(r), (CASH * (1 + daily).cumprod()).round(2))
    assert len(r["trades"]) == 2 + 2 * (len(PERIOD) - 1)  # every day after the first trades both tickers


@pytest.mark.parametrize("every", ["weekly", "monthly"])
def test_recurring_purchases_accumulate_the_deposit_over_the_close_on_each_scheduled_day(every):
    # The starting cash buys at the first close; on the first trading day of each later week (or month) 250 arrives
    # and buys at that close. Units grow by deposit / close; equity is units x close.
    amount = 250.0
    s = doc([{"id": "u", "op": "universe.static", "params": {"tickers": ["BBB"]}},
             {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
             {"id": "x", "op": "execution.accumulate", "params": {"amount": amount, "every": every, "fill": "same_close", "slippage_bps": 0}}],
            [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}])
    r = run(s)
    close = PERIOD["BBB"]
    days = close.index.to_series()
    # the first trading day of each week (weeks start on Monday) or of each calendar month, worked out here
    key = (days - pd.to_timedelta(days.dt.day_of_week, unit="D")) if every == "weekly" else days.dt.strftime("%Y-%m")
    firsts = days.groupby(key.values).min()
    scheduled = pd.DatetimeIndex(sorted(firsts))[1:]  # the first day invests the starting cash, with no deposit
    deposit = pd.Series(0.0, index=close.index)
    deposit[scheduled] = amount
    deposit.iloc[0] = CASH
    units = (deposit / close).cumsum()
    within_a_cent(receipt_equity(r), (units * close).round(2))
    assert [f["date"] for f in r["cash_flows"]] == [str(d.date()) for d in scheduled]
    assert all(f["amount"] == amount for f in r["cash_flows"])
    assert r["summary"]["contributed"] == CASH + amount * len(scheduled)

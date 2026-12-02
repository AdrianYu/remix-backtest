"""execution.accumulate: recurring purchases."""
from __future__ import annotations

from typing import Any

import pandas as pd

from remix_backtest.backtest.rules.schedule import schedule_dates
from remix_backtest.core import Account, Broker, Clock, Rule, priced


class Accumulate(Rule):
    """Day one invests the starting cash by the weights; on each scheduled day after it, `amount` × scale of new money
    arrives and all idle cash is spent by that day's weights. While a ticker's `sell` signal is on it is sold and not
    bought; its cash waits for the next scheduled buy of something else, or of it once the signal turns off. Nothing
    is sold to rebalance."""

    def __init__(self, clock: Clock, account: Account, broker: Broker, weights: pd.DataFrame, scale: pd.Series | None, sell: pd.DataFrame | None,
                 p: dict[str, Any], dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex, carried: dict[str, Any]) -> None:
        self.clock, self.account, self.broker, self.weights, self.sell, self.p = clock, account, broker, weights, sell, p
        # `calendar`: every day of the record, when `dates` is only its latest part (a record carried on):
        # the schedule and "the first day" are the record's, not this run's.
        self.first_day = calendar[0]
        self.sched = schedule_dates(calendar, p["every"])
        self.amount, self.cap = float(p["amount"]), float(p["max_scale"])
        self.scale = scale.reindex(dates) if scale is not None else None
        self.sells_waiting: list[str] = list(carried.get("sells") or [])
        self.buys_waiting: dict[str, float] = dict(carried.get("buys") or {})  # ticker -> dollars, decided at the previous close (next_open fills)

    def _buy(self, t: pd.Timestamp, tk: str, dollars: float, px: float) -> None:
        if not priced(px):
            return
        self.broker.buy(t, tk, px, "scheduled buy", spend=dollars)

    def at_open(self, i: int) -> None:
        if not (self.sells_waiting or self.buys_waiting):
            return
        t, opens = self.clock.index[i], self.clock.open(i)
        for tk in self.sells_waiting:
            if tk in self.account.positions and priced(opens.get(tk)):
                self.broker.sell(t, tk, opens[tk], "exit: sell signal")
        for tk, dollars in self.buys_waiting.items():
            self._buy(t, tk, dollars, opens.get(tk))
        self.sells_waiting, self.buys_waiting = [], {}

    def at_close(self, i: int, ends: bool) -> None:
        acct, broker, weights, sell, sc = self.account, self.broker, self.weights, self.sell, self.scale
        t, closes = self.clock.index[i], self.clock.close(i)
        day_one = t == self.first_day  # only the record's first day is "day one"
        blocked: set[str] = set()  # while a ticker's sell signal is on it is neither held nor bought
        if sell is not None and t in sell.index:
            row = sell.loc[t]
            blocked = {tk for tk in row.index if bool(row[tk])}
        selling = [tk for tk in acct.positions if tk in blocked]  # in the order they were bought
        if not day_one and t in self.sched:
            k = 1.0 if sc is None or pd.isna(sc.loc[t]) else min(max(float(sc.loc[t]), 0.0), self.cap)
            deposit = round(self.amount * k, 2)
            if deposit > 0:
                acct.deposit(t, deposit)
        targets: dict[str, float] = {}
        if (day_one or t in self.sched) and t in weights.index:
            row = weights.loc[t].dropna()
            row = row[(row > 0) & ~row.index.isin(list(blocked))]
            row = row[[priced(closes.get(tk)) for tk in row.index]]
            if row.sum() > 0:
                targets = {tk: float(w) / float(row.sum()) for tk, w in row.items()}
        if self.p["fill"] == "same_close":
            for tk in sorted(selling):
                px = closes.get(tk)
                if priced(px):
                    broker.sell(t, tk, px, "exit: sell signal")
            budget = acct.cash
            for tk, w in sorted(targets.items(), key=lambda kv: -kv[1]):
                self._buy(t, tk, budget * w, closes[tk])
        else:
            self.sells_waiting = sorted(selling)
            # what tomorrow's sales should bring in, at today's closes (at the last price seen, for one with no close today)
            budget = acct.cash + sum(broker.penalty.proceeds(acct.positions[tk].qty, acct.price_of(tk, closes)) for tk in selling)
            self.buys_waiting = {tk: budget * w for tk, w in targets.items()}

    def pending(self) -> dict[str, Any]:
        return {"sells": list(self.sells_waiting), "buys": dict(self.buys_waiting)}

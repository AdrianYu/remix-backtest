"""execution.rebalance: on each rebalance day, trade the portfolio to the target weights."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from remix_backtest.backtest.rules.schedule import rebalance_dates
from remix_backtest.core import Account, Broker, Clock, Rule

MIN_REBALANCE_FRAC = 0.001  # a rebalance trade worth under 0.1% of the portfolio is drift, not a decision: skipped


class Rebalance(Rule):
    """The weights are read at a close. They are traded at that close (`fill: same_close`) or at the next open. Sells
    are made before buys, and a buy is never larger than the cash on hand.

    `rebalance: on_change` (used by a copy of an investor's filings): trade when the weights differ from the ones
    last traded to, which the account carries. Not "when today's weights differ from yesterday's": a paper record never
    redoes a day, so a filing that reached the engine a day late would otherwise never be traded. A fresh account has
    traded to nothing yet."""

    def __init__(self, clock: Clock, account: Account, broker: Broker, weights: pd.DataFrame, p: dict[str, Any], calendar: pd.DatetimeIndex,
                 carried: dict[str, Any], resumed: bool) -> None:
        self.clock, self.account, self.broker, self.weights, self.p = clock, account, broker, weights, p
        self.on_change = p["rebalance"] == "on_change"
        self.target: dict[str, float] | None = carried.get("target") if self.on_change else None
        # a record saved before targets were stored: it already holds the copy, so it takes today's weights as traded
        self.adopt = self.on_change and resumed and "target" not in carried
        self.rdates = set() if self.on_change else rebalance_dates(calendar, p["rebalance"])  # the record's rebalance days, not this run's
        self.waiting: pd.Series | None = pd.Series(carried["weights"], dtype=float) if carried.get("weights") is not None else None  # target weights decided at the previous close

    def at_open(self, i: int) -> None:
        if self.waiting is None:
            return
        acct, broker, t, opens = self.account, self.broker, self.clock.index[i], self.clock.open(i)
        eq_open = acct.value(opens)
        targets = {k: float(v) for k, v in self.waiting.items() if not math.isnan(float(v))}
        # sells first to free cash: holdings that left the targets, then holdings that shrink
        for tk in [k for k in acct.positions if k not in targets or targets[k] == 0]:
            px = opens.get(tk)
            if not math.isnan(px) and px > 0:
                broker.sell(t, tk, px, "rebalance: removed")
        for tk, w in sorted(targets.items(), key=lambda kv: kv[1]):
            px = opens.get(tk)
            if math.isnan(px) or px <= 0:
                continue
            cur = acct.positions.get(tk)
            delta = broker.lot(eq_open * w / px) - (cur.qty if cur else 0.0)
            if delta < -1e-9 and -delta * px >= eq_open * MIN_REBALANCE_FRAC:
                broker.sell(t, tk, px, f"rebalance to {w:.1%}", qty=-delta)
        for tk, w in sorted(targets.items(), key=lambda kv: -kv[1]):
            px = opens.get(tk)
            if math.isnan(px) or px <= 0:
                continue
            cur = acct.positions.get(tk)
            delta = broker.lot(eq_open * w / px) - (cur.qty if cur else 0.0)
            if delta > 1e-9 and delta * px >= eq_open * MIN_REBALANCE_FRAC:
                broker.buy(t, tk, px, f"rebalance to {w:.1%}", qty=delta, within_cash=True)
        self.waiting = None

    def at_close(self, i: int, ends: bool) -> None:
        acct, broker, t, weights = self.account, self.broker, self.clock.index[i], self.weights
        decide = t in self.rdates and t in weights.index
        if self.on_change and t in weights.index:
            now = weights.loc[t].dropna()
            now = {str(k): float(v) for k, v in now[now > 0].items()}
            if self.adopt:
                self.target, self.adopt = now, False
            decide = self.target is None or set(now) != set(self.target) or any(abs(now[k] - self.target[k]) > 1e-12 for k in now)
            if decide:
                self.target = now
        if not decide:
            return
        row = weights.loc[t].dropna()
        row = row[row > 0]
        if self.p["fill"] != "same_close":
            self.waiting = row
            return
        closes = self.clock.close(i)
        eq = acct.value(closes)
        for tk in [k for k in acct.positions if k not in row.index]:
            px = closes.get(tk)
            if not math.isnan(px) and px > 0:
                broker.sell(t, tk, px, "rebalance: removed")
        buys: list[tuple[str, float, float, float]] = []
        for tk, w in row.items():
            px = closes.get(tk)
            if math.isnan(px) or px <= 0:
                continue
            cur_qty = acct.positions[tk].qty if tk in acct.positions else 0.0
            delta = broker.lot(eq * float(w) / px) - cur_qty
            if delta > 0:  # a buy pays the price penalty out of the same slice, so the target never overspends the cash
                delta = broker.lot(eq * float(w) / broker.penalty.buy(px)) - cur_qty
            if abs(delta) * px < eq * MIN_REBALANCE_FRAC:
                continue
            if delta > 1e-9:
                buys.append((tk, float(w), delta, px))
            elif delta < -1e-9:
                broker.sell(t, tk, px, f"rebalance to {float(w):.1%}", qty=-delta)
        for tk, w, delta, px in sorted(buys, key=lambda b: -b[1]):  # after every sell, and never past the cash on hand
            broker.buy(t, tk, px, f"rebalance to {w:.1%}", qty=delta, within_cash=True)
        self.waiting = None

    def pending(self) -> dict[str, Any]:
        return {"weights": None if self.waiting is None else {str(k): float(v) for k, v in self.waiting.items()},
                **({"target": self.target} if self.on_change else {})}

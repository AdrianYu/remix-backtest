"""execution.intraday: buy and sell during the day, on bars inside it."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.backtest.rules.entry_exit import buy_budget
from remix_backtest.core import Account, Broker, Clock, Position, Rule, priced
from remix_backtest.data.intraday import BAR_MINUTES, parse_clock


def clock_text(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


class Intraday(Rule):
    """- a rule decides on a finished bar and trades at the next bar's open;
    - a stop-loss, a trailing stop and a take-profit are checked against each bar's low and high, from the bar the
      position was opened in onward. When a bar's range holds both a stop and a target, the stop is taken: the order in
      which the two were touched is not known, and the loss is the cautious reading. A price that opens beyond a stop
      sells at that open, not at the stop; one that opens beyond a target sells at that open;
    - a trailing stop is measured from the highest price of the bars BEFORE the one being checked;
    - everything still held is sold at the close of the `flat_by` bar or of the day's last bar, whichever comes first
      (short days end early), and nothing decided on a day's last bar is carried into the next day;
    - coins trade around the clock on UTC time and have no close: unless `flat_by` is set a position is held,
      across days, until one of its exits. An order decided on a day's last bar is dropped like any other day's.

    `start_positions`: what the account already holds at bar `first` (a coin position carried from the day before):
    [{ticker, qty, avg_cost, peak, entry_date, bars_held, price}], `price` being the last price seen for it (optional:
    without it the holding is valued at its cost until a bar has a price for it). What it holds at the end is left in
    the same form on the account as `carry`."""

    def __init__(self, clock: Clock, account: Account, broker: Broker, entry: np.ndarray, exit_: np.ndarray | None, p: dict[str, Any], cash0: float,
                 first: int, start_positions: list[dict[str, Any]] | None = None) -> None:
        self.clock, self.account, self.broker, self.entry, self.exit, self.p, self.cash0 = clock, account, broker, entry, exit_, p, cash0
        market = clock.market
        self.coins = market == "coins"
        self.tickers, self.n_tk = clock.tickers, len(clock.tickers)
        self.max_pos = int(p["max_positions"])
        self.per_day = int(p["entries_per_day"])
        self.flat_by = parse_clock(p["flat_by"], market) if p.get("flat_by") else None
        self.not_before = parse_clock(p["no_entries_before"], market) if p.get("no_entries_before") else 0
        self.not_after = parse_clock(p["no_entries_after"], market) if p.get("no_entries_after") else 24 * 60
        self.take_profit = abs(float(p["take_profit"])) if p.get("take_profit") else None
        self.stop_loss = abs(float(p["stop_loss"])) if p.get("stop_loss") else None
        self.trail = float(p["trailing_stop"]) if p.get("trailing_stop") else None
        self.max_hold = int(p["max_hold_bars"]) if p.get("max_hold_bars") else None
        self.entry_any = entry.any(axis=1).tolist()
        self.held: dict[int, int] = {}  # ticker column -> the bar it was bought in
        for h in start_positions or []:
            if h["ticker"] in self.tickers and float(h["qty"]) > 0:
                account.positions[h["ticker"]] = Position(qty=float(h["qty"]), avg_cost=float(h["avg_cost"]), entry_date=pd.Timestamp(h["entry_date"]),
                                                          peak=float(h.get("peak") or h["avg_cost"]))
                self.held[self.tickers.index(h["ticker"])] = first - int(h.get("bars_held") or 0)
                if h.get("price") is not None and priced(float(h["price"])):
                    account.last_px[h["ticker"]] = float(h["price"])
        self.sells_waiting: list[tuple[int, str]] = []
        self.buys_waiting: list[int] = []
        self.bought_today = [0] * self.n_tk

    def _sell(self, i: int, j: int, price: float, reason: str, minute: int) -> None:
        tk = self.tickers[j]
        if tk not in self.account.positions or self.broker.sell(self.clock.index[i], tk, price, reason, time=clock_text(minute)):
            self.held.pop(j, None)

    def session_starts(self, i: int) -> None:
        self.bought_today = [0] * self.n_tk
        self.sells_waiting, self.buys_waiting = [], []

    def idle(self, i: int) -> bool:
        return not self.held and not self.buys_waiting and not self.entry_any[i]

    def at_open(self, i: int) -> None:
        """What the previous bar decided."""
        clock, held = self.clock, self.held
        m = clock.minute[i]
        O = clock.O
        for j, reason in self.sells_waiting:
            px = float(O[i, j])
            if j in held and priced(px):
                self._sell(i, j, px, reason, m)
        if self.buys_waiting:
            budget = buy_budget(self.p, self.account.value(clock.open(i)), self.cash0)
            for j in self.buys_waiting:
                px = float(O[i, j])
                if j in held or len(held) >= self.max_pos or not priced(px):
                    continue
                if self.broker.buy(clock.index[i], self.tickers[j], px, "entry: signal true", spend=budget, time=clock_text(m)):
                    held[j] = i
                    self.bought_today[j] += 1
        self.sells_waiting, self.buys_waiting = [], []

    def inside(self, i: int) -> None:
        """A stop before a target."""
        clock, acct = self.clock, self.account
        m = clock.minute[i]
        for j in list(self.held):
            pos = acct.positions[self.tickers[j]]
            op, hi, lo = float(clock.O[i, j]), float(clock.H[i, j]), float(clock.L[i, j])
            if lo != lo or hi != hi:
                continue
            if self.stop_loss is not None:
                level = pos.avg_cost * (1 - self.stop_loss)
                if lo <= level:
                    px = min(op, level) if op == op else level
                    self._sell(i, j, px, f"exit: stop loss {px / pos.avg_cost - 1:+.1%}", m)
                    continue
            if self.trail is not None:
                level = pos.peak * (1 - self.trail)  # the high of the bars before this one
                if lo <= level:
                    px = min(op, level) if op == op else level
                    self._sell(i, j, px, f"exit: trailing stop {px / pos.peak - 1:+.1%} from its high ({px / pos.avg_cost - 1:+.1%} overall)", m)
                    continue
                pos.saw(hi)
            if self.take_profit is not None:
                level = pos.avg_cost * (1 + self.take_profit)
                if hi >= level:
                    px = max(op, level) if op == op else level
                    self._sell(i, j, px, f"exit: take profit {px / pos.avg_cost - 1:+.1%}", m)

    def at_close(self, i: int, ends: bool) -> None:
        """Out for the day, or decisions for the next bar."""
        clock, acct, held = self.clock, self.account, self.held
        m, end = clock.minute[i], int(clock.session_end[i])
        closes = clock.C[i]
        # the time by which everything is sold: stocks always have one (the close at the latest), coins only when asked
        flat_at = min(self.flat_by, end) if self.flat_by is not None else (None if self.coins else end)
        if (ends and not self.coins) or (flat_at is not None and m + BAR_MINUTES >= flat_at):
            for j in list(held):
                px = float(closes[j])
                pos = acct.positions[self.tickers[j]]
                if not priced(px):  # no close to sell at: the last price seen for it
                    px = acct.last_px.get(self.tickers[j], pos.avg_cost)
                self._sell(i, j, px, f"exit: end of day {px / pos.avg_cost - 1:+.1%}", m + BAR_MINUTES)
            return
        leaving = set()
        for j, since in held.items():
            if self.exit is not None and self.exit[i, j]:
                self.sells_waiting.append((j, "exit: signal"))
                leaving.add(j)
            elif self.max_hold is not None and i - since + 1 >= self.max_hold:
                self.sells_waiting.append((j, f"exit: held {(i - since + 1) * BAR_MINUTES} minutes"))
                leaving.add(j)
        buy_at = m + BAR_MINUTES  # the next bar's open
        if self.entry_any[i] and not ends and self.not_before <= buy_at <= self.not_after and (flat_at is None or buy_at + BAR_MINUTES < flat_at):
            free = self.max_pos - (len(held) - len(leaving))
            if free > 0:
                row = self.entry[i]
                self.buys_waiting = [j for j in range(self.n_tk) if row[j] and j not in held and self.bought_today[j] < self.per_day][:free]

    def finish(self, last: int) -> None:
        """What is still held when the bars run out: a session in progress, or a coin position that outlives the day."""
        acct, tickers = self.account, self.tickers
        acct.carry = [{"ticker": tickers[j], "qty": round(acct.positions[tickers[j]].qty, 8), "avg_cost": round(acct.positions[tickers[j]].avg_cost, 6),
                       "peak": round(acct.positions[tickers[j]].peak, 6), "entry_date": str(acct.positions[tickers[j]].entry_date.date()),
                       "bars_held": last - since + 1,
                       **({"price": round(acct.last_px[tickers[j]], 6)} if tickers[j] in acct.last_px else {})} for j, since in sorted(self.held.items())]

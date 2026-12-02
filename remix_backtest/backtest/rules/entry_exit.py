"""execution.entry_exit: open a position when `entry` is true and a slot is free; close it on `exit`, a target, a stop,
a trailing stop or a time limit."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from remix_backtest.core import Account, Broker, Clock, Rule, priced

OPEN_PARAMS = ("fill", "slippage_bps", "max_positions", "gross", "sizing", "cash_per_trade", "fractional", "exit_next_open", "exit_same_close",
               "gap_below", "gap_above")
"""The parameters the open of a day needs: kept with a record's pending orders, so the next session's open can be
worked out from the record alone."""


def buy_budget(p: dict[str, Any], equity_now: float, cash0: float) -> float:
    """What one buy may spend before the cash on hand caps it (`sizing`):
    equal_slice: an equal slice of the current portfolio value, so gains are reinvested;
    fixed_cash:  `cash_per_trade` dollars, or an equal slice of the starting cash when it is not set;
    initial_slice: an equal slice of the starting cash, so gains accumulate as cash and are never put back to work."""
    max_pos = max(1, int(p["max_positions"]))
    sizing = p.get("sizing") or "equal_slice"
    if sizing == "fixed_cash":
        amt = p.get("cash_per_trade")
        return float(amt) if amt else cash0 * p["gross"] / max_pos
    if sizing == "initial_slice":
        return cash0 * p["gross"] / max_pos
    return equity_now * p["gross"] / max_pos


def open_orders(account: Account, broker: Broker, t: pd.Timestamp, opens: Any, prev_closes: Any, waiting: list[tuple[str, str, str]],
                p: dict[str, Any], cash0: float) -> None:
    """Everything execution.entry_exit does at a day's open: overnight-only holdings are sold, then the orders decided
    at the previous close are filled, sells before buys. A buy with a gap condition (`gap_below`, `gap_above`) is made
    only when the open stands that far from the previous close, and is dropped otherwise. One function, so the live
    picture of a session in progress makes the same trades the record will."""
    max_pos = int(p["max_positions"])
    # overnight-only rules: everything bought before today is sold at today's open, before any other fill
    if p.get("exit_next_open"):
        for tk, pos in list(account.positions.items()):
            px = float(opens.get(tk, math.nan))
            if pos.entry_date < t and priced(px):
                broker.sell(t, tk, px, f"exit: next open {px / pos.avg_cost - 1:+.1%}")
    sells = [o for o in waiting if o[1] == "sell"]
    buys = [o for o in waiting if o[1] == "buy"]
    for tk, _, reason in sells:
        if tk in account.positions:
            px = float(opens.get(tk, math.nan))
            if priced(px):
                broker.sell(t, tk, px, reason)
    if buys:
        below = abs(float(p["gap_below"])) if p.get("gap_below") else None
        above = abs(float(p["gap_above"])) if p.get("gap_above") else None
        slot_value = buy_budget(p, account.value(opens), cash0)
        for tk, _, reason in buys:
            if len(account.positions) >= max_pos or tk in account.positions:
                continue
            px = float(opens.get(tk, math.nan))
            if not priced(px):
                continue
            if below is not None or above is not None:
                prev = float(prev_closes.get(tk, math.nan)) if prev_closes is not None else math.nan
                if not priced(prev):
                    continue  # no previous close to measure the gap from: no trade
                gap = px / prev - 1.0
                if (below is not None and gap > -below) or (above is not None and gap < above):
                    continue  # it did not open far enough from yesterday's close: the order is dropped
                reason = f"{reason}, opened {gap:+.1%} from the previous close"
            broker.buy(t, tk, px, reason, spend=slot_value)


class EntryExit(Rule):
    """Exits are judged on closing prices: the `exit` signal first, then the target, the stop, the trailing stop and the
    time limit. What is decided at a close trades at that close (`fill: same_close`) or at the next open."""

    def __init__(self, clock: Clock, account: Account, broker: Broker, entry: pd.DataFrame | None, exit_: pd.DataFrame | None, p: dict[str, Any],
                 cash0: float, carried: dict[str, Any]) -> None:
        if entry is None:
            raise ValueError("execution.entry_exit needs an 'entry' input")
        self.clock, self.account, self.broker, self.entry, self.exit, self.p, self.cash0 = clock, account, broker, entry, exit_, p, cash0
        self.waiting: list[tuple[str, str, str]] = [tuple(o) for o in carried.get("orders") or []]  # (ticker, side, reason) decided at the previous close
        self.pos_of = {d: i for i, d in enumerate(clock.index)}
        self.max_pos = int(p["max_positions"])
        self.exit_next_open = bool(p.get("exit_next_open"))
        self.exit_same_close = bool(p.get("exit_same_close"))
        self.trail = p.get("trailing_stop")
        # the size is what counts: a stop of 0.05 and of -0.05 both sell at a 5% loss, a target of either sign at that gain
        self.take_profit = abs(float(p["take_profit"])) if p.get("take_profit") else None
        self.stop_loss = -abs(float(p["stop_loss"])) if p.get("stop_loss") else None

    def at_open(self, i: int) -> None:
        open_orders(self.account, self.broker, self.clock.index[i], self.clock.open(i), self.clock.close(i - 1) if i > 0 else None, self.waiting,
                    self.p, self.cash0)
        self.waiting = []

    def at_close(self, i: int, ends: bool) -> None:
        acct, broker, p, clock = self.account, self.broker, self.p, self.clock
        t, closes, exit_, entry = clock.index[i], clock.close(i), self.exit, self.entry
        # day trades: whatever was bought at this morning's open is sold at this close, before anything else is decided,
        # so its slot is free for tonight's signals and nothing is held overnight
        if self.exit_same_close:
            for tk, pos in list(acct.positions.items()):
                px = closes.get(tk)
                if priced(px):
                    broker.sell(t, tk, px, f"exit: same-day close {px / pos.avg_cost - 1:+.1%}")
        to_sell: list[tuple[str, str, str]] = []
        for tk, pos in list(acct.positions.items()):
            px = closes.get(tk)
            if not priced(px):
                continue  # no price today: nothing about this holding can be judged
            ret = px / pos.avg_cost - 1.0
            pos.saw(px)
            from_peak = px / pos.peak - 1.0
            held = i - (self.pos_of[pos.entry_date] if pos.entry_date in self.pos_of else int(clock.index.searchsorted(pos.entry_date)))
            reason = None
            if exit_ is not None and t in exit_.index and tk in exit_.columns and bool(exit_.at[t, tk]):
                reason = "exit: signal"
            elif self.take_profit is not None and ret >= self.take_profit:
                reason = f"exit: take profit {ret:+.1%}"
            elif self.stop_loss is not None and ret <= self.stop_loss:
                reason = f"exit: stop loss {ret:+.1%}"
            elif self.trail is not None and from_peak <= -float(self.trail):
                reason = f"exit: trailing stop {from_peak:+.1%} from its high ({ret:+.1%} overall)"
            elif p.get("max_hold_days") is not None and held >= p["max_hold_days"]:
                reason = f"exit: held {held} days"
            if reason:
                to_sell.append((tk, "sell", reason))
        selling = {o[0] for o in to_sell}
        free = self.max_pos - (len(acct.positions) - len(selling))
        to_buy: list[tuple[str, str, str]] = []
        if free > 0 and t in entry.index:
            row = entry.loc[t]
            candidates = [tk for tk, v in row.items() if bool(v) and tk not in acct.positions]
            for tk in sorted(candidates)[:free]:
                to_buy.append((tk, "buy", "entry: signal true"))
        if p["fill"] != "same_close":
            self.waiting = to_sell + to_buy
            return
        for tk, _, reason in to_sell:
            broker.sell(t, tk, closes[tk], reason)
        eq = acct.value(closes)
        for tk, _, reason in to_buy:
            px = closes.get(tk)
            if not priced(px) or len(acct.positions) >= self.max_pos:
                continue
            broker.buy(t, tk, px, reason, spend=buy_budget(p, eq, self.cash0))

    def finish(self, last: int) -> None:
        if self.p["fill"] == "next_open" or self.exit_next_open:
            # what the next open will do, as far as the last close knows: the live picture of the next session starts from it
            self.account.pending_orders = {"orders": [{"ticker": tk, "side": side, "reason": reason} for tk, side, reason in self.waiting],
                                           "params": {k: self.p.get(k) for k in OPEN_PARAMS}, "initial_cash": self.cash0}

    def pending(self) -> dict[str, Any]:
        return {"orders": [list(o) for o in self.waiting]}

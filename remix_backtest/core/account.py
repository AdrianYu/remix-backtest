"""The account: cash, holdings, and the record of everything that happened to them.

Nothing outside this file changes the cash or a holding. A trade arrives already priced (the broker's job) and is
applied here at average cost; a dividend and a deposit are applied here too. The account also keeps what the receipt
is built from: the trades, each ticker's realised profit, dividends received and running contribution, and each cost
paid, as its own line.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

NAN = float("nan")


def priced(price: float) -> bool:
    """Is this a price something can be valued or traded at? A missing, zero or negative one is not."""
    return price == price and price > 0


@dataclass
class Position:
    qty: float
    avg_cost: float
    entry_date: pd.Timestamp
    peak: float = 0.0  # the highest price seen since entry (starts at the fill price), for the trailing stop

    def saw(self, price: float) -> None:
        self.peak = max(self.peak, price)


@dataclass
class Account:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[dict[str, Any]] = field(default_factory=list)
    realized: dict[str, float] = field(default_factory=dict)  # per ticker, cumulative realised P&L of its sells
    sells: dict[str, list[float]] = field(default_factory=dict)  # per ticker, each sell's P&L (for win rates)
    contrib: dict[str, dict[pd.Timestamp, float]] = field(default_factory=dict)  # per ticker, its contribution to the portfolio's P&L at each close
    flows: list[tuple[pd.Timestamp, float]] = field(default_factory=list)  # new money added, by day
    last_px: dict[str, float] = field(default_factory=dict)  # per ticker, the last price it was valued at
    income: dict[str, float] = field(default_factory=dict)  # per ticker, cash dividends received so far
    payouts: list[dict[str, Any]] = field(default_factory=list)  # every dividend paid, for the receipt
    costs: dict[str, float] = field(default_factory=lambda: {"price_penalty": 0.0})  # dollars each kind of cost has taken so far
    refused: dict[str, str] = field(default_factory=dict)  # ticker -> why an order to buy it was not made
    phase: str = "close"  # where in the bar the trades being recorded are made: "open", "close", or "bar" (inside the day)
    pending_orders: dict[str, Any] | None = None  # what was decided at the last close for the next open (entry and exit rules)
    resume: dict[str, Any] | None = None  # how the account stands at the end of the run, to carry on from
    carry: list[dict[str, Any]] = field(default_factory=list)  # what a five-minute record still holds when its bars run out

    @property
    def penalty(self) -> float:
        """Dollars the price penalty has taken so far."""
        return self.costs["price_penalty"]

    # ---------------------------------------------------------------- value

    def observe(self, prices: Any) -> None:
        """These prices (a bar's opens, or its closes) have been seen: each holding that has one remembers it as its
        last price."""
        for t in self.positions:
            px = float(prices.get(t, NAN))
            if priced(px):
                self.last_px[t] = px

    def price_of(self, ticker: str, prices: Any) -> float:
        """What a holding is valued at: its price in `prices` (anything with `.get(ticker, default)`), or, when it has
        none there (missing, zero or negative), the last price seen for it since it was bought (the price it was bought
        at, to begin with), or its cost when the account was not told one. One
        rule, used for the account's value, each ticker's contribution and the open positions, so a gap in the data
        never reads as a loss and a recovery, and the three always agree."""
        px = float(prices.get(ticker, NAN))
        return px if priced(px) else self.last_px.get(ticker, self.positions[ticker].avg_cost)

    def value(self, prices: Any) -> float:
        """Cash plus every holding at `prices` (see `price_of`)."""
        total = self.cash
        for t, p in self.positions.items():
            total += p.qty * self.price_of(t, prices)
        return total

    # ---------------------------------------------------------------- what changes it

    def record(self, date: pd.Timestamp, ticker: str, side: str, qty: float, price: float, reason: str, time: str | None = None) -> bool:
        """Apply one trade, already priced, and write it down. Returns whether there was anything to apply."""
        if not qty > 0:
            return False
        value = qty * price
        pnl = None
        if side == "buy":
            pos = self.positions.get(ticker)
            if pos:
                new_qty = pos.qty + qty
                pos.avg_cost = (pos.avg_cost * pos.qty + price * qty) / new_qty
                pos.qty = new_qty
                pos.peak = max(pos.peak, price)
            else:
                self.positions[ticker] = Position(qty=qty, avg_cost=price, entry_date=date, peak=price)
            self.cash -= value
        else:
            pos = self.positions[ticker]
            pnl = (price - pos.avg_cost) * qty
            self.realized[ticker] = self.realized.get(ticker, 0.0) + pnl
            self.sells.setdefault(ticker, []).append(pnl)
            pos.qty -= qty
            if pos.qty <= 1e-9:
                del self.positions[ticker]
                self.last_px.pop(ticker, None)  # a price remembered for a holding is not kept for the next time it is held
            self.cash += value
        self.trades.append({
            "date": str(date.date()), "ticker": ticker, "side": side, "qty": round(qty, 6),
            "price": round(price, 4), "value": round(value, 2), "reason": reason, "at": self.phase,
            **({"pnl": round(pnl, 2)} if pnl is not None else {}),
            **({"time": time} if time is not None else {}),
        })
        return True

    def pay_dividends(self, t: pd.Timestamp, dividends: dict[pd.Timestamp, dict[str, float]] | None) -> None:
        """Before anything trades on day `t`: every share held coming into an ex-dividend day is paid its dividend in
        cash. A share bought on the ex-date itself is not entitled, and at this point of the day none has been. The cash
        sits in the account until the strategy's own rules spend it."""
        today = (dividends or {}).get(t)
        if not today:
            return
        for tk, per_share in today.items():
            pos = self.positions.get(tk)
            if pos is None or pos.qty <= 0:
                continue
            amount = pos.qty * per_share
            self.cash += amount
            self.income[tk] = self.income.get(tk, 0.0) + amount
            self.payouts.append({"date": str(t.date()), "ticker": tk, "per_share": round(per_share, 6), "qty": round(pos.qty, 6), "amount": round(amount, 2)})

    def deposit(self, t: pd.Timestamp, amount: float) -> None:
        """New money arrives (recurring purchases)."""
        self.cash += amount
        self.flows.append((t, amount))

    # ---------------------------------------------------------------- what the receipt reads

    def mark_contribution(self, date: pd.Timestamp, closes: Any) -> None:
        """Each ticker's contribution to the portfolio's P&L at this close: realised P&L of its sells so far, plus the
        unrealised P&L of what is still held, plus the dividends it paid. Average-cost accounting makes the
        contributions sum to the account's value minus the money put in, so this is a true breakdown of the shared
        pot, not a separate pot per stock."""
        for tk in sorted(set(self.realized) | set(self.positions) | set(self.income)):
            unreal = 0.0
            pos = self.positions.get(tk)
            if pos is not None:
                unreal = (self.price_of(tk, closes) - pos.avg_cost) * pos.qty
            self.contrib.setdefault(tk, {})[date] = self.realized.get(tk, 0.0) + unreal + self.income.get(tk, 0.0)

    def open_positions(self, date: pd.Timestamp, closes: Any) -> list[dict[str, Any]]:
        """Positions still held, marked at `closes`, so the record shows them next to the closed trades instead of
        hiding a losing holding behind an all-winning trade list."""
        out = []
        for tk, pos in sorted(self.positions.items()):
            px = self.price_of(tk, closes)
            out.append({"ticker": tk, "qty": round(pos.qty, 6), "avg_cost": round(pos.avg_cost, 4), "entry_date": str(pos.entry_date.date()),
                        "mark_date": str(date.date()), "mark_price": round(px, 4), "pnl": round((px - pos.avg_cost) * pos.qty, 2)})
        return out

    def attribution(self, open_positions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Per ticker, largest contribution first (ties by ticker): realised, unrealised, dividends received, total,
        number of sells, wins and win rate. The totals add up to the account's profit: price gains plus the cash
        dividends paid in."""
        unreal = {o["ticker"]: float(o["pnl"]) for o in open_positions}
        out = []
        for tk in set(self.realized) | set(unreal) | set(self.income):
            sells = self.sells.get(tk, [])
            wins = sum(1 for x in sells if x > 0)
            total = self.realized.get(tk, 0.0) + unreal.get(tk, 0.0) + self.income.get(tk, 0.0)
            out.append({"ticker": tk, "realized": round(self.realized.get(tk, 0.0), 2), "unrealized": round(unreal.get(tk, 0.0), 2),
                        "dividends": round(self.income.get(tk, 0.0), 2), "total": round(total, 2),
                        "sells": len(sells), "wins": wins, "win_rate": round(wins / len(sells), 4) if sells else None})
        return sorted(out, key=lambda a: (-a["total"], a["ticker"]))

    # ---------------------------------------------------------------- saving and carrying on

    @classmethod
    def restore(cls, state: dict[str, Any] | None, cash0: float) -> tuple["Account", dict[str, Any]]:
        """An account as a paper record left it at its last close, and what it had decided for the next open; or a
        new one with `cash0` when there is no state. Trades, dividends and deposits start empty: a continued run
        reports only what it adds."""
        if not state:
            return cls(cash=cash0), {}
        acct = cls(cash=float(state["cash"]))
        for h in state.get("positions") or []:
            acct.positions[h["ticker"]] = Position(qty=float(h["qty"]), avg_cost=float(h["avg_cost"]), entry_date=pd.Timestamp(h["entry_date"]), peak=float(h["peak"]))
        acct.last_px = {k: float(v) for k, v in (state.get("last_px") or {}).items() if k in acct.positions}
        acct.realized = {k: float(v) for k, v in (state.get("realized") or {}).items()}
        acct.income = {k: float(v) for k, v in (state.get("income") or {}).items()}
        return acct, dict(state.get("pending") or {})

    def snapshot(self, pending: dict[str, Any]) -> None:
        """Leave on the account how it stands now: cash, holdings, the last price each was valued at, each ticker's
        realised profit and dividends so far, and what was decided for the next open. Numbers are kept exactly, not
        rounded, so a run carried on from here makes the trades one unbroken run would."""
        self.resume = {
            "cash": self.cash,
            # in the order they were bought: the rules go through holdings in that order, and it decides who is sold first
            "positions": [{"ticker": tk, "qty": pos.qty, "avg_cost": pos.avg_cost, "entry_date": str(pos.entry_date.date()), "peak": pos.peak}
                          for tk, pos in self.positions.items()],
            "last_px": dict(self.last_px), "realized": dict(self.realized), "income": dict(self.income), "pending": pending,
        }

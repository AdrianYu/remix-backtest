"""From an order to a trade: at what price, how much of it, and what it cost.

A rule says what it wants (`Order`); the broker decides what it gets. Today that is one fill rule and one cost:

- an order fills in full at the price the rule's moment gives (an open, a close, a level inside a bar), provided there
  is a price: a missing, zero or negative price fills nothing;
- a buy worth less than half a cent is not made: after a buy that spends all the cash, what floating-point arithmetic
  leaves over is not money;
- every fill pays the price penalty (`PricePenalty`): a buy pays a little more than the price, a sell receives a
  little less. The dollars it took are kept on the account as their own line.

A buy sized in dollars is never larger than the cash on hand, and one sized in units is cut to the cash on hand when
the rule asks for that (`within_cash`), which every rule that sizes in units does. An order to buy something that
cannot be traded (an index, a bond yield) is refused and noted on the account.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from remix_backtest.core.account import Account
from remix_backtest.core.instruments import Instrument, instrument


MIN_BUY = 0.005
"""Dollars. A buy worth less than half a cent (which the record would show as $0.00) is not made."""


@dataclass(frozen=True)
class Order:
    """What a rule wants done now. A sell with no `qty` sells the whole holding. A buy is sized either in dollars
    (`spend`: as many units as that buys, penalty included, and never more than the cash on hand) or in units (`qty`,
    cut to what the cash on hand buys when `within_cash`)."""
    ticker: str
    side: str  # "buy" or "sell"
    reason: str
    qty: float | None = None
    spend: float | None = None
    within_cash: bool = False


class PricePenalty:
    """The one trading cost: every trade is made at a price slightly worse than the market's, by `bps` hundredths of a
    percent. It stands in for commissions, the bid-ask spread and moving the price."""

    def __init__(self, bps: float) -> None:
        self.rate = bps / 10_000.0

    def buy(self, price: float) -> float:
        return price * (1 + self.rate)

    def sell(self, price: float) -> float:
        return price * (1 - self.rate)

    def cost(self, qty: float, price: float) -> float:
        """What buying `qty` at `price` takes out of the account."""
        return qty * price * (1 + self.rate)

    def proceeds(self, qty: float, price: float) -> float:
        """What selling `qty` at `price` puts into the account."""
        return qty * price * (1 - self.rate)

    def taken(self, qty: float, price: float) -> float:
        """The dollars the penalty itself took on a trade of `qty` at `price`."""
        return qty * price * self.rate


class Broker:
    def __init__(self, account: Account, penalty: PricePenalty, fractional: bool = True,
                 instruments: Callable[[str], Instrument] = instrument) -> None:
        self.account, self.penalty, self.fractional, self.instruments = account, penalty, fractional, instruments

    def lot(self, qty: float) -> float:
        """A quantity as it can be traded: whole units unless fractions are allowed."""
        return qty if self.fractional else math.floor(qty + 1e-9)

    def submit(self, order: Order, price: float, when: pd.Timestamp, time: str | None = None) -> bool:
        """Fill `order` at the market price `price`, now. Returns whether a trade was made."""
        acct = self.account
        if order.side == "buy":
            what = self.instruments(order.ticker)
            if not what.tradable:  # noted whether or not there is a price, so the receipt always says why nothing was bought
                acct.refused.setdefault(order.ticker, what.why_not or "it cannot be traded")
                return False
        price = float(price)
        if price != price or price <= 0:
            return False  # no price: no trade
        if order.side == "buy":
            paid = self.penalty.buy(price)
            if order.spend is not None:
                qty = self.lot(min(order.spend, acct.cash) / paid)
            else:
                qty = order.qty
                if order.within_cash and self.penalty.cost(qty, price) > acct.cash:
                    qty = self.lot(max(acct.cash, 0.0) / paid)
            if not qty * paid >= MIN_BUY:
                return False  # nothing to buy it with: what is left after spending all the cash is arithmetic dust, not money
        else:
            pos = acct.positions.get(order.ticker)
            if pos is None:
                return False
            qty = pos.qty if order.qty is None else order.qty
            paid = self.penalty.sell(price)
        if not acct.record(when, order.ticker, order.side, qty, paid, order.reason, time=time):
            return False
        if order.ticker in acct.positions:
            acct.last_px[order.ticker] = price  # the market price it just traded at is the last price seen for it
        acct.costs["price_penalty"] += self.penalty.taken(qty, price)
        return True

    def buy(self, when: pd.Timestamp, ticker: str, price: float, reason: str, *, spend: float | None = None, qty: float | None = None,
            within_cash: bool = False, time: str | None = None) -> bool:
        return self.submit(Order(ticker, "buy", reason, qty=qty, spend=spend, within_cash=within_cash), price, when, time)

    def sell(self, when: pd.Timestamp, ticker: str, price: float, reason: str, *, qty: float | None = None, time: str | None = None) -> bool:
        return self.submit(Order(ticker, "sell", reason, qty=qty), price, when, time)

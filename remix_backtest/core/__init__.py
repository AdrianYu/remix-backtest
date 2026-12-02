"""The simulation core: the part of a backtest that moves money.

A strategy's execution rule (remix_backtest.backtest.rules) reads the account and each bar and places orders. It never
touches cash or holdings itself. Three things here do that, and every execution style, on every size of bar, shares
them:

- `Instrument`: what a ticker is, as far as trading it goes (instruments.py);
- `Broker`: turns an order into a trade at a price, with its costs (broker.py);
- `Account`: the cash, the holdings and the record of everything that happened to them (account.py).

`run` (loop.py) is the one clock: it walks the bars in order and gives the rule its turn at each bar's open, inside the
bar, and at its close (clock.py describes a bar).
"""
from remix_backtest.core.account import Account, Position, priced
from remix_backtest.core.broker import Broker, Order, PricePenalty
from remix_backtest.core.clock import Clock, Quotes
from remix_backtest.core.instruments import Instrument, instrument
from remix_backtest.core.loop import Rule, run

__all__ = ["Account", "Broker", "Clock", "Instrument", "Order", "Position", "PricePenalty", "Quotes", "Rule", "instrument", "priced", "run"]

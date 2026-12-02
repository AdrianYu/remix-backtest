"""Run one simple strategy through backtrader, a second backtest engine, for tests/test_crosscheck_second_engine.py.

backtrader is GPL-3.0, so it stays a test-time tool: it is never a dependency of this package and is never imported by
the package or by the test process. The test runs this script in a separate process:

    python backtrader_runner.py <spec.json> <out.json>

`spec.json` holds the strategy description and, for each ticker, a CSV of the daily bars (date, open, high, low, close,
volume) exactly as this package's provider returned them for the backtest, warm-up days included. `out.json` receives
the trades and the account value at each simulated close.

The strategy description (all keys required unless noted):

    rule           "hold" (always wants to be in) or "sma" (in while the close is above its `sma_period`-day average,
                   out while it is below)
    sma_period     the average's length, for "sma"
    stop_loss      optional: sell when the close is this fraction or more below the average cost (judged at the close)
    fill           "same_close" (trade at the close the rule decides on) or "next_open" (at the next bar's open)
    start          the first simulated day; earlier bars only warm up the indicators
    initial_cash   starting cash
    rate           the price penalty as a fraction: a buy pays price x (1 + rate), a sell receives price x (1 - rate)
    max_positions  positions held at most
    sizing         "equal_slice" (account value / max_positions) or "fixed_cash" (`cash_per_trade` dollars)
    fractional     whole shares only when false

How the backtest engine's rules map onto backtrader (the conventions the comparison depends on):

- Decisions are made in `next()`, which backtrader calls once a bar is complete, so a rule sees the close of the bar it
  decides on and nothing later. That is the engine's "decide at the close of day t with data up to t".
- `same_close` uses backtrader's cheat-on-close (`coc`): a market order placed in `next()` fills at that same bar's
  close. backtrader applies the fill during its broker pass of the following bar (with the earlier bar's date and close),
  so the broker value read in `next()` on the decision day does not yet show that day's trades. The runner therefore
  values such a day on the following bar, once its fills are in: the broker's cash plus each position at the earlier
  bar's close. The last bar is valued from the broker after the run; orders placed at the last close would never fill
  in backtrader, so they are counted in the output (`unfilled`) for the test to see.
- `next_open` uses backtrader's cheat-on-open (`coo`): `next_open()` runs at the start of the bar, before the broker
  fills anything, with that bar's open known, and a market order placed there fills at that same open. The engine also
  sizes a next-open buy with the opening price, which a plain market order placed at the previous close cannot do; that
  is why the orders are placed in `next_open()` and not in `next()`.
- The price penalty is backtrader's percentage slippage on market fills (`slip_perc`, `slip_open=True`) with
  `slip_out=True`, so a slipped price may lie outside the bar's high-low range (without it, a buy at a close that equals
  the high would be capped at the high). The fill price is then price x (1 +/- rate), the cash moved is quantity x that
  price and the position's average cost includes the penalty: arithmetically the engine's penalty. There is no
  commission.
- Sizing follows the engine's documented rule: a buy spends min(budget, cash on hand) / (price x (1 + rate)) shares,
  rounded down to whole shares with `fractional` false. The runner tracks the cash a day's earlier fills leave (a sell's
  proceeds, an earlier buy's cost) because backtrader's broker applies them only when it executes.
- Exits are judged before entries at each close, going through the holdings in the order they were bought (so two
  sells on one day are listed in the engine's order); a ticker being sold is not bought back at the same close; with more
  entry candidates than free slots the alphabetically first are taken. Stops are judged on the close against the average
  cost, like the engine's daily stops, not with resting stop orders.
"""
from __future__ import annotations

import json
import math
import sys

import backtrader as bt
import pandas as pd


def whole(qty: float) -> float:
    """The engine's rounding to whole shares: down, after a tolerance of a billionth of a share for float noise."""
    return float(math.floor(qty + 1e-9))


class Rule(bt.Strategy):
    params = (("spec", None),)

    def __init__(self) -> None:
        sp = self.p.spec
        self.sp = sp
        self.start_day = pd.Timestamp(sp["start"]).date()
        self.rate = float(sp["rate"])
        self.by_name = {d._name: d for d in self.datas}
        self.names = sorted(self.by_name)
        self.sma = {n: bt.indicators.SimpleMovingAverage(d.close, period=int(sp["sma_period"])) for n, d in self.by_name.items()} if sp["rule"] == "sma" else {}
        self.waiting: list[tuple[str, str]] = []  # (ticker, side) decided at a close, for the next open
        self.values: list[dict] = []
        self.trades: list[dict] = []
        self.pending_value_day = None  # a same-close day whose value is read once its fills are in
        self.held_order: list[str] = []  # holdings in the order they were bought: the engine goes through them in that order

    # ---------------------------------------------------------------- what the rule wants at a close
    def decide(self) -> tuple[list[str], list[str]]:
        held = list(self.held_order)
        sells = []
        for n in held:
            d, pos = self.by_name[n], self.getposition(self.by_name[n])
            close = float(d.close[0])
            out = self.sp["rule"] == "sma" and close < float(self.sma[n][0])
            stop = self.sp.get("stop_loss")
            if not out and stop is not None and close / pos.price - 1.0 <= -abs(float(stop)):
                out = True
            if out:
                sells.append(n)
        free = int(self.sp["max_positions"]) - (len(held) - len(sells))
        wants = [n for n in self.names if n not in held and (self.sp["rule"] == "hold" or float(self.by_name[n].close[0]) > float(self.sma[n][0]))]
        return sells, wants[:max(free, 0)]

    def budget(self, value: float) -> float:
        if self.sp["sizing"] == "fixed_cash":
            return float(self.sp["cash_per_trade"])
        return value / int(self.sp["max_positions"])

    def size(self, budget: float, cash: float, price: float) -> float:
        qty = min(budget, cash) / (price * (1 + self.rate))
        return qty if self.sp["fractional"] else whole(qty)

    def trade_many(self, sells: list[str], buys: list[str], price_of) -> None:
        """Place today's sells, then the buys sized on the cash and value the sells leave, at `price_of(data)`."""
        cash = self.broker.getcash()
        held = {n: self.getposition(self.by_name[n]).size for n in self.held_order}
        for n in sells:
            d = self.by_name[n]
            self.sell(data=d, size=held[n])
            cash += held.pop(n) * price_of(d) * (1 - self.rate)
        value = cash + sum(q * price_of(self.by_name[n]) for n, q in held.items())
        slot = self.budget(value)
        for n in buys:
            if len(held) >= int(self.sp["max_positions"]) or n in held:
                continue
            d = self.by_name[n]
            px = price_of(d)
            qty = self.size(slot, cash, px)
            if qty <= 0:
                continue
            self.buy(data=d, size=qty)
            cash -= qty * px * (1 + self.rate)
            held[n] = qty

    # ---------------------------------------------------------------- backtrader's hooks
    def today(self):
        return self.datas[0].datetime.date(0)

    def next_open(self) -> None:
        if self.sp["fill"] == "next_open" and self.waiting:
            sells = [n for n, side in self.waiting if side == "sell"]
            buys = [n for n, side in self.waiting if side == "buy"]
            self.waiting = []
            self.trade_many(sells, buys, lambda d: float(d.open[0]))

    def next(self) -> None:
        if self.pending_value_day is not None:  # the previous close's fills are in now: value that day at its own closes
            value = self.broker.getcash() + sum(self.getposition(d).size * float(d.close[-1]) for d in self.datas)
            self.values.append({"date": str(self.pending_value_day), "value": value})
            self.pending_value_day = None
        if self.today() < self.start_day:
            return  # warm-up bars: indicators fill, nothing is decided
        sells, buys = self.decide()
        if self.sp["fill"] == "same_close":
            self.trade_many(sells, buys, lambda d: float(d.close[0]))
            self.pending_value_day = self.today()
        else:
            self.waiting = [(n, "sell") for n in sells] + [(n, "buy") for n in buys]
            self.values.append({"date": str(self.today()), "value": self.broker.getvalue()})

    def notify_order(self, order) -> None:
        if order.status == order.Completed:
            ex = order.executed
            name = order.data._name
            if order.isbuy() and name not in self.held_order:
                self.held_order.append(name)
            elif not order.isbuy() and self.getposition(order.data).size == 0:
                self.held_order.remove(name)
            self.trades.append({"date": str(bt.num2date(ex.dt).date()), "ticker": order.data._name, "side": "buy" if order.isbuy() else "sell",
                                "qty": abs(ex.size), "price": ex.price})
        elif order.status in (order.Margin, order.Rejected, order.Canceled):
            raise RuntimeError(f"backtrader refused an order: {order.data._name} {order.getstatusname()} size {order.created.size}")


def main(spec_path: str, out_path: str) -> None:
    with open(spec_path) as f:
        sp = json.load(f)
    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=sp["fill"] == "next_open")
    cerebro.broker.setcash(float(sp["initial_cash"]))
    cerebro.broker.set_coc(sp["fill"] == "same_close")
    cerebro.broker.set_coo(sp["fill"] == "next_open")
    if float(sp["rate"]):
        cerebro.broker.set_slippage_perc(float(sp["rate"]), slip_open=True, slip_limit=True, slip_match=True, slip_out=True)
    for name, path in sorted(sp["bars"].items()):
        df = pd.read_csv(path, index_col="date", parse_dates=["date"])
        cerebro.adddata(bt.feeds.PandasData(dataname=df, openinterest=None), name=name)
    cerebro.addstrategy(Rule, spec=sp)
    strat = cerebro.run(runonce=False)[0]
    if strat.pending_value_day is not None:  # the last bar's close fills were applied after its next()
        strat.values.append({"date": str(strat.pending_value_day), "value": cerebro.broker.getvalue()})
    unfilled = sum(1 for o in cerebro.broker.orders if o.alive())
    with open(out_path, "w") as f:
        json.dump({"engine": "backtrader " + bt.__version__, "trades": strat.trades, "values": strat.values, "unfilled": unfilled}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

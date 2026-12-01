"""Execution operators: terminal nodes. They do no computation; the backtester
reads their params and inputs to simulate trading.

Three archetypes:
- execution.rebalance   : trade to target weights on a schedule (rotation strategies)
- execution.entry_exit  : open on entry signal, close on exit signal, take-profit,
                          stop-loss or max hold (trade-based strategies)
- execution.accumulate  : put new money in on a schedule and buy with it (recurring purchases)
"""
from __future__ import annotations

from typing import Any

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType

FILL_PARAMS = {
    "fill": ParamSpec("enum", default="same_close", choices=["same_close", "next_open"],
                      doc="same_close: buy or sell at the closing price of the day the rule fires, what a market-on-close order gets (the default). "
                          "next_open: at the next day's opening price"),
    "slippage_bps": ParamSpec("float", default=5.0, min=0, max=200, doc="A small price penalty on every trade, in hundredths of a percent (5 = 0.05%), standing in for real-world costs"),
    "fractional": ParamSpec("bool", default=True, doc="Allow fractional shares"),
}


def _passthrough(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> dict[str, Any]:
    return {"inputs": inputs, "params": params}


def _fill_words(p: dict[str, Any]) -> str:
    fill = p.get("fill", "same_close")
    pen = float(p.get("slippage_bps", 5.0)) / 100.0
    where = "at that day's closing price" if fill == "same_close" else "at the next morning's opening price"
    return f"trades {where}, each trade paying a small {pen:g}% price penalty"


def _describe_rebalance(p: dict[str, Any]) -> str:
    if p.get("rebalance") == "on_change":
        return f"trades to the target weights only on the days they change, letting the holdings drift in between, and {_fill_words(p)}"
    return f"rebalances {p.get('rebalance', 'monthly')} to the target weights, and {_fill_words(p)}"


def _describe_entry_exit(p: dict[str, Any]) -> str:
    parts = [f"holds up to {p.get('max_positions', 5)} positions"]
    sizing = p.get("sizing", "equal_slice")
    if sizing == "fixed_cash":
        amt = p.get("cash_per_trade")
        parts.append(f"spends {('$' + format(amt, ',.0f')) if amt else 'an equal share of the starting cash'} per buy")
    elif sizing == "initial_slice":
        parts.append("sizes each buy from the starting cash, so gains stay in cash")
    else:
        parts.append("sizes each buy as an equal slice of the current portfolio value")
    exits = []
    if p.get("take_profit") is not None:
        exits.append(f"+{abs(p['take_profit']):.1%} gain")
    if p.get("stop_loss") is not None:
        exits.append(f"-{abs(p['stop_loss']):.1%} loss")
    if p.get("trailing_stop") is not None:
        exits.append(f"a fall of {p['trailing_stop']:.1%} from its highest close since buying")
    if p.get("max_hold_days") is not None:
        exits.append(f"{p['max_hold_days']} days held")
    if p.get("exit_next_open"):
        parts.append("sells everything at the next morning's opening price, so it only ever holds overnight")
    if p.get("gap_below"):
        parts.append(f"buys only when the price opens at least {abs(p['gap_below']):.1%} below the previous day's close")
    if p.get("gap_above"):
        parts.append(f"buys only when the price opens at least {abs(p['gap_above']):.1%} above the previous day's close")
    if p.get("exit_same_close"):
        parts.append("sells everything at the close of the day it was bought, so it holds through the trading day and never overnight")
    if exits:
        parts.append("exits at " + " or ".join(exits) + ", whichever comes first")
    parts.append(_fill_words(p))
    return ", ".join(parts)


operator(
    "execution.rebalance",
    category="execution",
    title="Rebalance to weights",
    doc="On each rebalance date, trades the portfolio to the target weights.",
    inputs={"weights": DataType.WEIGHTS},
    output=DataType.ORDERS,
    params={
        "rebalance": ParamSpec("enum", default="monthly", choices=["daily", "weekly", "monthly", "on_change"],
                               doc="When to trade back to the weights: every day, week or month, or on_change, only on days the weights themselves change (a copy of an investor's filings trades when a new filing appears and otherwise lets the holdings drift)"),
        **FILL_PARAMS,
    },
    describe=_describe_rebalance,
)(_passthrough)


operator(
    "execution.entry_exit",
    category="execution",
    title="Entry and exit rules",
    doc="Opens a position when `entry` is true and a slot is free; closes on `exit`, take-profit, stop-loss, trailing stop or max hold, at the same day's close with exit_same_close (a day trade), or at the next morning's open with exit_next_open.",
    inputs={"entry": DataType.MASK, "exit": DataType.MASK},
    output=DataType.ORDERS,
    params={
        "max_positions": ParamSpec("int", default=5, min=1, max=100),
        "take_profit": ParamSpec("float", default=None, doc="Close when up this fraction, e.g. 0.04 for +4%. The size is what counts: -0.04 means the same. Omit to disable"),
        "stop_loss": ParamSpec("float", default=None, doc="Close when down this fraction, e.g. -0.02 for a 2% loss. The size is what counts: 0.02 means the same. Omit to disable"),
        "max_hold_days": ParamSpec("int", default=None, min=1, doc="Force close after this many trading days"),
        "trailing_stop": ParamSpec("float", default=None, min=0.001, max=0.95, doc="Close when the price has fallen this fraction below its highest close since the buy, e.g. 0.08 for 8%. Measured on closing prices. Omit to disable"),
        "exit_next_open": ParamSpec("bool", default=False, doc="Sell every position at the next morning's opening price, the day after it was bought (an overnight-only rule). Other exits still apply at the close of the buy day"),
        "exit_same_close": ParamSpec("bool", default=False, doc="Day trade: sell every position at the close of the day it was bought. With fill next_open, the rule fires at one close, "
                                                                "buys at the next morning's open and sells at that day's close, so nothing is held overnight. Needs fill: next_open"),
        "gap_below": ParamSpec("float", default=None, min=0.0, max=0.5, doc="Buy at the open only when it opens at least this far BELOW the previous close "
                                                                        "(0.01 = 1% lower): a gap down. The order is dropped otherwise. Needs fill: next_open"),
        "gap_above": ParamSpec("float", default=None, min=0.0, max=0.5, doc="Buy at the open only when it opens at least this far ABOVE the previous close "
                                                                        "(0.01 = 1% higher): a gap up. The order is dropped otherwise. Needs fill: next_open"),
        "gross": ParamSpec("float", default=1.0, min=0.0, max=1.0, doc="Total exposure when all slots are full"),
        "sizing": ParamSpec("enum", default="equal_slice", choices=["equal_slice", "fixed_cash", "initial_slice"],
                            doc="How much each buy spends: equal_slice = current portfolio value × gross / max_positions (gains reinvested); "
                                "fixed_cash = cash_per_trade per buy; initial_slice = starting cash × gross / max_positions (gains stay in cash)"),
        "cash_per_trade": ParamSpec("float", default=None, min=1, doc="Dollars per buy when sizing is fixed_cash; omit to use starting cash / max_positions"),
        **FILL_PARAMS,
    },
    describe=_describe_entry_exit,
)(_passthrough)

EVERY_WORDS = {"weekly": "every week", "every_2_weeks": "every two weeks", "monthly": "every month"}


def _describe_accumulate(p: dict[str, Any]) -> str:
    amt = float(p.get("amount", 500.0))
    every = EVERY_WORDS.get(p.get("every", "weekly"), p.get("every", "weekly"))
    return (f"starts by investing the starting cash, then adds ${amt:,.0f} of new money {every} (more or less when a scale input is "
            f"connected) and buys with it, split by the weights; anything sold on a sell signal waits as cash for the next buy; {_fill_words(p)}")


operator(
    "execution.accumulate",
    category="execution",
    title="Recurring purchases",
    doc="Regular buying with new money: the starting cash is invested on the first day, then `amount` dollars of new money arrive "
        "on each scheduled day (`every`) and are spent, together with any idle cash, on the tickers in `weights`, split by weight. "
        "Nothing is sold to rebalance. Optional `scale` (a series) multiplies each scheduled amount, for 'buy twice as much when…' "
        "rules (transform.tiers builds one); optional `sell` (a mask): while it is on for a ticker, that ticker is sold and not bought, and the cash waits for the next scheduled buy. "
        "When the weights are all zero on a scheduled day the new money waits as cash. Returns are reported two ways: time-weighted "
        "(new money does not count as gain, comparable with any other strategy) and profit on the money put in.",
    inputs={"weights": DataType.WEIGHTS, "scale": DataType.SERIES, "sell": DataType.MASK},
    output=DataType.ORDERS,
    params={
        "amount": ParamSpec("float", default=500.0, min=1.0, doc="Dollars of new money per scheduled buy"),
        "every": ParamSpec("enum", default="weekly", choices=["weekly", "every_2_weeks", "monthly"], doc="How often new money arrives: the first trading day of each week, every second week, or each month"),
        "max_scale": ParamSpec("float", default=5.0, min=0.0, max=20.0, doc="Upper limit on the scale input, so a bad signal cannot multiply a buy without bound"),
        **FILL_PARAMS,
    },
    describe=_describe_accumulate,
)(_passthrough)

def _describe_intraday(p: dict[str, Any]) -> str:
    parts = [f"holds up to {p.get('max_positions', 1)} position{'s' if p.get('max_positions', 1) != 1 else ''} at a time",
             "buys at the opening price of the 5-minute bar after its rule fires"]
    per_day = p.get("entries_per_day", 1)
    parts.append("buys each ticker at most once a day" if per_day == 1 else f"buys each ticker at most {per_day} times a day")
    window = []
    if p.get("no_entries_before"):
        window.append(f"not before {p['no_entries_before']}")
    if p.get("no_entries_after"):
        window.append(f"not after {p['no_entries_after']}")
    clock = p.get("_clock", "New York time")
    if window:
        parts.append("makes new buys " + " and ".join(window) + f" {clock}")
    exits = []
    if p.get("take_profit") is not None:
        exits.append(f"a +{abs(p['take_profit']):.1%} gain")
    if p.get("stop_loss") is not None:
        exits.append(f"a -{abs(p['stop_loss']):.1%} loss")
    if p.get("trailing_stop") is not None:
        exits.append(f"a fall of {p['trailing_stop']:.1%} from its highest price since buying")
    if p.get("max_hold_bars") is not None:
        exits.append(f"{p['max_hold_bars'] * 5} minutes held")
    if exits:
        parts.append("sells at " + " or ".join(exits) + ", whichever comes first, checked inside every bar with the loss taken first when both are possible")
    flat = p.get("flat_by", "16:00")
    if p.get("_market") == "coins":
        parts.append(f"sells whatever it still holds at {flat} {clock} each day" if flat
                     else "holds a position, across days if need be, until one of those exits: coins never close, so nothing forces a sale")
    else:
        parts.append("sells whatever it still holds at the close, so nothing is held overnight" if flat == "16:00"
                     else f"sells whatever it still holds at {flat} {clock}, so nothing is held overnight")
    parts.append(f"each trade paying a small {p.get('slippage_bps', 5.0) / 100:.2f}% price penalty")
    return ", ".join(parts)


@operator(
    "execution.intraday",
    category="execution",
    title="Trade during the day",
    doc="For 5-minute strategies only. Opens a position at the open of the bar after `entry` is true, when a slot is free; closes it at the "
        "open of the bar after `exit` is true, at a take-profit, stop-loss or trailing stop reached inside a bar, after max_hold_bars, "
        "and always by `flat_by`, so nothing is held overnight. Inside one bar a stop is taken before a target; a price that jumps "
        "through a stop sells at the bar's open. Coins trade around the clock on UTC time and have no close: for them flat_by and "
        "no_entries_after are off unless set, and a position is held across days until one of its exits.",
    inputs={"entry": DataType.MASK, "exit": DataType.MASK},
    output=DataType.ORDERS,
    params={
        "max_positions": ParamSpec("int", default=1, min=1, max=10, doc="Positions held at once; each gets an equal slice"),
        "entries_per_day": ParamSpec("int", default=1, min=1, max=20, doc="How many times a day one ticker may be bought. 1 stops a rule that flickers from trading all day"),
        "no_entries_before": ParamSpec("string", default=None, doc="No new buys before this New York time, e.g. 10:00"),
        "no_entries_after": ParamSpec("string", default="15:30", doc="No new buys after this New York time"),
        "flat_by": ParamSpec("string", default="16:00", doc="Everything still held is sold at the close of the bar ending at this New York time; 16:00 is the closing bell"),
        "take_profit": ParamSpec("float", default=None, doc="Sell at this gain from the buy price, e.g. 0.01 for +1%, reached inside a bar"),
        "stop_loss": ParamSpec("float", default=None, doc="Sell at this loss from the buy price, e.g. 0.005 for -0.5% (the size is what counts)"),
        "trailing_stop": ParamSpec("float", default=None, min=0.0005, max=0.5, doc="Sell after a fall of this fraction from the highest price since buying"),
        "max_hold_bars": ParamSpec("int", default=None, min=1, max=2016, doc="Sell after this many 5-minute bars (6 = half an hour, 12 = an hour; for coins 288 = a day)"),
        "gross": ParamSpec("float", default=1.0, min=0.0, max=1.0, doc="Total exposure when all slots are full"),
        "sizing": ParamSpec("enum", default="equal_slice", choices=["equal_slice", "fixed_cash", "initial_slice"],
                            doc="equal_slice: each buy is an equal slice of the current portfolio value. fixed_cash: `cash_per_trade` dollars. "
                                "initial_slice: an equal slice of the starting cash"),
        "cash_per_trade": ParamSpec("float", default=None, min=1.0, doc="Dollars per buy when sizing is fixed_cash"),
        "slippage_bps": FILL_PARAMS["slippage_bps"],
        "fractional": FILL_PARAMS["fractional"],
    },
    describe=_describe_intraday,
)
def intraday(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> dict[str, Any]:
    return _passthrough(inputs, params, ctx)


OPTIONAL_INPUTS = {"execution.entry_exit": {"exit"}, "execution.accumulate": {"scale", "sell"}, "source.prices": {"universe"}, "source.volume": {"universe"},
                   "execution.intraday": {"exit"}, "source.daily": {"universe"}, "session.time_between": {"universe"}, "session.opening_range": {"universe"},
                   "session.vwap": {"universe"}, "session.day_open": {"universe"}, "session.high_low": {"universe"}}
"""Input ports that may be left unconnected."""

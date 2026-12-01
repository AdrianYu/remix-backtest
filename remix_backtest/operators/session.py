"""Operators for strategies on five-minute bars: what time it is, what the session has done so
far, and what was known at yesterday's close. They work only in a strategy whose `bar` is "5m".

Everything here is known when the bar it is stamped on has finished: a value at the 10:00 bar uses prices up to 10:05
and nothing later. Daily information enters through `source.daily` alone, and it always hands over what was known at
the previous day's close, so a rule cannot see today's close during the day.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.data.intraday import BAR_MINUTES, SESSION_BARS, minutes_of, parse_clock
from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.operators.sources import PRICE_FIELDS, _apply_universe
from remix_backtest.schema import DataType

_UNIVERSE = {"universe": DataType.MASK}
_SIDE = {"side": ParamSpec("enum", default="high", choices=["high", "low"], doc="The highest price or the lowest")}


def _need_bars(ctx: EvalContext, op: str) -> None:
    if getattr(ctx, "bar", "1d") != "5m":
        raise ValueError(f"{op} works only in a 5-minute strategy (bar: 5m)")


def _day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index).normalize()


@operator(
    "session.time_between",
    category="session",
    title="Time of day",
    doc="True for bars that start at or after `start` and before `end` (24-hour HH:MM; New York time for stocks, UTC for coins). 5-minute strategies only. "
        "Use it to keep a rule to part of the day, e.g. 09:35 to 11:00 for the first hour and a half.",
    inputs=_UNIVERSE,
    output=DataType.MASK,
    params={"start": ParamSpec("string", default="09:30", doc="First bar included, e.g. 10:00"),
            "end": ParamSpec("string", default="16:00", doc="First bar NOT included, e.g. 11:30; 16:00 means to the close")},
    describe=lambda p: f"looks only at bars from {p.get('start', '09:30')} to {p.get('end', '16:00')} New York time",
)
def time_between(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    _need_bars(ctx, "session.time_between")
    market = getattr(ctx, "market", "stocks")
    lo, hi = parse_clock(params["start"], market), parse_clock(params["end"], market)
    frame = _apply_universe(ctx.field("close"), inputs.get("universe"), ctx.tickers)
    m = minutes_of(pd.DatetimeIndex(frame.index))
    inside = (m >= lo) & (m < hi)
    return pd.DataFrame(np.repeat(inside[:, None], frame.shape[1], axis=1), index=frame.index, columns=frame.columns) & frame.notna()


@operator(
    "session.opening_range",
    category="session",
    title="Opening range",
    doc="The highest high (side: high) or lowest low (side: low) of the first `minutes` of today's session. It has no value until "
        "those minutes have passed, then stays fixed for the rest of the day. 5-minute strategies only. A close above the "
        "opening range's high is the classic opening-range breakout.",
    inputs=_UNIVERSE,
    output=DataType.PANEL,
    params={"minutes": ParamSpec("int", default=30, min=5, max=195, doc="Length of the opening range in minutes, a multiple of 5 (30 = 09:30 to 10:00)"), **_SIDE},
    describe=lambda p: f"takes the {p.get('side', 'high')} of the first {p.get('minutes', 30)} minutes of each day",
)
def opening_range(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    _need_bars(ctx, "session.opening_range")
    n = max(1, int(params["minutes"]) // BAR_MINUTES)
    side = params["side"]
    frame = _apply_universe(ctx.field(side), inputs.get("universe"), ctx.tickers)
    day = _day(frame.index)
    k = pd.Series(np.arange(len(frame)), index=frame.index).groupby(day).cumcount().to_numpy()  # 0 for a day's first bar
    in_range = np.broadcast_to(k[:, None] < n, frame.shape)
    level = frame.where(in_range).groupby(day).transform("max" if side == "high" else "min")
    return level.where(~in_range)  # known once the last bar of the range has finished


@operator(
    "session.vwap",
    category="session",
    title="Today's average price paid (VWAP)",
    doc="The volume-weighted average price of today's session so far: each bar's typical price (high + low + close) / 3 weighted by "
        "its volume, starting again every morning. 5-minute strategies only. Price above it means buyers today are, on average, in profit.",
    inputs=_UNIVERSE,
    output=DataType.PANEL,
    describe=lambda p: "takes the day's volume-weighted average price so far",
)
def vwap(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    _need_bars(ctx, "session.vwap")
    u = inputs.get("universe")
    typical = (_apply_universe(ctx.field("high"), u, ctx.tickers) + _apply_universe(ctx.field("low"), u, ctx.tickers)
               + _apply_universe(ctx.field("close"), u, ctx.tickers)) / 3.0
    volume = _apply_universe(ctx.field("volume"), u, ctx.tickers).fillna(0.0)
    day = _day(typical.index)
    paid = (typical * volume).fillna(0.0).groupby(day).cumsum()
    traded = volume.groupby(day).cumsum()
    return (paid / traded.where(traded > 0)).where(typical.notna())


@operator(
    "session.day_open",
    category="session",
    title="Today's opening price",
    doc="The price of today's first trade of the session (the 09:30 bar's open), the same for every bar of the day. 5-minute strategies only.",
    inputs=_UNIVERSE,
    output=DataType.PANEL,
    describe=lambda p: "takes the day's opening price",
)
def day_open(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    _need_bars(ctx, "session.day_open")
    frame = _apply_universe(ctx.field("open"), inputs.get("universe"), ctx.tickers)
    return frame.groupby(_day(frame.index)).transform("first").where(frame.notna())


@operator(
    "session.high_low",
    category="session",
    title="Today's high or low so far",
    doc="The highest high (side: high) or lowest low (side: low) of today's session BEFORE the current bar; no value in the day's "
        "first bar. 5-minute strategies only. A close above it is a new high for the day.",
    inputs=_UNIVERSE,
    output=DataType.PANEL,
    params=dict(_SIDE),
    describe=lambda p: f"takes the day's {p.get('side', 'high')} so far",
)
def high_low(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    _need_bars(ctx, "session.high_low")
    side = params["side"]
    frame = _apply_universe(ctx.field(side), inputs.get("universe"), ctx.tickers)
    day = _day(frame.index)
    running = frame.groupby(day).cummax() if side == "high" else frame.groupby(day).cummin()
    return running.groupby(day).shift(1)


DAILY_STATS = ["value", "average", "highest", "lowest", "change"]


@operator(
    "source.daily",
    category="source",
    title="Yesterday's daily figure",
    doc="Daily information inside a 5-minute strategy, always as it stood at the PREVIOUS day's close and held all of today, so a rule "
        "cannot see today's close during the day. `field` is the daily open, high, low, close or volume (read off the 5-minute bars "
        "themselves). `stat`: value (the figure `days` days ago; days 1 = yesterday), average / highest / lowest (over the last `days` days "
        "ending yesterday), change (yesterday's figure against the one `days` days before it, as a fraction). "
        "Yesterday's close: field close, stat value, days 1. A 200-day average of the close: stat average, days 200.",
    inputs=_UNIVERSE,
    output=DataType.PANEL,
    params={"field": ParamSpec("enum", default="close", choices=PRICE_FIELDS, doc="Which daily figure"),
            "stat": ParamSpec("enum", default="value", choices=DAILY_STATS, doc="What to take of it"),
            "days": ParamSpec("int", default=1, min=1, max=250, doc="How many trading days back or over")},
    describe=lambda p: {
        "value": f"takes the daily {p.get('field', 'close')} of {'the previous day' if p.get('days', 1) == 1 else str(p.get('days', 1)) + ' days earlier'}",
        "average": f"takes the average daily {p.get('field', 'close')} of the {p.get('days', 1)} days before today",
        "highest": f"takes the highest daily {p.get('field', 'close')} of the {p.get('days', 1)} days before today",
        "lowest": f"takes the lowest daily {p.get('field', 'close')} of the {p.get('days', 1)} days before today",
        "change": f"takes the change in the daily {p.get('field', 'close')} over the {p.get('days', 1)} days up to the previous close",
    }[p.get("stat", "value")],
)
def daily(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    _need_bars(ctx, "source.daily")
    frame = _apply_universe(ctx.field("close"), inputs.get("universe"), ctx.tickers)
    d = ctx.daily()[params["field"]][list(frame.columns)]
    n, stat = int(params["days"]), params["stat"]
    if stat == "value":
        known = d.shift(n)
    elif stat == "average":
        known = d.rolling(n, min_periods=n).mean().shift(1)
    elif stat == "highest":
        known = d.rolling(n, min_periods=n).max().shift(1)
    elif stat == "lowest":
        known = d.rolling(n, min_periods=n).min().shift(1)
    else:
        known = (d / d.shift(n) - 1.0).shift(1)
    out = known.reindex(_day(frame.index))
    out.index = frame.index
    return out.where(frame.notna())


def daily_days_needed(nodes: list[Any]) -> int:
    """How many earlier trading days the strategy's `source.daily` nodes look back over, for the warm-up fetch."""
    need = 0
    for n in nodes:
        if n.op == "source.daily":
            try:
                need = max(need, int(n.params.get("days") or 1) + 1)
            except (TypeError, ValueError):
                continue
    return need


assert SESSION_BARS == 78

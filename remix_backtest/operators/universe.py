"""Universe operators: which tickers are eligible on which dates. Output is a mask."""
from __future__ import annotations

from typing import Any

import pandas as pd

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType


def _describe_static(p: dict[str, Any]) -> str:
    t = list(p.get("tickers", []))
    shown = ", ".join(t[:4]) + ("…" if len(t) > 4 else "")
    return f"trades a fixed set of {len(t)} tickers ({shown})"


@operator(
    "universe.static",
    category="universe",
    title="Static universe",
    doc="A fixed list of tickers, eligible on every date. A ticker may carry an asset-class prefix: index:DJI, fx:EURUSD, crypto:BTC, commodity:Gold (also WTI, Brent, Natural Gas, Copper, Silver, Coffee, Sugar, Cotton, cattle, hogs), fund:VFIAX, bond:US3M, or id:<provider id>; plain symbols are listed stocks and ETFs. Mixed calendars keep only the days every ticker traded.",
    inputs={},
    output=DataType.MASK,
    params={"tickers": ParamSpec("list[string]", default=[], doc="Ticker symbols")},
    describe=_describe_static,
)
def static(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    tickers = list(dict.fromkeys(params["tickers"]))
    if not tickers:
        raise ValueError("universe.static needs at least one ticker")
    return pd.DataFrame(True, index=ctx.dates, columns=tickers)


@operator(
    "universe.liquidity_filter",
    category="universe",
    title="Liquidity filter",
    doc="Keeps tickers whose rolling average dollar volume is above a floor.",
    inputs={"universe": DataType.MASK},
    output=DataType.MASK,
    params={
        "min_dollar_volume": ParamSpec("float", default=5_000_000.0, min=0, doc="Average daily $ volume floor"),
        "window": ParamSpec("int", default=20, min=1, max=250),
    },
    describe=lambda p: f"drops names with under ${p.get('min_dollar_volume', 5e6):,.0f} average daily volume",
)
def liquidity_filter(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    uni: pd.DataFrame = inputs["universe"]
    close, vol = ctx.field("close"), ctx.field("volume")
    cols = [c for c in uni.columns if c in close.columns]
    dollar = (close[cols] * vol[cols]).rolling(params["window"], min_periods=1).mean()
    ok = (dollar >= params["min_dollar_volume"]).reindex(uni.index).fillna(False)
    return (uni[cols].astype(bool) & ok).astype(bool)

"""Source operators: bring market data into the graph."""
from __future__ import annotations

from typing import Any

import pandas as pd

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType

PRICE_FIELDS = ["open", "high", "low", "close", "volume"]


def _apply_universe(frame: pd.DataFrame, universe: pd.DataFrame | None, tickers: list[str] | None = None) -> pd.DataFrame:
    if universe is None:  # no universe wired in: the strategy's own tickers, never the benchmark that was fetched beside them
        return frame if tickers is None else frame[[c for c in tickers if c in frame.columns]]
    cols = [c for c in universe.columns if c in frame.columns]
    missing = [c for c in universe.columns if c not in frame.columns]
    if missing:
        raise ValueError(f"no price data for tickers {missing}")
    out = frame[cols].copy()
    return out.where(universe[cols].reindex(out.index).fillna(False).astype(bool))


@operator(
    "source.prices",
    category="source",
    title="Prices",
    doc="Daily price field for every ticker in the universe. Values outside the universe are NaN.",
    inputs={"universe": DataType.MASK},
    output=DataType.PANEL,
    params={"field": ParamSpec("enum", default="close", choices=PRICE_FIELDS, doc="Which bar field")},
    describe=lambda p: f"takes daily {p.get('field', 'close')} prices",
)
def prices(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return _apply_universe(ctx.field(params["field"]), inputs.get("universe"), ctx.tickers)


@operator(
    "source.volume",
    category="source",
    title="Volume",
    doc="Daily share volume for every ticker in the universe.",
    inputs={"universe": DataType.MASK},
    output=DataType.PANEL,
    describe=lambda p: "takes daily volume",
)
def volume(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return _apply_universe(ctx.field("volume"), inputs.get("universe"), ctx.tickers)

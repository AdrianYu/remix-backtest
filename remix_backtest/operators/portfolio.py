"""Portfolio construction: masks and scores -> target weights."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType


@operator(
    "portfolio.top_n",
    category="portfolio",
    title="Top N by score",
    doc="Each day, selects the `n` tickers with the highest score. Output is a mask.",
    inputs={"score": DataType.PANEL},
    output=DataType.MASK,
    params={"n": ParamSpec("int", default=3, min=1, max=100)},
    describe=lambda p: f"picks the top {p.get('n', 3)} by score",
)
def top_n(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    score: pd.DataFrame = inputs["score"]
    ranks = score.rank(axis=1, ascending=False, method="first")
    return (ranks <= params["n"]).fillna(False)


@operator(
    "portfolio.equal_weight",
    category="portfolio",
    title="Equal weight",
    doc="Splits `gross` exposure equally across tickers selected by the mask each day.",
    inputs={"selected": DataType.MASK},
    output=DataType.WEIGHTS,
    params={"gross": ParamSpec("float", default=1.0, min=0.0, max=1.0, doc="Total exposure, 1.0 = fully invested")},
    describe=lambda p: "weights selected tickers equally",
)
def equal_weight(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    sel: pd.DataFrame = inputs["selected"].fillna(False).astype(bool)
    count = sel.sum(axis=1).replace(0, np.nan)
    w = sel.astype(float).div(count, axis=0) * params["gross"]
    return w.fillna(0.0)


@operator(
    "portfolio.score_weight",
    category="portfolio",
    title="Weight by score",
    doc="Weights selected tickers in proportion to a positive score, scaled to `gross`.",
    inputs={"selected": DataType.MASK, "score": DataType.PANEL},
    output=DataType.WEIGHTS,
    params={"gross": ParamSpec("float", default=1.0, min=0.0, max=1.0)},
    describe=lambda p: "weights selected tickers by their score",
)
def score_weight(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    sel: pd.DataFrame = inputs["selected"].fillna(False).astype(bool)
    score: pd.DataFrame = inputs["score"].reindex(index=sel.index, columns=sel.columns)
    s = score.where(sel).clip(lower=0).fillna(0.0)
    total = s.sum(axis=1).replace(0, np.nan)
    return (s.div(total, axis=0) * params["gross"]).fillna(0.0)


@operator(
    "portfolio.cap_weight",
    category="portfolio",
    title="Cap position weight",
    doc="Caps any single weight at `max_weight`; excess is left in cash.",
    inputs={"weights": DataType.WEIGHTS},
    output=DataType.WEIGHTS,
    params={"max_weight": ParamSpec("float", default=0.2, min=0.0, max=1.0)},
    describe=lambda p: f"caps any position at {p.get('max_weight', 0.2):.0%}",
)
def cap_weight(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["weights"].clip(upper=params["max_weight"])


@operator(
    "portfolio.park_cash",
    category="portfolio",
    title="Park idle cash in a fund",
    doc="Whatever share of the money the weights leave unallocated goes into one ticker, usually a Treasury-bill fund such as BIL or SGOV, instead of sitting as cash. "
        "The ticker is fetched with the rest of the universe. When the weights already add up to 1 nothing is parked.",
    inputs={"weights": DataType.WEIGHTS},
    output=DataType.WEIGHTS,
    params={"ticker": ParamSpec("string", default="BIL", doc="Where idle money sits, e.g. BIL (1-3 month Treasury bills) or SGOV")},
    describe=lambda p: f"parks idle cash in {p.get('ticker', 'BIL')}",
)
def park_cash(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    w: pd.DataFrame = inputs["weights"].fillna(0.0).clip(lower=0.0)
    tk = str(params["ticker"])
    used = w.drop(columns=[tk], errors="ignore")
    idle = (1.0 - used.sum(axis=1)).clip(lower=0.0, upper=1.0)
    out = used.copy()
    out[tk] = idle
    return out

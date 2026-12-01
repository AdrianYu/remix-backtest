"""Signal operators: produce boolean masks."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType

_THRESH = {"threshold": ParamSpec("float", default=0.0, doc="Comparison threshold")}


def _align(a: pd.DataFrame, b: pd.DataFrame, how: str = "inner") -> tuple[pd.DataFrame, pd.DataFrame]:
    if how == "inner":
        cols = [c for c in a.columns if c in b.columns]
    else:
        cols = sorted(set(a.columns) | set(b.columns))
    a2 = a.astype(object).fillna(False).reindex(columns=cols, fill_value=False).astype(bool)
    b2 = b.astype(object).fillna(False).reindex(index=a.index, columns=cols, fill_value=False).astype(bool)
    return a2, b2


@operator(
    "signal.greater_than",
    category="signal",
    title="Greater than",
    doc="True where x > threshold.",
    inputs={"x": DataType.PANEL},
    output=DataType.MASK,
    params=_THRESH,
    describe=lambda p: f"fires when the value is above {p.get('threshold', 0)}",
)
def greater_than(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return (inputs["x"] > params["threshold"]).fillna(False)


@operator(
    "signal.less_than",
    category="signal",
    title="Less than",
    doc="True where x < threshold.",
    inputs={"x": DataType.PANEL},
    output=DataType.MASK,
    params=_THRESH,
    describe=lambda p: f"fires when the value is below {p.get('threshold', 0)}",
)
def less_than(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return (inputs["x"] < params["threshold"]).fillna(False)


@operator(
    "signal.consecutive_down",
    category="signal",
    title="Consecutive down days",
    doc="True when the input has fallen on each of the last `days` days.",
    inputs={"x": DataType.PANEL},
    output=DataType.MASK,
    params={"days": ParamSpec("int", default=3, min=1, max=30)},
    describe=lambda p: f"fires after {p.get('days', 3)} straight down days",
)
def consecutive_down(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    down = (inputs["x"].diff() < 0).astype(int)
    return (down.rolling(params["days"]).sum() == params["days"]).fillna(False)


@operator(
    "signal.consecutive_up",
    category="signal",
    title="Consecutive up days",
    doc="True when the input has risen on each of the last `days` days.",
    inputs={"x": DataType.PANEL},
    output=DataType.MASK,
    params={"days": ParamSpec("int", default=3, min=1, max=30)},
    describe=lambda p: f"fires after {p.get('days', 3)} straight up days",
)
def consecutive_up(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    up = (inputs["x"].diff() > 0).astype(int)
    return (up.rolling(params["days"]).sum() == params["days"]).fillna(False)


@operator(
    "signal.cross_above",
    category="signal",
    title="Crosses above",
    doc="True on the day `fast` moves from at-or-below to above `slow`.",
    inputs={"fast": DataType.PANEL, "slow": DataType.PANEL},
    output=DataType.MASK,
    describe=lambda p: "fires when the fast line crosses above the slow line",
)
def cross_above(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    f, s = inputs["fast"], inputs["slow"]
    above = (f > s).fillna(False)
    prev = above.shift(1).fillna(False).astype(bool)
    return above & ~prev


@operator(
    "signal.and",
    category="signal",
    title="Both",
    doc="True where both masks are true.",
    inputs={"a": DataType.MASK, "b": DataType.MASK},
    output=DataType.MASK,
    describe=lambda p: "requires both conditions",
)
def and_(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    a, b = _align(inputs["a"], inputs["b"], "inner")
    return a & b


@operator(
    "signal.or",
    category="signal",
    title="Either",
    doc="True where either mask is true.",
    inputs={"a": DataType.MASK, "b": DataType.MASK},
    output=DataType.MASK,
    describe=lambda p: "accepts either condition",
)
def or_(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    a, b = _align(inputs["a"], inputs["b"], "outer")
    return a | b


@operator(
    "signal.not",
    category="signal",
    title="Not",
    doc="Inverts a mask.",
    inputs={"a": DataType.MASK},
    output=DataType.MASK,
    describe=lambda p: "inverts the condition",
)
def not_(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return ~inputs["a"].fillna(False).astype(bool)


@operator(
    "signal.latch",
    category="signal",
    title="Hold from entry until exit",
    doc="Turns an entry rule and an exit rule into one 'am I in?' mask: true from the day `entry` fires until the first later day `exit` fires, then false until the next entry. "
        "Use it to express entry-and-exit rules as weights, for example to park idle money in a fund with portfolio.park_cash. Exit wins on a day both fire.",
    inputs={"entry": DataType.MASK, "exit": DataType.MASK},
    output=DataType.MASK,
    describe=lambda p: "stays on from an entry until the next exit",
)
def latch(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    entry, exit_ = _align(inputs["entry"], inputs["exit"], "inner")
    e = entry.to_numpy(dtype=bool)
    x = exit_.to_numpy(dtype=bool)
    out = np.zeros_like(e)
    state = np.zeros(e.shape[1], dtype=bool)
    for i in range(e.shape[0]):
        state = (state | e[i]) & ~x[i]
        out[i] = state
    return pd.DataFrame(out, index=entry.index, columns=entry.columns)

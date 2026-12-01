"""Sources beyond prices: macro series, event windows, earnings surprises, fundamentals; and the two
operators that let one series drive a universe. Every value is visible only from its publication date.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.data.align import event_mask, step_panel, step_series, visible_from
from remix_backtest.data.provider import EVENT_KINDS, FUNDAMENTAL_FIELDS, MACRO_CATALOG
from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType


def _universe_tickers(mask: pd.DataFrame | None) -> list[str]:
    if mask is None:
        return []
    return [c for c in mask.columns if bool(mask[c].any())]


@operator(
    "source.macro",
    category="source",
    title="Macro series",
    doc="A US macro series as one value per day: the latest published reading. Visible from its release date, or from the reference date plus the indicator's publication lag when the release date is unknown; NaN before the first reading. Indicators: " + ", ".join(f"{k} ({v['name']}, {v['unit']})" for k, v in MACRO_CATALOG.items()) + ".",
    inputs={},
    output=DataType.SERIES,
    params={
        "indicator": ParamSpec("enum", default="inflation", choices=list(MACRO_CATALOG), doc="Which series"),
        "lag_days": ParamSpec("int", default=-1, min=-1, max=120, doc="Publication lag in days when no release date is known; -1 = the catalog's default"),
    },
    describe=lambda p: (lambda k, lag: f"reads the {MACRO_CATALOG.get(k, {}).get('name', k)} series, each reading visible from its release date or {lag} days after its reference date")(
        p.get("indicator", "inflation"), p.get("lag_days", -1) if p.get("lag_days", -1) >= 0 else MACRO_CATALOG.get(p.get("indicator", "inflation"), {}).get("lag_days", 0)),
)
def macro(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.Series:
    key = params["indicator"]
    lag = params["lag_days"] if params["lag_days"] >= 0 else int(MACRO_CATALOG[key]["lag_days"])
    pts = ctx.macro(key)
    return step_series(visible_from(pts, lag), ctx.dates).astype(float)


@operator(
    "source.event_window",
    category="source",
    title="Event window",
    doc="True for each ticker on the trading days around its events: earnings releases, dividend ex-dates or stock splits. Scheduled dates are known in advance, so a window before the event is legitimate.",
    inputs={"universe": DataType.MASK},
    output=DataType.MASK,
    params={
        "kind": ParamSpec("enum", default="earnings", choices=list(EVENT_KINDS)),
        "days_before": ParamSpec("int", default=2, min=0, max=30, doc="Trading days before the event"),
        "days_after": ParamSpec("int", default=2, min=0, max=30, doc="Trading days after the event"),
    },
    describe=lambda p: f"marks {p.get('days_before', 2)} days before to {p.get('days_after', 2)} days after each {p.get('kind', 'earnings')} event",
)
def event_window(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    uni = inputs["universe"]
    tickers = _universe_tickers(uni)
    ev = ctx.events(params["kind"], tickers) if tickers else {}
    out = event_mask(ev, ctx.dates, list(uni.columns), params["days_before"], params["days_after"])
    return out & uni.fillna(False).astype(bool)


@operator(
    "source.earnings_surprise",
    category="source",
    title="Earnings surprise",
    doc="For each ticker, the EPS surprise of its latest reported quarter in percent, visible from the first close after the release (a report that comes out after the market closes counts from the next trading day) and carried forward until the next report; NaN before the first report in the window.",
    inputs={"universe": DataType.MASK},
    output=DataType.PANEL,
    describe=lambda p: "takes each company's latest earnings surprise",
)
def earnings_surprise(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    uni = inputs["universe"]
    tickers = _universe_tickers(uni)
    ev = ctx.events("earnings", tickers) if tickers else {}
    cols = {}
    for t in uni.columns:
        e = ev.get(t)
        if e is None or e.empty or "eps_surprise_pct" not in e:
            cols[t] = pd.Series(np.nan, index=ctx.dates, dtype=float)
            continue
        known = pd.to_datetime(e["known"] if "known" in e else e["date"])  # the first close by which the number was public
        pts = pd.DataFrame({"reference_date": pd.to_datetime(e["date"]), "release_date": known, "value": e["eps_surprise_pct"].astype(float)})
        cols[t] = step_series(visible_from(pts, 0), ctx.dates)
    return pd.DataFrame(cols, index=ctx.dates).where(uni.fillna(False).astype(bool))


@operator(
    "source.fundamental",
    category="source",
    title="Fundamental",
    doc="A quarterly fundamental per ticker as a daily panel: the latest value whose period end is at least lag_days in the past (filings arrive weeks after the quarter ends). Fields: " + ", ".join(FUNDAMENTAL_FIELDS) + ".",
    inputs={"universe": DataType.MASK},
    output=DataType.PANEL,
    params={
        "field": ParamSpec("enum", default="earningsPerShare", choices=list(FUNDAMENTAL_FIELDS)),
        "lag_days": ParamSpec("int", default=45, min=0, max=120, doc="Days after the period end before the value counts as published"),
    },
    describe=lambda p: f"takes each company's latest {p.get('field', 'earningsPerShare')}",
)
def fundamental(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    uni = inputs["universe"]
    tickers = _universe_tickers(uni)
    vals = ctx.fundamentals(params["field"], tickers) if tickers else {}
    out = step_panel(vals, ctx.dates, list(uni.columns), params["lag_days"])
    return out.where(uni.fillna(False).astype(bool))


@operator(
    "transform.broadcast",
    category="transform",
    title="Broadcast series",
    doc="Repeats one series across every ticker of the universe, giving a panel that other operators can compare, rank or threshold. Use it to apply a market-wide or macro signal to a basket.",
    inputs={"x": DataType.SERIES, "universe": DataType.MASK},
    output=DataType.PANEL,
    describe=lambda p: "applies one series to every ticker",
)
def broadcast(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x, uni = inputs["x"], inputs["universe"]
    x = x.reindex(uni.index)
    out = pd.DataFrame({c: x.to_numpy(dtype=float) for c in uni.columns}, index=uni.index)
    return out.where(uni.fillna(False).astype(bool))


@operator(
    "signal.series_above",
    category="signal",
    title="Series above threshold",
    doc="True for every ticker in the universe on the days a single series is above the threshold (strictly). A market-wide or macro gate.",
    inputs={"x": DataType.SERIES, "universe": DataType.MASK},
    output=DataType.MASK,
    params={"threshold": ParamSpec("float", default=0.0)},
    describe=lambda p: f"is on when the series is above {p.get('threshold', 0.0)}",
)
def series_above(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x, uni = inputs["x"], inputs["universe"]
    on = (x.reindex(uni.index) > float(params["threshold"])).fillna(False)
    return pd.DataFrame({c: on.to_numpy() for c in uni.columns}, index=uni.index) & uni.fillna(False).astype(bool)


@operator(
    "signal.series_below",
    category="signal",
    title="Series below threshold",
    doc="True for every ticker in the universe on the days a single series is below the threshold (strictly).",
    inputs={"x": DataType.SERIES, "universe": DataType.MASK},
    output=DataType.MASK,
    params={"threshold": ParamSpec("float", default=0.0)},
    describe=lambda p: f"is on when the series is below {p.get('threshold', 0.0)}",
)
def series_below(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x, uni = inputs["x"], inputs["universe"]
    on = (x.reindex(uni.index) < float(params["threshold"])).fillna(False)
    return pd.DataFrame({c: on.to_numpy() for c in uni.columns}, index=uni.index) & uni.fillna(False).astype(bool)


def _expert_words(p: dict[str, Any]) -> str:
    from remix_backtest.data.sec13f import EXPERTS, norm_cik

    try:
        who = EXPERTS.get(norm_cik(p.get("cik", "")), f"the investor with SEC number {p.get('cik')}")
    except ValueError:
        who = "an investor"
    top = int(p.get("top") or 0)
    return (f"holds what {who} reported holding in its latest quarterly filing to the SEC, " + (f"its {top} largest positions, " if top else "")
            + "in the same proportions, from the day each filing became public")


@operator(
    "source.expert_holdings",
    category="source",
    title="An investor's reported holdings",
    doc="The portfolio a well-known investor reported in its latest quarterly 13F filing to the SEC, as target weights: each "
        "position's share of the reported value, from the first close after the filing became public (filings come up to 45 "
        "days after the quarter's end, so a copy is always a few months behind). Long positions in US-listed shares only: "
        "options, bonds and short positions are not in the filings or are left out. Pair it with execution.rebalance on "
        "`on_change`, which trades only when a new filing changes the weights. `top` keeps only the largest positions, "
        "reweighted among themselves. Known investors (cik): " + ", ".join(f"{v} {k}" for k, v in __import__("remix_backtest.data.sec13f", fromlist=["EXPERTS"]).EXPERTS.items()) + ".",
    inputs={},
    output=DataType.WEIGHTS,
    params={
        "cik": ParamSpec("string", default="0001067983", doc="The investor's SEC number (CIK), e.g. 0001067983 for Berkshire Hathaway"),
        "top": ParamSpec("int", default=0, min=0, max=200, doc="Keep only the largest this many positions, reweighted; 0 keeps all"),
    },
    describe=_expert_words,
)
def expert_holdings(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    history = ctx.expert_holdings(str(params["cik"]))
    have = set(ctx.bars["close"].columns) if "close" in ctx.bars else set()
    top = int(params.get("top") or 0)
    rows: list[tuple[pd.Timestamp, dict[str, float]]] = []
    for h in history:
        w = {t: float(v) for t, v in h["weights"].items() if t in have}  # a holding with no price history is left out
        if top:
            w = dict(sorted(w.items(), key=lambda kv: -kv[1])[:top])
        total = sum(w.values())
        rows.append((pd.Timestamp(h["visible"]), {t: v / total for t, v in w.items()} if total > 0 else {}))
    cols = sorted({t for _, w in rows for t in w})
    out = pd.DataFrame(np.nan, index=ctx.dates, columns=cols, dtype=float)
    for when, w in rows:
        i = int(ctx.dates.searchsorted(when))  # the first trading day on or after the day it became public
        if i >= len(ctx.dates):
            continue
        out.iloc[i:] = 0.0
        for t, v in w.items():
            out.iloc[i:, out.columns.get_loc(t)] = v
    return out

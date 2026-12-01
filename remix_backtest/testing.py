"""Fixtures for tests that run against the engine, here and in the applications built on it.

`Steady` is a provider whose bars do not change in hindsight; `CASES` is one strategy per execution style, each of
which trades often enough on synthetic prices to exercise the simulator. The rest are the strategy builders, fake
providers and mocked HTTP sources that the engine's own tests share with the tests of applications built on it.
"""
from __future__ import annotations

import httpx
import numpy as np
import pandas as pd

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.alpaca import AlpacaClient
from remix_backtest.data.provider import Bars
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate
from remix_backtest.schema import Strategy


class Steady(SyntheticProvider):
    """Bars that do not change in hindsight, as real ones do not: the plain synthetic provider's opens depend on how far
    the fetch runs, so a day fetched today and again tomorrow would differ. Here every fetch is cut from one long one."""

    FAR = "2026-12-31"

    def get_bars(self, tickers, start, end):
        b = super().get_bars(tickers, start, self.FAR)
        keep = b.dates[b.dates <= pd.Timestamp(end)]
        return type(b)(**{f: getattr(b, f).loc[keep] for f in ("open", "high", "low", "close", "volume")})


TICKERS = ["XLK", "XLE", "XLU", "XLV", "XLF"]


def make(exec_op, exec_params, kind="mask"):
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": TICKERS}},
             {"id": "c", "op": "source.prices", "params": {"field": "close"}},
             {"id": "m", "op": "transform.pct_change", "params": {"window": 5}}]
    edges = [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "m", "input": "x"}]
    if kind == "mask":
        nodes += [{"id": "dip", "op": "signal.less_than", "params": {"threshold": -0.01}}, {"id": "up", "op": "signal.greater_than", "params": {"threshold": 0.02}},
                  {"id": "x", "op": exec_op, "params": exec_params}]
        edges += [{"source": "m", "target": "dip", "input": "x"}, {"source": "m", "target": "up", "input": "x"},
                  {"source": "dip", "target": "x", "input": "entry"}, {"source": "up", "target": "x", "input": "exit"}]
    else:
        nodes += [{"id": "top", "op": "portfolio.top_n", "params": {"n": 2}}, {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
                  {"id": "x", "op": exec_op, "params": exec_params}]
        edges += [{"source": "m", "target": "top", "input": "score"}, {"source": "top", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}]
        if exec_op == "execution.accumulate":
            nodes += [{"id": "weak", "op": "signal.less_than", "params": {"threshold": -0.03}}]
            edges += [{"source": "m", "target": "weak", "input": "x"}, {"source": "weak", "target": "x", "input": "sell"}]
    return Strategy.model_validate({"id": "s", "name": "s", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": nodes, "edges": edges})


CASES = {
    "entry_exit at the close, with stops": make("execution.entry_exit", {"max_positions": 3, "stop_loss": 0.03, "take_profit": 0.05, "max_hold_days": 8, "fill": "same_close"}),
    "entry_exit at the next open, trailing": make("execution.entry_exit", {"max_positions": 2, "trailing_stop": 0.04, "fill": "next_open", "sizing": "initial_slice"}),
    "day trade": make("execution.entry_exit", {"max_positions": 3, "fill": "next_open", "exit_same_close": True, "gap_below": 0.001}),
    "overnight only": make("execution.entry_exit", {"max_positions": 3, "fill": "same_close", "exit_next_open": True}),
    "weekly rebalance at the close": make("execution.rebalance", {"rebalance": "weekly", "fill": "same_close"}, kind="weights"),
    "monthly rebalance at the next open": make("execution.rebalance", {"rebalance": "monthly", "fill": "next_open", "fractional": False}, kind="weights"),
    "regular purchases at the close": make("execution.accumulate", {"amount": 250, "every": "weekly", "fill": "same_close"}, kind="weights"),
    "regular purchases at the next open": make("execution.accumulate", {"amount": 400, "every": "every_2_weeks", "fill": "next_open"}, kind="weights"),
    "a copy of an investor's filings": Strategy.model_validate({  # trades only when a filing changes the weights
        "id": "s", "name": "s", "version": 1, "author": "demo", "lineage": {}, "description": "t",
        "nodes": [{"id": "h", "op": "source.expert_holdings", "params": {"cik": "0001067983"}},
                  {"id": "x", "op": "execution.rebalance", "params": {"rebalance": "on_change", "fill": "next_open"}}],
        "edges": [{"source": "h", "target": "x", "input": "weights"}]}),
}


SLIP = 0.0005  # the default price penalty, 5 basis points, as a fraction of the price


# ------------------------------------------------------------------ five-minute strategies

def intraday_strategy(nodes, edges, bar="5m", tickers=("SPY", "QQQ")):
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": list(tickers)}}, *nodes]
    return Strategy.model_validate({"id": "t", "name": "t", "version": 1, "author": "demo", "lineage": {}, "description": "t", "bar": bar, "nodes": nodes, "edges": edges})


def breakout(tickers=("SPY", "QQQ"), **x):
    """Buy when a bar closes above the high of the first half hour."""
    return intraday_strategy([{"id": "c", "op": "source.prices", "params": {"field": "close"}},
                              {"id": "hi", "op": "session.opening_range", "params": {"minutes": 30, "side": "high"}},
                              {"id": "brk", "op": "signal.cross_above", "params": {}},
                              {"id": "x", "op": "execution.intraday", "params": {"max_positions": len(tickers), **x}}],
                             [{"source": "c", "target": "brk", "input": "fast"}, {"source": "hi", "target": "brk", "input": "slow"},
                              {"source": "brk", "target": "x", "input": "entry"}], tickers=tickers)


COINS = ("crypto:BTC", "crypto:ETH")


def snapback(tickers=COINS, nodes=(), **x):
    """Buy more than two deviations under the 20-bar average, sell back at the average."""
    return Strategy.model_validate({"id": "coin", "name": "Coin snapback", "version": 1, "author": "demo", "lineage": {}, "description": "t", "bar": "5m", "nodes": [
        {"id": "u", "op": "universe.static", "params": {"tickers": list(tickers)}},
        {"id": "c", "op": "source.prices", "params": {"field": "close"}},
        {"id": "z", "op": "transform.zscore", "params": {"window": 20}},
        {"id": "low", "op": "signal.less_than", "params": {"threshold": -2.0}},
        {"id": "back", "op": "signal.greater_than", "params": {"threshold": 0.0}},
        {"id": "x", "op": "execution.intraday", "params": {"max_positions": len(tickers), "entries_per_day": 3, "stop_loss": 0.004, **x}}, *nodes],
        "edges": [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "z", "input": "x"}, {"source": "z", "target": "low", "input": "x"},
                  {"source": "z", "target": "back", "input": "x"}, {"source": "low", "target": "x", "input": "entry"}, {"source": "back", "target": "x", "input": "exit"}]})


# ------------------------------------------------------------------ daily strategies

FUNDS = ["XLK", "XLE", "XLU", "XLV"]


def rotation(fill="same_close", n=1, tickers=FUNDS, wire_universe=True):
    """Each month, the funds with the best 21-day change, equal weights."""
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
             {"id": "c", "op": "source.prices", "params": {"field": "close"}},
             {"id": "m", "op": "transform.pct_change", "params": {"window": 21}},
             {"id": "top", "op": "portfolio.top_n", "params": {"n": n}},
             {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
             {"id": "x", "op": "execution.rebalance", "params": {"rebalance": "monthly", "fill": fill, "slippage_bps": 5}}]
    edges = [{"source": "c", "target": "m", "input": "x"}, {"source": "m", "target": "top", "input": "score"},
             {"source": "top", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}]
    if wire_universe:
        edges.append({"source": "u", "target": "c", "input": "universe"})
    return Strategy.model_validate({"id": "rot", "name": "rot", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": nodes, "edges": edges})


class FixedProvider(SyntheticProvider):
    """Synthetic bars, except FLAT never moves and UP rises 0.1% a day: returns can be checked by hand."""

    def get_bars(self, tickers, start, end):
        b = super().get_bars([t for t in tickers if t not in ("FLAT", "UP")] or ["SPY"], start, end)
        idx = b.close.index
        extra = {"FLAT": np.full(len(idx), 50.0), "UP": 100.0 * 1.001 ** np.arange(len(idx))}
        frames = {}
        for f in ("open", "high", "low", "close", "volume"):
            df = getattr(b, f).copy()
            for t, v in extra.items():
                if t in tickers:
                    df[t] = v if f != "volume" else 1e6
            frames[f] = df[[t for t in tickers if t in df.columns]]
        return Bars(**frames)


def accumulation(tickers, every="weekly", amount=100.0, scale=None, sell=None, fill="same_close"):
    """Regular purchases of the tickers in equal parts, optionally scaled by the basket's 21-day change."""
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
             {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
             {"id": "x", "op": "execution.accumulate", "params": {"amount": amount, "every": every, "fill": fill, "slippage_bps": 5}}]
    edges = [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}]
    if scale is not None:
        nodes += [{"id": "c", "op": "source.prices", "params": {"field": "close"}},
                  {"id": "m", "op": "transform.pct_change", "params": {"window": 21}},
                  {"id": "avg", "op": "transform.mean_across", "params": {}},
                  {"id": "dial", "op": "transform.tiers", "params": scale}]
        edges += [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "m", "input": "x"},
                  {"source": "m", "target": "avg", "input": "x"}, {"source": "avg", "target": "dial", "input": "x"},
                  {"source": "dial", "target": "x", "input": "scale"}]
    return Strategy.model_validate({"id": "acc", "name": "acc", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": nodes, "edges": edges})


ACCUMULATION_PARAMS = BacktestParams("2024-01-01", "2024-12-31", 1_000.0, "FLAT")


def run_accumulation(s, p=ACCUMULATION_PARAMS):
    assert validate(s) == []
    return run_backtest(s, FixedProvider(), p, receipts=ReceiptStore())


# ------------------------------------------------------------------ mocked HTTP sources

def bars_json(dates, closes, crypto=False):
    """Daily bars as Alpaca returns them."""
    stamp = "T00:00:00Z" if crypto else "T05:00:00Z"  # stocks: New York midnight in UTC (winter); coins: UTC midnight
    return [{"t": str(pd.Timestamp(d).date()) + stamp, "o": c, "h": c * 1.01, "l": c * 0.99, "c": c, "v": 1000} for d, c in zip(dates, closes)]


class FakeAlpaca:
    """The three endpoints the client uses, with paging on bars, serving what the test gives it."""

    def __init__(self, bars=None, coins=None, actions=None, page=10_000):
        self.bars, self.coins, self.actions, self.page, self.calls = bars or {}, coins or {}, actions or {}, page, []

    def handler(self, request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        self.calls.append((request.url.path, q))
        assert request.headers["APCA-API-KEY-ID"] == "key" and request.headers["APCA-API-SECRET-KEY"] == "secret"
        if request.url.path == "/v1/corporate-actions":
            return httpx.Response(200, json={"corporate_actions": self.actions, "next_page_token": None})
        source = self.coins if "crypto" in request.url.path else self.bars
        if "crypto" not in request.url.path:
            assert q["feed"] == "sip" and q["adjustment"] == "split,spin-off" and q["timeframe"] == "1Day"  # the two settings history depends on
        rows = [(s, r) for s in q["symbols"].split(",") for r in source.get(s, []) if q["start"] <= r["t"][:10] <= q["end"]]
        at = int(q.get("page_token") or 0)
        out: dict[str, list] = {}
        for s, r in rows[at:at + self.page]:
            out.setdefault(s, []).append(r)
        return httpx.Response(200, json={"bars": out, "next_page_token": str(at + self.page) if at + self.page < len(rows) else None})

    def client(self) -> AlpacaClient:
        return AlpacaClient("key", "secret", transport=httpx.MockTransport(self.handler))


OLD_DAYS = pd.bdate_range("2024-01-02", "2025-12-31")  # older trading days, for history that reaches further back

FRED_CSV = "observation_date,CPILFESL\n" + "\n".join(f"{y}-{m:02d}-01,{100 + 12 * (y - 2024) + m}" for y in (2024, 2025) for m in range(1, 13)) + "\n2026-01-01,.\n"


def fred_csv_handler(request: httpx.Request) -> httpx.Response:
    """FRED's public CSV of core inflation, two years of monthly readings and one missing value."""
    assert request.url.params["id"] == "CPILFESL"
    return httpx.Response(200, text=FRED_CSV)


# ------------------------------------------------------------------ custom operators

OPERATOR_SPEC = {
    "name": "spread_vs_mean", "purpose": "Distance of each ticker from its own rolling mean, as a fraction.",
    "inputs": {"x": "panel"}, "output": "panel", "params": {"window": {"type": "int", "default": 20, "doc": "lookback in days"}},
    "semantics": "For each date t and ticker, x[t] divided by the mean of x over the window rows ending at t, minus 1. NaN until window rows exist.",
    "examples": ["A constant input gives 0 once the window is full.", "If x doubles its 20-day mean the output is 1.0."],
    "causality": "Depends on rows t-window+1 .. t only.",
}

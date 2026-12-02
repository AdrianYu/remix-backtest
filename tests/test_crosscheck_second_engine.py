"""An independent cross-check: the same simple strategies, run here and through backtrader, a second backtest engine
written by other people, must make the same trades and give the same account value.

backtrader is GPL-3.0, so it is a test-time tool only: it is not a dependency of this package, nothing in the package
imports it, and this test never imports it either. It runs `tests/crosscheck/backtrader_runner.py` in a separate
process, handing it the bars and a small strategy description as files in a temporary folder and reading back the
trades and the daily account value as JSON. Without backtrader installed the tests are skipped.

What the two engines share and what they do not: the runner restates this engine's documented rules (decide at the
close, fill at that close or the next open, exits before entries, the sizing formula, the price penalty) in
backtrader's terms. The moving average, the order handling, the fill prices, the cash and position accounting and the
valuation are backtrader's own. The timing conventions that line the two up are described in the runner's docstring.

Bars: the engine fetches about 400 calendar days before `start` (`WARMUP_DAYS`) so that lookback windows are full on
the first simulated day. The runner is fed exactly the bars the provider returns for that same fetch, so backtrader's
moving average has the same history; its minimum period (the average's length) is reached long before `start`, and
the runner decides nothing before `start`. Both engines' first simulated day is therefore the first trading day on or
after `start`, and the comparison is over the same days.

Costs are compared in two steps. First with none (`slippage_bps` 0 here; no commission and no slippage in
backtrader): the trades, fill prices and daily values must agree exactly, up to the receipt's rounding. Then with this
engine's price penalty on, matched in backtrader by percentage slippage on market fills (see the runner), which is the
same arithmetic: the same tolerances hold, and the largest differences seen are checked against stated bounds.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import WARMUP_DAYS
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.graph import validate
from remix_backtest.schema import Strategy
from remix_backtest.testing import Steady

pytestmark = pytest.mark.skipif(importlib.util.find_spec("backtrader") is None, reason="backtrader (the second engine) is not installed")

RUNNER = Path(__file__).parent / "crosscheck" / "backtrader_runner.py"
P = BacktestParams(start="2024-01-01", end="2024-12-31", initial_cash=10_000.0, benchmark=None)

PRICE_TOL = 1e-4   # a hundredth of a cent; the receipt rounds trade prices to 4 places
VALUE_TOL = 0.01   # one cent; the receipt rounds the daily value to cents
QTY_TOL = 1e-6     # the receipt rounds quantities to 6 places


# ---------------------------------------------------------------------------------------------- the strategies

def _strategy(nodes: list[dict], edges: list[dict]) -> Strategy:
    s = Strategy.model_validate({"id": "crosscheck", "name": "crosscheck", "version": 1, "author": "test", "lineage": {},
                                 "description": "cross-check against a second engine", "nodes": nodes, "edges": edges})
    assert validate(s) == []
    return s


def buy_and_hold(tickers: list[str], fill: str, bps: float) -> tuple[Strategy, dict]:
    """Always wants every ticker: buys them on the first day with all the cash, in equal parts, and holds."""
    s = _strategy([{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
                   {"id": "c", "op": "source.prices", "params": {"field": "close"}},
                   {"id": "on", "op": "signal.greater_than", "params": {"threshold": 0.0}},
                   {"id": "x", "op": "execution.entry_exit", "params": {"max_positions": len(tickers), "fill": fill, "slippage_bps": bps,
                                                                         "sizing": "equal_slice", "fractional": True}}],
                  [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "on", "input": "x"},
                   {"source": "on", "target": "x", "input": "entry"}])
    return s, {"rule": "hold", "fill": fill, "max_positions": len(tickers), "sizing": "equal_slice", "fractional": True}


SMA_DAYS = 20
CASH_PER_TRADE = 4_000.0


def moving_average(tickers: list[str], bps: float, stop_loss: float | None = None) -> tuple[Strategy, dict]:
    """In while the close is above its 20-day average, out while it is below, filled at the next open.

    Sizing: whole shares (`fractional: false`) bought for a fixed $4,000 a trade (`fixed_cash`), so a buy is
    floor(4000 / (open x (1 + penalty))) shares. The runner applies that same documented rule at the same open; the
    quantity is not copied from this engine's trades, so a difference in the fill price or in the cash on hand would show
    up as a different quantity. With two tickers and $10,000 the cash on hand never caps a $4,000 buy over this period,
    so neither engine's handling of a short account is being tested here."""
    params = {"max_positions": len(tickers), "fill": "next_open", "slippage_bps": bps, "sizing": "fixed_cash",
              "cash_per_trade": CASH_PER_TRADE, "fractional": False}
    if stop_loss is not None:
        params["stop_loss"] = stop_loss
    s = _strategy([{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
                   {"id": "c", "op": "source.prices", "params": {"field": "close"}},
                   {"id": "ma", "op": "transform.rolling_mean", "params": {"window": SMA_DAYS}},
                   {"id": "gap", "op": "transform.combine", "params": {"op": "subtract"}},
                   {"id": "above", "op": "signal.greater_than", "params": {"threshold": 0.0}},
                   {"id": "below", "op": "signal.less_than", "params": {"threshold": 0.0}},
                   {"id": "x", "op": "execution.entry_exit", "params": params}],
                  [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "ma", "input": "x"},
                   {"source": "c", "target": "gap", "input": "a"}, {"source": "ma", "target": "gap", "input": "b"},
                   {"source": "gap", "target": "above", "input": "x"}, {"source": "gap", "target": "below", "input": "x"},
                   {"source": "above", "target": "x", "input": "entry"}, {"source": "below", "target": "x", "input": "exit"}])
    return s, {"rule": "sma", "sma_period": SMA_DAYS, "stop_loss": stop_loss, "fill": "next_open", "max_positions": len(tickers),
               "sizing": "fixed_cash", "cash_per_trade": CASH_PER_TRADE, "fractional": False}


# ---------------------------------------------------------------------------------------------- running both

def run_both(strategy: Strategy, desc: dict, tickers: list[str], bps: float, tmp_path: Path) -> tuple[dict, dict, object]:
    provider = Steady()
    ours = run_backtest(strategy, provider, P, receipts=ReceiptStore(), iterations=1)
    # the very bars the engine fetched: same tickers, same warm-up start, same end
    fetch_start = (pd.Timestamp(P.start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    bars = provider.get_bars(tickers, fetch_start, P.end)
    files = {}
    for tk in tickers:
        df = pd.DataFrame({f: getattr(bars, f)[tk] for f in ("open", "high", "low", "close", "volume")})
        df.index.name = "date"
        files[tk] = str(tmp_path / f"{tk}.csv")
        df.to_csv(files[tk], float_format="%.17g")  # every digit, so backtrader reads the same floats
    spec = {**desc, "bars": files, "start": P.start, "initial_cash": P.initial_cash, "rate": bps / 10_000.0}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    done = subprocess.run([sys.executable, str(RUNNER), str(tmp_path / "spec.json"), str(tmp_path / "out.json")],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    theirs = json.loads((tmp_path / "out.json").read_text())
    assert theirs["unfilled"] == 0
    return ours, theirs, bars


def compare(ours: dict, theirs: dict, price_tol: float = PRICE_TOL, value_tol: float = VALUE_TOL) -> dict:
    """Assert the two records agree; return the largest differences seen."""
    a = [(t["date"], t["ticker"], t["side"]) for t in ours["trades"]]
    b = [(t["date"], t["ticker"], t["side"]) for t in theirs["trades"]]
    assert a == b, f"trade lists differ:\n ours   {a[:10]}\n theirs {b[:10]}"
    assert a, "the strategy made no trades: nothing was compared"
    qty = [abs(x["qty"] - y["qty"]) for x, y in zip(ours["trades"], theirs["trades"])]
    px = [abs(x["price"] - y["price"]) for x, y in zip(ours["trades"], theirs["trades"])]
    assert max(qty) <= QTY_TOL, [(x["date"], x["ticker"], x["qty"], y["qty"]) for x, y in zip(ours["trades"], theirs["trades"]) if abs(x["qty"] - y["qty"]) > QTY_TOL]
    assert max(px) <= price_tol, [(x["date"], x["ticker"], x["price"], y["price"]) for x, y in zip(ours["trades"], theirs["trades"]) if abs(x["price"] - y["price"]) > price_tol]
    ours_v = {e["date"]: e["equity"] for e in ours["equity"]}
    theirs_v = {v["date"]: v["value"] for v in theirs["values"]}
    assert list(ours_v) == list(theirs_v), "the two engines simulated different days"
    assert list(ours_v)[0] == "2024-01-01"  # the first trading day on or after `start` (the synthetic calendar has no holidays)
    gaps = {d: abs(ours_v[d] - theirs_v[d]) for d in ours_v}
    worst = max(gaps, key=gaps.get)
    assert gaps[worst] <= value_tol, f"largest value difference {gaps[worst]:.4f} on {worst}: ours {ours_v[worst]}, backtrader {theirs_v[worst]:.4f}"
    return {"trades": len(a), "qty": max(qty), "price": max(px), "value": gaps[worst], "value_day": worst}


# ---------------------------------------------------------------------------------------------- the comparisons

CASES = {
    "buy and hold, at the first close": (lambda bps: buy_and_hold(["XLK"], "same_close", bps), ["XLK"]),
    "buy and hold of two, at the first close": (lambda bps: buy_and_hold(["XLE", "XLK"], "same_close", bps), ["XLE", "XLK"]),
    "buy and hold, at the next open": (lambda bps: buy_and_hold(["XLK"], "next_open", bps), ["XLK"]),
    "buy and hold of two, at the next open": (lambda bps: buy_and_hold(["XLE", "XLK"], "next_open", bps), ["XLE", "XLK"]),
    "20-day average, two tickers, next open": (lambda bps: moving_average(["XLE", "XLK"], bps), ["XLE", "XLK"]),
    "20-day average with a 2% stop on the close": (lambda bps: moving_average(["XLE", "XLK"], bps, stop_loss=0.02), ["XLE", "XLK"]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_same_trades_and_values_with_no_costs(name, tmp_path):
    build, tickers = CASES[name]
    strategy, desc = build(0)
    ours, theirs, _ = run_both(strategy, desc, tickers, 0, tmp_path)
    compare(ours, theirs)
    if desc.get("stop_loss"):  # the stop must actually have sold something, or it was not compared
        assert any("stop loss" in t["reason"] for t in ours["trades"])


PENALTY_BPS = 10  # 0.1% a trade


@pytest.mark.parametrize("name", list(CASES))
def test_same_trades_and_values_with_the_price_penalty(name, tmp_path):
    """With the penalty matched by backtrader's percentage slippage the arithmetic is the same, so the tolerances are the
    zero-cost ones."""
    build, tickers = CASES[name]
    strategy, desc = build(PENALTY_BPS)
    ours, theirs, bars = run_both(strategy, desc, tickers, PENALTY_BPS, tmp_path)
    compare(ours, theirs)
    if desc.get("stop_loss"):
        assert any("stop loss" in t["reason"] for t in ours["trades"])
    # the penalty really was charged, in both engines: every fill is the market price moved by the rate against the trader
    rate = PENALTY_BPS / 10_000.0
    for t in theirs["trades"]:
        market = float(getattr(bars, "close" if desc["fill"] == "same_close" else "open")[t["ticker"]].loc[t["date"]])
        assert abs(t["price"] - market * (1 + rate if t["side"] == "buy" else 1 - rate)) <= 1e-9 * market

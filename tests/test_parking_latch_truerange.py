"""True range, park_cash and latch, and the rebalance simulator's drift tolerance."""
import numpy as np
import pandas as pd

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import collect_tickers
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate
from remix_backtest.operators import REGISTRY
from remix_backtest.operators.base import EvalContext
from remix_backtest.schema import Strategy

IDX = pd.bdate_range("2024-01-01", periods=6)


def _run(name, inputs, params=None):
    spec = REGISTRY.get(name)
    return spec.run(inputs, spec.resolve_params(params or {}), EvalContext(bars={}, dates=IDX))


def _p(vals, col="A"):
    return pd.DataFrame({col: vals}, index=IDX[: len(vals)])


def test_true_range_takes_the_largest_of_the_three():
    high = _p([10, 12, 11, 15, 14, 13.0])
    low = _p([9, 10, 10, 13, 12, 11.0])
    close = _p([9.5, 11, 10.5, 14, 13, 12.0])
    tr = _run("transform.true_range", {"high": high, "low": low, "close": close})["A"].tolist()
    assert tr[0] == 1.0                      # day one: only high - low
    assert tr[1] == 2.5                      # high 12 - prev close 9.5 beats high - low 2
    assert tr[3] == 4.5                      # gap up: 15 - 10.5
    assert tr[4] == 2.0


def test_park_cash_fills_the_idle_share_and_never_over_allocates():
    w = pd.DataFrame({"SPY": [1.0, 0.0, 0.4, np.nan]}, index=IDX[:4])
    out = _run("portfolio.park_cash", {"weights": w}, {"ticker": "BIL"})
    assert out["BIL"].tolist() == [0.0, 1.0, 0.6, 1.0]
    assert (out.sum(axis=1) <= 1.0 + 1e-12).all()


def test_latch_holds_from_entry_to_exit_and_exit_wins_ties():
    entry = _p([True, False, False, False, True, False])
    exit_ = _p([False, False, True, False, True, False])
    out = _run("signal.latch", {"entry": entry, "exit": exit_})["A"].tolist()
    assert out == [True, True, False, False, False, False]


def _spy_latch_parked(rebalance="daily"):
    return Strategy.model_validate({
        "id": "latch_park", "name": "latch park", "version": 1, "author": "demo", "lineage": {}, "description": "t",
        "nodes": [
            {"id": "u", "op": "universe.static", "params": {"tickers": ["SPY"]}},
            {"id": "c", "op": "source.prices", "params": {"field": "close"}},
            {"id": "m", "op": "transform.rolling_mean", "params": {"window": 20}},
            {"id": "d", "op": "transform.combine", "params": {"op": "subtract"}},
            {"id": "in", "op": "signal.greater_than", "params": {"threshold": 0.0}},
            {"id": "out", "op": "signal.less_than", "params": {"threshold": 0.0}},
            {"id": "hold", "op": "signal.latch", "params": {}},
            {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
            {"id": "park", "op": "portfolio.park_cash", "params": {"ticker": "BIL"}},
            {"id": "x", "op": "execution.rebalance", "params": {"rebalance": rebalance, "fill": "same_close", "slippage_bps": 5}},
        ],
        "edges": [
            {"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "m", "input": "x"},
            {"source": "c", "target": "d", "input": "a"}, {"source": "m", "target": "d", "input": "b"},
            {"source": "d", "target": "in", "input": "x"}, {"source": "d", "target": "out", "input": "x"},
            {"source": "in", "target": "hold", "input": "entry"}, {"source": "out", "target": "hold", "input": "exit"},
            {"source": "hold", "target": "w", "input": "selected"}, {"source": "w", "target": "park", "input": "weights"},
            {"source": "park", "target": "x", "input": "weights"},
        ],
    })


def test_parked_fund_is_fetched_and_traded_without_phantom_daily_fills():
    s = _spy_latch_parked()
    assert validate(s) == []
    assert collect_tickers(s) == ["SPY", "BIL"]
    res = run_backtest(s, SyntheticProvider(), BacktestParams("2024-01-01", "2025-06-30", 10_000, "SPY"), receipts=ReceiptStore())
    tickers = {t["ticker"] for t in res["trades"]}
    assert tickers == {"SPY", "BIL"}
    # every day is a rebalance day, but a target that did not change books no trade: far fewer fills than days
    days = len(res["equity"])
    assert 0 < res["summary"]["n_trades"] < days / 3
    # money is always somewhere: on the last bar either SPY or BIL is held, and the portfolio is not sitting in cash
    last = res["equity"][-1]["equity"]
    assert last > 0 and res["summary"]["n_open"] >= 1

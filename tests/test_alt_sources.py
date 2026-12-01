"""Macro, event, fundamental and broadcast operators: causal alignment, synthetic provider, backtests."""
import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.align import event_mask, step_panel, step_series, visible_from
from remix_backtest.data.provider import MACRO_CATALOG
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate
from remix_backtest.graph.compile import NodeCache
from remix_backtest.operators.base import EvalContext
from remix_backtest.schema import Strategy


def _strategy(nodes, edges, name="alt"):
    return Strategy.model_validate({"id": name, "name": name, "version": 1, "author": "demo", "lineage": {}, "description": None, "nodes": nodes, "edges": edges})


def test_step_series_is_visible_only_from_publication():
    dates = pd.bdate_range("2024-01-01", "2024-03-29")
    pts = pd.DataFrame({"reference_date": pd.to_datetime(["2023-12-31", "2024-01-31", "2024-02-29"]), "value": [1.0, 2.0, 3.0], "release_date": [pd.NaT, pd.Timestamp("2024-02-14"), pd.NaT]})
    s = step_series(visible_from(pts, lag_days=15), dates)
    assert np.isnan(s.loc["2024-01-12"])          # Dec reading visible from Jan 15, not before
    assert s.loc["2024-01-16"] == 1.0
    assert s.loc["2024-02-13"] == 1.0 and s.loc["2024-02-14"] == 2.0   # Jan reading: known release date wins over the lag
    assert s.loc["2024-03-14"] == 2.0 and s.loc["2024-03-15"] == 3.0   # Feb reading: reference + 15 days


def test_event_mask_and_step_panel():
    dates = pd.bdate_range("2024-01-01", "2024-01-31")
    m = event_mask({"A": pd.DataFrame({"date": [pd.Timestamp("2024-01-13")]})}, dates, ["A", "B"], days_before=1, days_after=2)  # a Saturday event
    on = list(m.index[m["A"]].strftime("%m-%d"))
    assert on == ["01-12", "01-15", "01-16", "01-17"] and not m["B"].any()
    p = step_panel({"A": pd.DataFrame({"period_end": [pd.Timestamp("2023-12-31")], "value": [5.0]})}, dates, ["A", "B"], lag_days=10)
    assert np.isnan(p.loc["2024-01-09", "A"]) and p.loc["2024-01-10", "A"] == 5.0 and p["B"].isna().all()


def test_macro_gate_drives_a_universe_in_a_backtest(provider):
    s = _strategy([
        {"id": "u", "op": "universe.static", "params": {"tickers": ["XLU", "XLP"]}},
        {"id": "px", "op": "source.prices", "params": {}},
        {"id": "cpi", "op": "source.macro", "params": {"indicator": "inflation"}},
        {"id": "calm", "op": "signal.series_below", "params": {"threshold": 100.0}},
        {"id": "mom", "op": "transform.pct_change", "params": {"window": 20}},
        {"id": "up", "op": "signal.greater_than", "params": {"threshold": 0.0}},
        {"id": "entry", "op": "signal.and", "params": {}},
        {"id": "exec", "op": "execution.entry_exit", "params": {"max_positions": 2, "take_profit": 0.05, "stop_loss": -0.03}},
    ], [
        {"source": "u", "target": "px", "input": "universe"}, {"source": "cpi", "target": "calm", "input": "x"}, {"source": "u", "target": "calm", "input": "universe"},
        {"source": "px", "target": "mom", "input": "x"}, {"source": "mom", "target": "up", "input": "x"},
        {"source": "calm", "target": "entry", "input": "a"}, {"source": "up", "target": "entry", "input": "b"}, {"source": "entry", "target": "exec", "input": "entry"},
    ])
    assert validate(s) == []
    res = run_backtest(s, provider, BacktestParams("2024-01-01", "2024-12-31", 10_000.0, "SPY"), cache=NodeCache(), receipts=ReceiptStore())
    assert res["summary"]["n_trades"] > 0
    cpi = res["node_outputs"]["cpi"] if "cpi" in res.get("node_outputs", {}) else None
    assert res["warnings"] == []


def test_event_window_surprise_and_fundamental_operators(provider):
    dates = pd.bdate_range("2024-01-01", "2024-12-31")
    bars = provider.get_bars(["AAPL", "MSFT"], "2024-01-01", "2024-12-31")
    ctx = EvalContext(bars=bars.as_dict(), dates=bars.dates, provider=provider, start="2024-01-01", end="2024-12-31")
    from remix_backtest.operators import REGISTRY
    uni = pd.DataFrame(True, index=bars.dates, columns=["AAPL", "MSFT"])
    win = REGISTRY.get("source.event_window").run({"universe": uni}, {"kind": "earnings", "days_before": 1, "days_after": 1}, ctx)
    assert win.dtypes.eq(bool).all() and 6 <= int(win["AAPL"].sum()) <= 15   # four reports a year, three days each
    sur = REGISTRY.get("source.earnings_surprise").run({"universe": uni}, {}, ctx)
    assert sur["AAPL"].notna().sum() > 150 and sur["AAPL"].dropna().nunique() <= 6   # a step function per report
    fund = REGISTRY.get("source.fundamental").run({"universe": uni}, {"field": "earningsPerShare", "lag_days": 45}, ctx)
    assert fund["MSFT"].dropna().nunique() <= 5 and fund["MSFT"].iloc[-1] > 0
    series = REGISTRY.get("source.macro").run({}, {"indicator": "unemployment", "lag_days": -1}, ctx)
    b = REGISTRY.get("transform.broadcast").run({"x": series, "universe": uni}, {}, ctx)
    assert b.shape == uni.shape and (b["AAPL"].dropna() == b["MSFT"].dropna()).all()
    assert all(k in MACRO_CATALOG for k in ("inflation", "fed_funds_rate", "unemployment"))
    assert len(ctx._memo) == 3  # each data set fetched once per run (the two earnings operators share one fetch)


def test_context_without_provider_refuses_alt_sources():
    dates = pd.bdate_range("2024-01-01", "2024-01-31")
    ctx = EvalContext(bars={}, dates=dates)
    with pytest.raises(ValueError, match="needs a data provider"):
        ctx.macro("inflation")

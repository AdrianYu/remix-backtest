"""Regressions from the Nov 16 review of the numbers engine: rotation on next-open fills, cash caps, missing prices,
honest annual figures, the two-week schedule, parameter checks, and when an earnings number becomes tradable."""
import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import _schedule_dates
from remix_backtest.backtest.metrics import MIN_ANNUAL_BARS, periods_per_year, summarize
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.provider import Bars
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate
from remix_backtest.operators import REGISTRY
from remix_backtest.operators.base import EvalContext
from remix_backtest.schema import Strategy
from remix_backtest.testing import FUNDS, rotation


def entry_exit(**params):
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": FUNDS}},
             {"id": "c", "op": "source.prices", "params": {"field": "close"}},
             {"id": "m", "op": "transform.pct_change", "params": {"window": 5}},
             {"id": "dip", "op": "signal.less_than", "params": {"threshold": 0.0}},
             {"id": "x", "op": "execution.entry_exit", "params": {"max_positions": 2, "max_hold_days": 30, **params}}]
    edges = [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "m", "input": "x"},
             {"source": "m", "target": "dip", "input": "x"}, {"source": "dip", "target": "x", "input": "entry"}]
    return Strategy.model_validate({"id": "ee", "name": "ee", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": nodes, "edges": edges})


P = BacktestParams("2024-01-01", "2025-06-30", 10_000.0, "SPY")


def run(s, p=P, provider=None):
    assert validate(s) == []
    return run_backtest(s, provider or SyntheticProvider(), p, receipts=ReceiptStore())


def _cash_after_each_trade(res, cash0=10_000.0):
    cash, out = cash0, []
    for t in res["trades"]:
        cash += t["value"] if t["side"] == "sell" else -t["value"]
        out.append((t["date"], round(cash, 2)))
    return out


# ---------------------------------------------------------------- rotation


def test_next_open_rotation_buys_the_new_pick_the_morning_it_sells_the_old_one():
    res = run(rotation("next_open"))
    by_day: dict[str, set[str]] = {}
    for t in res["trades"]:
        by_day.setdefault(t["date"], set()).add(t["side"])
    rotations = [d for d, sides in by_day.items() if "sell" in sides]
    assert rotations and all("buy" in by_day[d] for d in rotations)  # no month parked in cash between two picks
    same = run(rotation("same_close"))
    assert abs(res["summary"]["total_return"] - same["summary"]["total_return"]) < 0.08  # the two fills tell one story


@pytest.mark.parametrize("fill", ["same_close", "next_open"])
def test_rebalance_never_spends_more_than_the_cash_on_hand(fill):
    res = run(rotation(fill, n=2))
    assert min(c for _, c in _cash_after_each_trade(res)) >= -0.5  # cents of rounding in the trade log, never dollars


def test_a_price_source_with_no_universe_wired_in_reads_the_strategys_tickers_not_the_benchmark():
    res = run(rotation(n=5, tickers=["XLK", "XLE"], wire_universe=False))
    assert {t["ticker"] for t in res["trades"]} == {"XLK", "XLE"}  # SPY is fetched as the benchmark and never traded


class GapProvider(SyntheticProvider):
    """One ticker has no close on one day."""

    def get_bars(self, tickers, start, end):
        b = super().get_bars(tickers, start, end)
        close = b.close.copy()
        close.loc[pd.Timestamp("2024-03-13"), "XLE"] = np.nan
        return Bars(open=b.open, high=b.high, low=b.low, close=close, volume=b.volume)


def test_a_missing_price_does_not_read_as_a_loss_and_a_recovery():
    s = rotation(n=4)  # holds all four, so XLE is about a quarter of the money
    res = run(s, provider=GapProvider())
    eq = pd.Series({e["date"]: e["equity"] for e in res["equity"]})
    day = eq.index.get_loc("2024-03-13")
    assert abs(eq.iloc[day] / eq.iloc[day - 1] - 1) < 0.05 and abs(eq.iloc[day + 1] / eq.iloc[day] - 1) < 0.05
    assert not eq.isna().any()


# ---------------------------------------------------------------- annual figures


def test_a_window_of_days_reports_no_yearly_figures():
    res = run(rotation(), BacktestParams("2025-06-02", "2025-06-06", 10_000.0, "SPY"))
    s = res["summary"]
    assert s["cagr"] is None and s["sharpe"] is None and s["volatility"] is None
    assert isinstance(s["total_return"], float) and isinstance(s["max_drawdown"], float)
    assert all(run(rotation())["summary"][k] is not None for k in ("cagr", "sharpe", "volatility"))


def test_the_yearly_figures_start_at_three_months_of_bars():
    idx = pd.bdate_range("2024-01-01", periods=MIN_ANNUAL_BARS + 1)
    eq = pd.Series(10_000.0 * 1.001 ** np.arange(len(idx)), index=idx)
    assert summarize(eq, None, [])["cagr"] is not None
    assert summarize(eq.iloc[:-1], None, [])["cagr"] is None


def test_a_calendar_with_weekends_is_annualised_over_365_days():
    days = pd.date_range("2024-01-01", periods=366, freq="D")
    assert periods_per_year(days) == 365 and periods_per_year(pd.bdate_range("2024-01-01", periods=250)) == 252
    eq = pd.Series(10_000.0 * np.linspace(1.0, 0.827, len(days)), index=days)  # one calendar year, down 17.3%
    s = summarize(eq, None, [])
    assert abs(s["cagr"] - s["total_return"]) < 0.002  # a year of daily bars is one year, not a year and a half


# ---------------------------------------------------------------- schedule


def test_every_two_weeks_from_a_midweek_start_buys_on_the_first_day_of_every_second_week():
    dates = pd.bdate_range("2024-01-03", "2024-03-29")  # starts on a Wednesday
    got = sorted(_schedule_dates(dates, "every_2_weeks"))
    assert got[0] == pd.Timestamp("2024-01-03")  # the window's first week
    assert all(d.weekday() == 0 for d in got[1:])  # then Mondays, the first trading day of the week
    assert {(b - a).days for a, b in zip(got[1:], got[2:])} == {14}


# ---------------------------------------------------------------- parameters


def test_a_stop_loss_means_the_same_with_either_sign():
    neg, pos = run(entry_exit(stop_loss=-0.05)), run(entry_exit(stop_loss=0.05))
    assert neg["summary"]["n_trades"] == pos["summary"]["n_trades"] and neg["summary"]["total_return"] == pos["summary"]["total_return"]
    stops = [t for t in pos["trades"] if "stop loss" in t["reason"]]
    assert stops and all(t["pnl"] < 0 for t in stops)
    up = run(entry_exit(take_profit=-0.04))
    assert up["summary"]["total_return"] == run(entry_exit(take_profit=0.04))["summary"]["total_return"]


def test_param_types_are_checked_before_anything_runs():
    spec = REGISTRY.get("transform.rolling_mean")
    assert spec.resolve_params({"window": 20.0})["window"] == 20 and isinstance(spec.resolve_params({"window": 20.0})["window"], int)
    for bad in ("20", 20.5, True):
        with pytest.raises(ValueError):
            spec.resolve_params({"window": bad})
    assert spec.resolve_params({"window": None})["window"] == spec.params["window"].default  # null means the default
    with pytest.raises(ValueError, match="list of names"):
        REGISTRY.get("universe.static").resolve_params({"tickers": "AAPL"})  # never read as A, A, P, L
    s = rotation(tickers=["XLK", "XLE"])
    s.nodes[0].params["tickers"] = "XLK"
    assert validate(s) != []


def test_an_after_hours_surprise_is_not_visible_at_that_days_close():
    dates = pd.bdate_range("2026-01-26", "2026-02-06")
    uni = pd.DataFrame(True, index=dates, columns=["AAPL"])
    ev = pd.DataFrame({"date": [pd.Timestamp("2026-01-29")], "known": [pd.Timestamp("2026-01-30")], "eps_actual": [2.0], "eps_surprise_pct": [7.5], "period": ["Q1"]})

    class P:
        def get_events(self, kind, tickers, start, end):
            return {"AAPL": ev}

    ctx = EvalContext(bars={}, dates=dates, provider=P(), start="2026-01-26", end="2026-02-06")
    out = REGISTRY.get("source.earnings_surprise").run({"universe": uni}, {}, ctx)["AAPL"]
    assert pd.isna(out.loc["2026-01-29"]) and out.loc["2026-01-30"] == 7.5

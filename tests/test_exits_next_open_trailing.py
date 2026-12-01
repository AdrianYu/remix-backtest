"""Overnight-only exits and trailing stops on execution.entry_exit."""
import pandas as pd

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.explain import describe
from remix_backtest.operators import REGISTRY
from remix_backtest.schema import Strategy

P = BacktestParams("2024-01-01", "2025-06-30", 10_000, "SPY")


def _always_in(**exec_params):
    return Strategy.model_validate({
        "id": "x", "name": "x", "version": 1, "author": "demo", "lineage": {}, "description": "t",
        "nodes": [
            {"id": "u", "op": "universe.static", "params": {"tickers": ["QQQ", "SPY"]}},
            {"id": "c", "op": "source.prices", "params": {"field": "close"}},
            {"id": "on", "op": "signal.greater_than", "params": {"threshold": 0.0}},
            {"id": "x", "op": "execution.entry_exit", "params": {"max_positions": 2, "fill": "same_close", "slippage_bps": 5, **exec_params}},
        ],
        "edges": [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "on", "input": "x"}, {"source": "on", "target": "x", "input": "entry"}],
    })


def test_next_open_exit_holds_only_overnight():
    res = run_backtest(_always_in(exit_next_open=True), SyntheticProvider(), P, receipts=ReceiptStore())
    trades = res["trades"]
    sells = [t for t in trades if t["side"] == "sell"]
    assert sells and all(t["reason"].startswith("exit: next open") for t in sells)
    # every buy at a close is followed by a sell at the next trading day's open: one round trip per ticker per day
    by_day = {}
    for t in trades:
        by_day.setdefault(t["date"], []).append(t["side"])
    days = sorted(by_day)
    assert by_day[days[0]] == ["buy", "buy"]                      # first day: only buys
    assert sorted(by_day[days[1]]) == ["buy", "buy", "sell", "sell"]  # then sell at open, buy again at close
    assert res["summary"]["n_open"] == 2                          # the last close's buys are still held at the end
    # the opening price was used: a sell's price never equals that day's close for the ticker
    from remix_backtest.backtest.engine import WARMUP_DAYS  # the synthetic walk starts where the fetch starts, so fetch the same window the backtest did
    fetch_start = (pd.Timestamp(P.start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    opens = SyntheticProvider().get_bars(["QQQ", "SPY"], fetch_start, P.end).open["QQQ"]
    s0 = next(t for t in sells if t["ticker"] == "QQQ")
    assert abs(s0["price"] - float(opens.loc[s0["date"]]) * (1 - 0.0005)) < 1e-3  # trade prices are rounded to 4 places


def test_trailing_stop_sells_after_a_fall_from_the_high():
    res = run_backtest(_always_in(trailing_stop=0.05), SyntheticProvider(), P, receipts=ReceiptStore())
    sells = [t for t in res["trades"] if t["side"] == "sell"]
    assert sells and all("trailing stop" in t["reason"] for t in sells)
    # each trailing-stop sell quotes a fall of at least 5% from its high
    for t in sells:
        fall = float(t["reason"].split("trailing stop ")[1].split("%")[0])
        assert fall <= -5.0
    # a loose trail trades less than a tight one
    loose = run_backtest(_always_in(trailing_stop=0.25), SyntheticProvider(), P, receipts=ReceiptStore())
    assert loose["summary"]["n_trades"] < res["summary"]["n_trades"]


def test_params_are_in_the_catalog_and_described_in_plain_words():
    spec = REGISTRY.get("execution.entry_exit")
    assert spec.params["trailing_stop"].default is None and spec.params["exit_next_open"].default is False
    words = describe(_always_in(trailing_stop=0.08, exit_next_open=True))
    text = words if isinstance(words, str) else str(words)
    assert "8.0% from its highest close" in text and "next morning's opening price" in text

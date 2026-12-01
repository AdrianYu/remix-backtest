"""Benchmarks in plain English: the label, and the receipt that carries it."""
from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.benchmarks import benchmark_label
from remix_backtest.backtest.receipts import ReceiptStore


def test_label_reads_as_plain_english():
    assert benchmark_label("SPY") == "SPY, a fund that tracks the S&P 500, the broad US stock market"
    assert benchmark_label("QQQ").startswith("QQQ, a fund that tracks the Nasdaq 100")
    assert benchmark_label("index:DJI") == "DJI, the Dow Jones Industrial Average"
    assert benchmark_label("crypto:BTC") == "BTC, bitcoin"
    assert benchmark_label("XYZ") == "XYZ" and benchmark_label(None) is None


def test_receipt_and_tool_carry_the_label(tech_dip, provider):
    res = run_backtest(tech_dip, provider, BacktestParams("2024-01-02", "2024-12-31", 10_000.0, "QQQ"), receipts=ReceiptStore(), iterations=1)
    assert res["params"]["benchmark"] == "QQQ" and "Nasdaq 100" in res["params"]["benchmark_label"]

"""Cash dividends in the backtester: paid on the ex-date to shares held coming into it, in every execution
mode; the benchmark reinvests its own; and every dollar shows up in the per-ticker breakdown."""
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.engine import ENGINE_REV, _benchmark_with_flows, dividend_calendar
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.graph import validate
from remix_backtest.schema import Strategy


class Paying(SyntheticProvider):
    """Synthetic prices, plus the dividends a test gives it: {ticker: [(ex-date, dollars per share)]}."""

    def __init__(self, paid):
        super().__init__()
        self.paid = paid
        self.history = "test"  # a provider that has dividend records, even when a window holds none

    def get_dividends(self, tickers, start, end):
        out = {}
        for t in tickers:
            rows = [(d, a) for d, a in self.paid.get(t, []) if start <= d <= end]
            if rows:
                out[t] = pd.DataFrame({"date": pd.to_datetime([d for d, _ in rows]), "amount": [a for _, a in rows]})
        return out


def hold(tickers, execution="execution.rebalance", fill="same_close", **params):
    """Buy the tickers on the first day and keep them (monthly rebalance to equal weights; or enter once and never exit)."""
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}}]
    if execution == "execution.entry_exit":
        nodes += [{"id": "c", "op": "source.prices", "params": {"field": "close"}}, {"id": "always", "op": "signal.greater_than", "params": {"threshold": 0.0}},
                  {"id": "x", "op": execution, "params": {"max_positions": len(tickers), "fill": fill, "slippage_bps": 0, **params}}]
        edges = [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "always", "input": "x"}, {"source": "always", "target": "x", "input": "entry"}]
    else:
        nodes += [{"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}}, {"id": "x", "op": execution, "params": {"fill": fill, "slippage_bps": 0, **params}}]
        edges = [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}]
    return Strategy.model_validate({"id": "hold", "name": "hold", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": nodes, "edges": edges})


P = BacktestParams("2024-01-01", "2024-12-31", 10_000.0, "SPY")


def run(s, paid, p=P):
    assert validate(s) == []
    return run_backtest(s, Paying(paid), p, receipts=ReceiptStore())


@pytest.mark.parametrize("execution,extra", [("execution.rebalance", {"rebalance": "monthly"}), ("execution.entry_exit", {}), ("execution.accumulate", {"amount": 100.0, "every": "monthly"})])
@pytest.mark.parametrize("fill", ["same_close", "next_open"])
def test_every_execution_mode_pays_the_dividend_in_cash_on_the_ex_date(execution, extra, fill):
    without = run(hold(["XLE"], execution, fill, **extra), {})
    paid = run(hold(["XLE"], execution, fill, **extra), {"XLE": [("2024-06-12", 0.75), ("2024-09-11", 0.80)]})
    assert without["dividends"] == [] and without["summary"]["dividends_received"] == 0.0 and without["params"]["dividends"] == "paid"
    assert [d["date"] for d in paid["dividends"]] == ["2024-06-12", "2024-09-11"] and all(d["ticker"] == "XLE" and d["qty"] > 0 for d in paid["dividends"])
    first = paid["dividends"][0]
    assert first["per_share"] == 0.75 and abs(first["amount"] - first["qty"] * 0.75) < 0.01
    total = sum(d["amount"] for d in paid["dividends"])
    assert total > 10 and paid["summary"]["dividends_received"] == round(total, 2)
    eq0 = {e["date"]: e["equity"] for e in without["equity"]}
    eq1 = {e["date"]: e["equity"] for e in paid["equity"]}
    assert abs(eq1["2024-06-11"] - eq0["2024-06-11"]) < 0.01  # nothing before the ex-date
    assert eq1["2024-06-12"] - eq0["2024-06-12"] == pytest.approx(first["amount"], abs=0.02)  # the cash arrives that day
    assert paid["summary"]["total_return"] > without["summary"]["total_return"]
    # every dollar is in the per-ticker breakdown: price gains plus dividends add up to the account's profit
    row = next(a for a in paid["attribution"] if a["ticker"] == "XLE")
    assert row["dividends"] == pytest.approx(total, abs=0.02)
    put_in = paid["summary"].get("contributed", 10_000.0)
    assert sum(a["total"] for a in paid["attribution"]) == pytest.approx(paid["equity"][-1]["equity"] - put_in, abs=0.5)


def test_a_share_bought_on_the_ex_date_is_not_paid_and_a_sold_one_is_not_either():
    first_day = run(hold(["XLE"]), {})["equity"][0]["date"]
    assert run(hold(["XLE"]), {"XLE": [(first_day, 5.0)]})["dividends"] == []  # bought at that day's close: not entitled
    two = run(hold(["XLE", "XLK"]), {"XLK": [("2024-06-12", 1.0)]})
    assert {d["ticker"] for d in two["dividends"]} == {"XLK"}  # only the one that paid


def test_an_ex_date_the_calendar_skips_pays_on_the_next_trading_day():
    days = pd.bdate_range("2024-06-10", "2024-06-21")
    cal = dividend_calendar(Paying({"XLE": [("2024-06-15", 0.5), ("2024-06-16", 0.25)], "XLK": [("2024-06-12", 1.0)]}), ["XLE", "XLK"], days, "2024-06-01", "2024-06-30")
    assert cal == {pd.Timestamp("2024-06-17"): {"XLE": 0.75}, pd.Timestamp("2024-06-12"): {"XLK": 1.0}}  # a weekend ex-date lands on Monday
    assert dividend_calendar(SyntheticProvider(), ["XLE"], days, "2024-06-01", "2024-06-30") == {}  # a provider without records


def test_the_benchmark_reinvests_its_own_dividends():
    days = pd.bdate_range("2024-01-01", periods=5)
    flat = pd.Series(100.0, index=days)
    assert list(_benchmark_with_flows(flat, 10_000.0, [])) == [10_000.0] * 5
    paid = _benchmark_with_flows(flat, 10_000.0, [], {days[2]: 2.0})
    assert list(paid.round(2)) == [10_000.0, 10_000.0, 10_200.0, 10_200.0, 10_200.0]  # 2 dollars on a 100-dollar share, back into the fund
    with_deposit = _benchmark_with_flows(flat, 10_000.0, [(days[3], 500.0)], {days[2]: 2.0, days[4]: 1.0})
    assert list(with_deposit.round(2)) == [10_000.0, 10_000.0, 10_200.0, 10_700.0, 10_807.0]  # the deposit earns the later dividend too
    plain = run(hold(["XLE"]), {})["summary"]["benchmark_total_return"]
    richer = run(hold(["XLE"]), {"SPY": [("2024-03-15", 1.6), ("2024-06-21", 1.7), ("2024-09-20", 1.75)]})
    assert richer["summary"]["benchmark_total_return"] > plain and richer["dividends"] == []  # the strategy holds no SPY: it is paid nothing


def test_a_source_without_dividend_records_says_so():
    res = run_backtest(hold(["XLE"]), SyntheticProvider(), P, receipts=ReceiptStore())
    assert res["params"]["dividends"] == "none" and res["dividends"] == [] and res["summary"]["dividends_received"] == 0.0
    assert ENGINE_REV >= 3

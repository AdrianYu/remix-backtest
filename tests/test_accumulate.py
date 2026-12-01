"""Regular purchases: the schedule, scaling, sells, and returns that leave deposits out."""
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams
from remix_backtest.backtest.metrics import twr_index
from remix_backtest.explain import describe
from remix_backtest.schema import Strategy
from remix_backtest.testing import FixedProvider, run_accumulation as run, accumulation as strat


def test_weekly_deposits_buy_on_schedule_and_count_as_money_put_in():
    res = run(strat(["FLAT"]))
    flows = res["cash_flows"]
    weeks = pd.Series(pd.to_datetime([f["date"] for f in flows])).dt.isocalendar().week
    assert len(flows) == weeks.nunique() >= 50 and all(f["amount"] == 100.0 for f in flows)  # one deposit a week, none on day one
    buys = [t for t in res["trades"] if t["side"] == "buy"]
    assert len(buys) == len(flows) + 1 and {t["reason"] for t in buys} == {"scheduled buy"}
    sm = res["summary"]
    assert sm["contributed"] == pytest.approx(1_000.0 + 100.0 * len(flows))
    # a price that never moves: the account grows only by deposits, so the time-weighted return is the trading cost alone
    assert -0.001 < sm["total_return"] <= 0
    assert sm["profit"] == pytest.approx(-0.0005 * sm["contributed"], rel=0.02)  # the 0.05% price penalty on every dollar bought
    assert res["equity"][-1]["contributed"] == sm["contributed"] and res["equity"][0]["contributed"] == 1_000.0
    # the benchmark (FLAT too) got the same money on the same days, so it is worth exactly what went in
    assert sm["benchmark_final_value"] == pytest.approx(sm["contributed"]) and sm["benchmark_total_return"] == 0.0
    assert sm["max_drawdown"] > -0.001  # deposits never show up as a drawdown in reverse


def test_rising_asset_time_weighted_return_matches_the_price_and_profit_is_on_money_put_in():
    res = run(strat(["UP"]), BacktestParams("2024-01-01", "2024-12-31", 1_000.0, "UP"))
    sm = res["summary"]
    eq = res["equity"]
    price_growth = 1.001 ** (len(eq) - 1) - 1
    assert sm["total_return"] == pytest.approx(price_growth, abs=0.002)  # fully invested from day one: tracks the price
    assert 0 < sm["profit_on_contributed"] < sm["total_return"]  # later deposits had less time to grow
    assert sm["benchmark_total_return"] == pytest.approx(price_growth, abs=1e-6)
    assert sm["benchmark_profit"] > sm["profit"]  # the benchmark pays no trading penalty on the same deposits


def test_every_two_weeks_and_monthly_schedules():
    two = run(strat(["FLAT"], every="every_2_weeks"))["cash_flows"]
    monthly = run(strat(["FLAT"], every="monthly"))["cash_flows"]
    weekly = run(strat(["FLAT"]))["cash_flows"]
    assert len(monthly) == 11 and abs(len(two) - len(weekly) / 2) <= 1  # January's first day is the start, not a deposit
    gaps = pd.Series(pd.to_datetime([f["date"] for f in two])).diff().dropna().dt.days
    assert gaps.between(12, 16).all()


def test_scale_input_multiplies_deposits_within_the_cap():
    s = strat(["UP"], scale={"low": 0.005, "high": 0.01, "below": 0.5, "middle": 1.0, "above": 3.0})
    flows = run(s, BacktestParams("2024-01-01", "2024-12-31", 1_000.0, "UP"))["cash_flows"]
    # UP rises ~2.1% a month: above `high` once a month of history exists (the warm-up before the window covers it)
    assert {f["amount"] for f in flows} == {300.0}
    s.nodes[-1].params = {"low": 0.005, "high": 0.01, "below": 0.5, "middle": 1.0, "above": 50.0}
    s.node_map()["x"].params["max_scale"] = 4.0
    capped = run(s, BacktestParams("2024-01-01", "2024-12-31", 1_000.0, "UP"))["cash_flows"]
    assert {f["amount"] for f in capped} == {400.0}


def test_sell_signal_sells_blocks_buying_and_new_money_waits_as_cash():
    # UP is worth 100 x 1.001^n from the fetch start, so it crosses a level part-way through 2024; above it, sell
    bars = FixedProvider().get_bars(["UP"], "2022-11-28", "2024-12-31").close["UP"]
    level = float(bars.loc["2024-07-01":].iloc[0])
    doc = strat(["UP"]).model_dump()
    doc["nodes"] += [{"id": "c2", "op": "source.prices", "params": {"field": "close"}},
                     {"id": "sig", "op": "signal.greater_than", "params": {"threshold": level}}]
    doc["edges"] += [{"source": "u", "target": "c2", "input": "universe"}, {"source": "c2", "target": "sig", "input": "x"},
                     {"source": "sig", "target": "x", "input": "sell"}]
    res = run(Strategy.model_validate(doc), BacktestParams("2024-01-01", "2024-12-31", 1_000.0, "UP"))
    sells = [t for t in res["trades"] if t["side"] == "sell"]
    assert len(sells) == 1 and sells[0]["reason"] == "exit: sell signal" and sells[0]["date"] >= "2024-07-01"
    assert not [t for t in res["trades"] if t["side"] == "buy" and t["date"] > sells[0]["date"]]  # the signal stays on: nothing is bought back
    late_flows = [f for f in res["cash_flows"] if f["date"] > sells[0]["date"]]
    assert late_flows and res["summary"]["n_open"] == 0  # new money kept arriving and waits as cash
    assert res["summary"]["final_value"] == pytest.approx(res["equity"][-1]["equity"])


def test_next_open_fills_and_walk_forward_ignore_deposits():
    res = run(strat(["FLAT"], fill="next_open"))
    buys = [t for t in res["trades"] if t["side"] == "buy"]
    flows = {f["date"] for f in res["cash_flows"]}
    assert buys and not any(t["date"] in flows for t in buys[1:])  # bought the morning after the money arrived
    wf = res["robustness"]["walk_forward"][0]
    assert -0.002 < wf["oos_return"] <= 0  # flat price: only the trading penalty in the unseen half, never the deposits


def test_twr_index_without_flows_is_equity_over_first():
    eq = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2024-01-01", periods=3))
    assert list(twr_index(eq).round(6)) == [1.0, 1.1, 0.99]
    with_flow = twr_index(pd.Series([100.0, 210.0, 210.0], index=eq.index), [(eq.index[1], 100.0)])
    assert list(with_flow.round(6)) == [1.0, 1.1, 1.1]


def test_operator_catalog_and_plain_description():
    words = describe(strat(["SPY", "QQQ"], every="every_2_weeks", amount=250.0))
    text = words if isinstance(words, str) else str(words)
    assert "adds $250 of new money every two weeks" in text

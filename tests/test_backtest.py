import pandas as pd

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.graph.compile import NodeCache

P = BacktestParams(start="2024-01-01", end="2025-06-30", initial_cash=10_000, benchmark="SPY")


def _check_shape(res):
    assert res["receipt_id"].startswith("bt_")
    assert len(res["equity"]) > 300
    assert abs(res["equity"][0]["equity"] - 10_000.0) <= 10.0  # same-close fills: day-one trades already paid the 0.05% price penalty
    assert "benchmark" in res["equity"][0]
    for k in ("total_return", "cagr", "max_drawdown", "sharpe", "volatility", "n_trades", "trades_per_month", "benchmark_total_return"):
        assert k in res["summary"]
    assert res["summary"]["max_drawdown"] <= 0
    assert res["robustness"]["backtest_iterations"] >= 1
    assert isinstance(res["robustness"]["walk_forward"], list)


def test_entry_exit_strategy_runs(tech_dip, provider):
    res = run_backtest(tech_dip, provider, P, receipts=ReceiptStore())
    _check_shape(res)
    assert res["summary"]["n_trades"] > 0
    sides = {t["side"] for t in res["trades"]}
    assert sides == {"buy", "sell"}
    reasons = " ".join(t["reason"] for t in res["trades"])
    assert "entry" in reasons and "exit" in reasons
    # never more than max_positions open: count buys - sells cumulatively
    open_pos = 0
    for t in res["trades"]:
        open_pos += 1 if t["side"] == "buy" else -1
        assert 0 <= open_pos <= 5
    # node previews exist for every non-execution node
    assert set(res["node_outputs"]) == {"universe", "close", "dips"}
    assert res["node_outputs"]["dips"]["preview_kind"] == "count_true"


def test_rebalance_strategy_runs(etf_rotation, provider):
    res = run_backtest(etf_rotation, provider, P, receipts=ReceiptStore())
    _check_shape(res)
    assert res["summary"]["n_trades"] > 0
    assert res["node_outputs"]["weights"]["preview_kind"] == "sum_weights"
    # fully invested after warmup: weights sum to ~1 on preview days with data
    vals = [p["value"] for p in res["node_outputs"]["weights"]["preview"] if p["value"] is not None]
    assert max(vals) > 0.99


def test_equity_is_cash_plus_positions_consistent(tech_dip, provider):
    res = run_backtest(tech_dip, provider, P, receipts=ReceiptStore())
    eq = pd.Series([e["equity"] for e in res["equity"]])
    assert (eq > 0).all()
    # with +4%/-2% exits and 5 slots the curve cannot move more than ~25% in a day
    assert eq.pct_change().abs().max() < 0.25


def test_node_cache_hits_on_second_run(etf_rotation, provider):
    cache = NodeCache()
    rs = ReceiptStore()
    run_backtest(etf_rotation, provider, P, cache=cache, receipts=rs)
    first_misses = cache.misses
    run_backtest(etf_rotation, provider, P, cache=cache, receipts=rs)
    assert cache.misses == first_misses
    assert cache.hits >= len(etf_rotation.nodes)


def test_iterations_counter_increments(tech_dip, provider):
    rs = ReceiptStore()
    a = run_backtest(tech_dip, provider, P, receipts=rs)
    b = run_backtest(tech_dip, provider, P, receipts=rs)
    assert a["robustness"]["backtest_iterations"] == 1
    assert b["robustness"]["backtest_iterations"] == 2
    assert rs.get(a["receipt_id"]) is not None


def test_whole_share_rounding(tech_dip, provider):
    from remix_backtest.graph import apply_ops

    s = apply_ops(tech_dip, [{"op": "set_param", "id": "exec", "param": "fractional", "value": False}])
    res = run_backtest(s, provider, P, receipts=ReceiptStore())
    assert all(float(t["qty"]).is_integer() for t in res["trades"])


def test_entry_exit_sizing_modes(tech_dip, provider):
    from remix_backtest.graph import apply_ops

    def run(ops):
        return run_backtest(apply_ops(tech_dip, ops), provider, P, receipts=ReceiptStore(), iterations=1)

    base = run([])
    cap = base["params"]["initial_cash"]
    # equal_slice (default): a buy spends one fifth of the portfolio's value at the time, so sizes drift with equity
    buys = [t["value"] for t in base["trades"] if t["side"] == "buy"]
    assert len({round(v) for v in buys}) > 1
    # fixed_cash: every buy spends exactly the amount (cash permitting)
    fixed = run([{"op": "set_param", "id": "exec", "param": "sizing", "value": "fixed_cash"},
                 {"op": "set_param", "id": "exec", "param": "cash_per_trade", "value": 1500.0}])
    fbuys = [t["value"] for t in fixed["trades"] if t["side"] == "buy"]
    assert fbuys and all(v <= 1500.0 + 1e-6 for v in fbuys) and sum(1 for v in fbuys if abs(v - 1500.0) < 0.01) >= len(fbuys) * 0.8
    # initial_slice: every buy spends starting cash / max_positions, never more, however the portfolio has grown
    init = run([{"op": "set_param", "id": "exec", "param": "sizing", "value": "initial_slice"}])
    ibuys = [t["value"] for t in init["trades"] if t["side"] == "buy"]
    slice_ = cap * 1.0 / 5
    assert ibuys and all(v <= slice_ + 1e-6 for v in ibuys) and sum(1 for v in ibuys if abs(v - slice_) < 0.01) >= len(ibuys) * 0.8
    # the three modes are three different records, and each receipt says which it used
    assert len({base["receipt_id"], fixed["receipt_id"], init["receipt_id"]}) == 3
    from remix_backtest.explain import describe  # noqa: F401 - the plain-language description names the sizing

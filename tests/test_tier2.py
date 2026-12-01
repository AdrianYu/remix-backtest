"""Iteration counts follow the caller, a win rate that counts open positions, and open positions on the receipt."""
from __future__ import annotations

import pandas as pd

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.metrics import summarize
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.graph import apply_ops


P = BacktestParams("2024-01-02", "2024-12-31", 10_000.0, "SPY")


def test_iterations_follow_the_caller_not_the_slug(tech_dip, provider):
    rs = ReceiptStore()
    a = run_backtest(tech_dip, provider, P, receipts=rs, iterations=1)
    b = run_backtest(tech_dip, provider, P, receipts=rs, iterations=1)  # another session, same slug: still its first run
    c = run_backtest(tech_dip, provider, P, receipts=rs, iterations=3)
    assert (a["robustness"]["backtest_iterations"], b["robustness"]["backtest_iterations"], c["robustness"]["backtest_iterations"]) == (1, 1, 3)
    d = run_backtest(tech_dip, provider, P, receipts=rs)  # no caller count: the store's coarse counter
    assert d["robustness"]["backtest_iterations"] == 1


def test_win_rate_counts_open_positions():
    eq = pd.Series([100.0, 101.0, 99.0], index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    trades = [{"side": "buy", "pnl": None}, {"side": "sell", "pnl": 5.0}, {"side": "sell", "pnl": 2.0}]
    closed_only = summarize(eq, None, trades)
    assert closed_only["win_rate"] == 1.0 and closed_only["n_open"] == 0 and closed_only["unrealized_pnl"] == 0.0
    with_open = summarize(eq, None, trades, [{"ticker": "AAA", "pnl": -40.0}, {"ticker": "BBB", "pnl": 1.0}])
    assert with_open["win_rate"] == 0.75  # 3 winners of 4 outcomes: the losing open holding now counts
    assert with_open["n_open"] == 2 and with_open["unrealized_pnl"] == -39.0


def test_receipt_lists_open_positions_marked_at_last_close(tech_dip, provider):
    # a strategy that never exits keeps everything open: the record must say so
    never = apply_ops(tech_dip, [{"op": "set_param", "id": "exec", "param": "max_hold_days", "value": 10_000},
                                 {"op": "set_param", "id": "exec", "param": "take_profit", "value": 100.0},
                                 {"op": "set_param", "id": "exec", "param": "stop_loss", "value": -1.0}])
    res = run_backtest(never, provider, P, receipts=ReceiptStore(), iterations=1)
    opens = res["open_positions"]
    assert opens and res["summary"]["n_open"] == len(opens)
    for o in opens:
        assert o["mark_date"] == res["equity"][-1]["date"] and set(o) >= {"ticker", "qty", "avg_cost", "mark_price", "pnl"}
    assert res["summary"]["unrealized_pnl"] == round(sum(o["pnl"] for o in opens), 2)
    assert res["summary"]["win_rate"] is not None

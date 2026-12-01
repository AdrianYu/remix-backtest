"""Per-stock attribution: each ticker's contribution to the shared pot's P&L, summing to the portfolio's P&L."""
from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore

P = BacktestParams("2024-01-02", "2024-12-31", 10_000.0, "SPY")


def test_contributions_sum_to_portfolio_pnl(tech_dip, etf_rotation, provider):
    for strat in (tech_dip, etf_rotation):
        res = run_backtest(strat, provider, P, receipts=ReceiptStore(), iterations=1)
        attr = res["attribution"]
        assert attr and attr == sorted(attr, key=lambda a: -a["total"])
        total = sum(a["total"] for a in attr)
        pnl = res["equity"][-1]["equity"] - P.initial_cash
        assert abs(total - pnl) < 0.05 * max(1, len(attr)), (total, pnl)
        assert {a["ticker"] for a in attr} == {t["ticker"] for t in res["trades"]}
        for a in attr:
            assert abs(a["realized"] + a["unrealized"] - a["total"]) < 0.02
            sells = [t for t in res["trades"] if t["ticker"] == a["ticker"] and t["side"] == "sell"]
            assert a["sells"] == len(sells) and a["wins"] == sum(1 for t in sells if t["pnl"] > 0)
            assert abs(a["realized"] - sum(t["pnl"] for t in sells)) < 0.05
            curve = res["contribution"][a["ticker"]]
            assert curve[-1]["date"] == res["equity"][-1]["date"] and abs(curve[-1]["pnl"] - a["total"]) < 0.02

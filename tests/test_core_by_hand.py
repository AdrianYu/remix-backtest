"""Small backtests whose whole outcome is worked out by hand.

Each scenario runs on a few days of made-up prices defined here, with signals that fire on chosen days only, so every
decision the rule makes is obvious. The comments work each record out; the asserts hold the engine to it, to the cent
where the receipt rounds and exactly where it does not.

The signals ride on the volume column: `source.volume` -> `signal.greater_than(0.5)` is true on exactly the days a
ticker's volume is set to 1. No daily execution rule reads the volume, so it changes nothing else.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.intraday import simulate_intraday
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.data.provider import Bars
from remix_backtest.graph import validate
from remix_backtest.operators import REGISTRY
from remix_backtest.schema import Strategy

# twelve trading days: Mon Jan 29 .. Tue Feb 13, 2024. d3 (Thu Feb 1) is the first day of February; d5 (Mon Feb 5)
# and d10 (Mon Feb 12) are the first days of the next two calendar weeks.
DAYS = pd.DatetimeIndex(["2024-01-29", "2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-05",
                         "2024-02-06", "2024-02-07", "2024-02-08", "2024-02-09", "2024-02-12", "2024-02-13"])
D = [str(d.date()) for d in DAYS]

# the path most scenarios trade:  d0   d1   d2   d3   d4   d5   d6   d7   d8   d9  d10  d11
P_CLOSE = [100, 104, 112, 106, 98, 101, 94, 96, 96, 96, 96, 96]
P_OPEN = [99, 102, 105, 111, 103, 99, 100, 93, 96, 96, 96, 96]


def flat(x):
    return [x] * len(DAYS)


class HandMade:
    """Fixed bars on DAYS. `prices`: ticker -> {"open": [...], "close": [...], "on": [days the signal is true]}.
    `dividends`: ticker -> [(ex-date, dollars per share)]."""

    def __init__(self, prices, dividends=None):
        self.prices, self.divs = prices, dividends or {}

    def get_bars(self, tickers, start, end):
        keep = (DAYS >= pd.Timestamp(start)) & (DAYS <= pd.Timestamp(end))
        f = {k: {} for k in ("open", "high", "low", "close", "volume")}
        for t in tickers:
            p = self.prices[t]
            o, c = np.array(p["open"], dtype=float), np.array(p["close"], dtype=float)
            f["open"][t], f["close"][t] = o, c
            f["high"][t], f["low"][t] = np.maximum(o, c), np.minimum(o, c)
            f["volume"][t] = np.array([1.0 if i in p.get("on", ()) else 0.0 for i in range(len(DAYS))])
        return Bars(**{k: pd.DataFrame(v, index=DAYS)[keep] for k, v in f.items()})

    def get_dividends(self, tickers, start, end):
        return {t: pd.DataFrame({"date": pd.to_datetime([d for d, _ in rows]), "amount": [a for _, a in rows]})
                for t, rows in self.divs.items() if t in tickers}


def strategy(nodes, edges):
    s = Strategy.model_validate({"id": "h", "name": "h", "version": 1, "lineage": {}, "nodes": nodes, "edges": edges})
    assert validate(s) == [], [e.message for e in validate(s)]
    return s


def on_signal(tickers, **x):
    """execution.entry_exit, entering a ticker on the days its signal is set."""
    return strategy([{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
                     {"id": "v", "op": "source.volume", "params": {}},
                     {"id": "sig", "op": "signal.greater_than", "params": {"threshold": 0.5}},
                     {"id": "x", "op": "execution.entry_exit", "params": {"slippage_bps": 0, **x}}],
                    [{"source": "u", "target": "v", "input": "universe"}, {"source": "v", "target": "sig", "input": "x"},
                     {"source": "sig", "target": "x", "input": "entry"}])


def equal_weights(op, tickers, **x):
    """Equal weights over `tickers`, every day, into `op`."""
    return strategy([{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
                     {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
                     {"id": "x", "op": op, "params": x}],
                    [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"}])


def run(s, provider, cash=10_000.0):
    return run_backtest(s, provider, BacktestParams(D[0], D[-1], cash, None), receipts=ReceiptStore(), iterations=1)


def path(on=()):
    return {"open": P_OPEN, "close": P_CLOSE, "on": on}


def equity(r):
    return [e["equity"] for e in r["equity"]]


def cents(xs):
    return [round(x + 1e-9, 2) for x in xs]


def brief(r):
    return [(t["date"], t["side"], t["qty"], t["price"], t["value"], t["at"]) for t in r["trades"]]


# ---------------------------------------------------------------- buy and hold through execution.rebalance


def test_buy_and_hold_at_the_close_pays_the_penalty_out_of_the_slice():
    # 10 bps penalty: a buy pays 100 x 1.001 = 100.1. Day one is a rebalance day: the target is all of 10,000; the
    # shares are sized so shares x 100.1 = 10,000, i.e. q = 10000 / 100.1 = 99.9000999.
    # Feb 1 is the next monthly rebalance: the target in shares is equity / close = exactly what is held, so no trade.
    # Equity is q x close each day; on day one 99.9000999 x 100 = 9990.01 (the 9.99 penalty is the loss).
    r = run(equal_weights("execution.rebalance", ["AAA"], rebalance="monthly", fill="same_close", slippage_bps=10), HandMade({"AAA": path()}))
    q = 10_000 / 100.1
    assert brief(r) == [(D[0], "buy", 99.9001, 100.1, 10_000.0, "close")]
    assert equity(r) == cents([q * c for c in P_CLOSE])
    assert equity(r)[:3] == [9990.01, 10389.61, 11188.81]
    assert r["costs"]["price_penalty"] == 9.99
    assert r["summary"]["total_return"] == round(96 / 100 - 1, 6)  # measured from the first close


def test_buy_and_hold_at_the_next_open_is_capped_by_the_cash():
    # Decided at d0's close, filled at d1's open, 102. Target shares 10000 / 102 = 98.0392; with the penalty they would
    # cost 98.0392 x 102.102 = 10,010 > 10,000, so the buy is cut to what the cash buys: 10000 / 102.102 = 97.941274.
    # d0 holds only cash: 10,000. From d1 on: q x close. The Feb 1 decision fills at Feb 2's open at the same shares.
    r = run(equal_weights("execution.rebalance", ["AAA"], rebalance="monthly", fill="next_open", slippage_bps=10), HandMade({"AAA": path()}))
    q = 10_000 / 102.102
    assert brief(r) == [(D[1], "buy", 97.941274, 102.102, 10_000.0, "open")]
    assert equity(r) == [10_000.0] + cents([q * c for c in P_CLOSE[1:]])
    assert equity(r)[1] == 10185.89


@pytest.mark.parametrize("fill", ["same_close", "next_open"])
def test_buy_and_hold_in_whole_shares_keeps_the_change_in_cash(fill):
    if fill == "same_close":
        # floor(10000 / 100.1) = floor(99.90) = 99 shares at 100.1 = 9,909.90; cash 90.10. Equity 90.10 + 99 x close.
        # Feb 1: floor((90.10 + 99 x 106) / 106) = floor(99.85) = 99: nothing to trade.
        expected_trade, cash, first = (D[0], "buy", 99.0, 100.1, 9909.9, "close"), 90.10, 0
    else:
        # At d1's open: floor(10000 / 102) = 98 shares would cost 98 x 102.102 = 10,005.996 > 10,000, so the buy is cut
        # to floor(10000 / 102.102) = 97 shares, 9,903.894 -> 9,903.89 listed; cash 96.106.
        expected_trade, cash, first = (D[1], "buy", 97.0, 102.102, 9903.89, "open"), 96.106, 1
    r = run(equal_weights("execution.rebalance", ["AAA"], rebalance="monthly", fill=fill, slippage_bps=10, fractional=False), HandMade({"AAA": path()}))
    n = expected_trade[2]
    assert brief(r) == [expected_trade]
    assert equity(r) == [10_000.0] * first + cents([cash + n * c for c in P_CLOSE[first:]])
    assert equity(r)[first] == (9990.10 if fill == "same_close" else 10184.11)


# ---------------------------------------------------------------- two tickers, 50/50, across a month boundary


def two_funds():
    #            d0   d1   d2   d3   d4 ...
    a = [100, 105, 110, 115, 120] + [120] * 7
    b = [50, 48, 45, 40, 42] + [42] * 7
    return HandMade({"AAA": {"open": a, "close": a}, "BBB": {"open": b, "close": b}})


def test_a_fifty_fifty_monthly_rebalance_sells_the_winner_and_buys_the_loser_on_the_first_day_of_the_month():
    # d0: 5,000 each: 50 AAA at 100, 100 BBB at 50.
    # Not traded on Jan 30 and 31. Feb 1 (d3): equity 50 x 115 + 100 x 40 = 9,750; each target 4,875:
    #   AAA 4875 / 115 = 42.391304 shares: sell 7.608696 at 115 = 875.00, realising (115 - 100) x 7.608696 = 114.13;
    #   BBB 4875 / 40 = 121.875 shares: buy 21.875 at 40 = 875.00.
    # d4: 42.391304 x 120 + 121.875 x 42 = 5,086.96 + 5,118.75 = 10,205.71, and flat after.
    r = run(equal_weights("execution.rebalance", ["AAA", "BBB"], rebalance="monthly", fill="same_close", slippage_bps=0), two_funds())
    assert brief(r) == [(D[0], "buy", 50.0, 100.0, 5000.0, "close"), (D[0], "buy", 100.0, 50.0, 5000.0, "close"),
                        (D[3], "sell", 7.608696, 115.0, 875.0, "close"), (D[3], "buy", 21.875, 40.0, 875.0, "close")]
    assert r["trades"][2]["pnl"] == 114.13
    assert equity(r) == [10_000.0, 10_050.0, 10_000.0, 9_750.0] + [10_205.71] * 8


def test_a_fifty_fifty_monthly_rebalance_in_whole_shares():
    # Feb 1: AAA floor(4875 / 115) = 42: sell 8 at 115 = 920, realising 8 x 15 = 120. BBB floor(4875 / 40) = 121:
    # buy 21 at 40 = 840. Cash 920 - 840 = 80. d4: 42 x 120 + 121 x 42 + 80 = 5,040 + 5,082 + 80 = 10,202.
    r = run(equal_weights("execution.rebalance", ["AAA", "BBB"], rebalance="monthly", fill="same_close", slippage_bps=0, fractional=False), two_funds())
    assert brief(r)[2:] == [(D[3], "sell", 8.0, 115.0, 920.0, "close"), (D[3], "buy", 21.0, 40.0, 840.0, "close")]
    assert r["trades"][2]["pnl"] == 120.0
    assert equity(r)[3:5] == [9_750.0, 10_202.0]
    assert r["open_positions"] == [
        {"ticker": "AAA", "qty": 42.0, "avg_cost": 100.0, "entry_date": D[0], "mark_date": D[-1], "mark_price": 120.0, "pnl": 840.0},
        {"ticker": "BBB", "qty": 121.0, "avg_cost": 48.2645, "entry_date": D[0], "mark_date": D[-1], "mark_price": 42.0, "pnl": round((42 - 5840 / 121) * 121, 2)}]


# ---------------------------------------------------------------- entry and exit: each exit on a known day

# One position in AAA, its signal true on d0 only, so there is exactly one buy.
#   At the close (same_close): bought at d0's close, 100, 100 shares. The peak starts at 100.
#   At the next open: bought at d1's open, 102, 10000 / 102 = 98.039216 shares; the peak starts at 102.
# Returns on the closes from 100:  d1 +4%   d2 +12%  d3 +6%    d4 -2%    d5 +1%    d6 -6%
#                         from 102: d1 +2.0% d2 +9.8% d3 +3.9%  d4 -3.9%  d5 -1.0%  d6 -7.8%
EXITS = {
    # take profit 9%: at the close, d2 (+12%) sells at 112; at the open, d2 (+9.8%) decides, d3's open (111) sells.
    "take_profit": ({"take_profit": 0.09}, (2, 112.0, "exit: take profit +12.0%"), (3, 111.0, "exit: take profit +9.8%")),
    # stop 5% (written as -0.05): d6 (-6%) sells at 94; at the open d6 (-7.8%) decides and d7's open (93) sells.
    "stop_loss": ({"stop_loss": -0.05}, (6, 94.0, "exit: stop loss -6.0%"), (7, 93.0, "exit: stop loss -7.8%")),
    # trailing 10%: the high close is 112 (d2); d3 is 5.4% under it, d4 (98) 12.5% under: sold at 98, or at d5's open, 99.
    "trailing_stop": ({"trailing_stop": 0.1}, (4, 98.0, "exit: trailing stop -12.5% from its high (-2.0% overall)"),
                      (5, 99.0, "exit: trailing stop -12.5% from its high (-3.9% overall)")),
    # held 3 days: bought d0, d3 is the third day: sold at 106. Bought d1: d4 is the third: sold at d5's open, 99.
    "max_hold_days": ({"max_hold_days": 3}, (3, 106.0, "exit: held 3 days"), (5, 99.0, "exit: held 3 days")),
}


@pytest.mark.parametrize("exit_kind", list(EXITS))
@pytest.mark.parametrize("fill", ["same_close", "next_open"])
def test_each_exit_sells_on_the_day_worked_out_by_hand(exit_kind, fill):
    params, at_close, at_open = EXITS[exit_kind]
    r = run(on_signal(["AAA"], max_positions=1, fill=fill, **params), HandMade({"AAA": path(on=[0])}))
    day, price, reason = at_close if fill == "same_close" else at_open
    q, cost = (100.0, 100.0) if fill == "same_close" else (10_000 / 102, 102.0)
    buy_day, buy_px = (0, 100.0) if fill == "same_close" else (1, 102.0)
    at = "close" if fill == "same_close" else "open"
    assert brief(r) == [(D[buy_day], "buy", round(q, 6), buy_px, 10_000.0, at), (D[day], "sell", round(q, 6), price, round(q * price, 2), at)]
    assert r["trades"][1]["reason"] == reason
    assert r["trades"][1]["pnl"] == round((price - cost) * q, 2)
    # after the sale everything is cash, and stays so: no other day has a signal
    assert equity(r)[-1] == round(q * price, 2) and r["open_positions"] == []


# ---------------------------------------------------------------- day trades, overnight holds, gaps


def test_a_day_trade_buys_at_the_open_and_sells_at_that_days_close():
    # Signals on d0 and d2. d1: buy 10000 / 102 = 98.039216 at the open, sell at the close, 104: 10,196.08 (+196.08).
    # d3: buy 10196.0784 / 111 = 91.856562 at the open 111, sell at the close 106: 9,736.80 (-5 x 91.856562 = -459.28).
    # Nothing is held at any close, so each day's equity is the cash.
    r = run(on_signal(["AAA"], max_positions=1, fill="next_open", exit_same_close=True), HandMade({"AAA": path(on=[0, 2])}))
    q1 = 10_000 / 102
    q2 = q1 * 104 / 111
    assert brief(r) == [(D[1], "buy", round(q1, 6), 102.0, 10_000.0, "open"), (D[1], "sell", round(q1, 6), 104.0, 10_196.08, "close"),
                        (D[3], "buy", round(q2, 6), 111.0, 10_196.08, "open"), (D[3], "sell", round(q2, 6), 106.0, 9_736.80, "close")]
    assert [t.get("pnl") for t in r["trades"]] == [None, 196.08, None, -459.28]
    assert equity(r) == [10_000.0, 10_196.08, 10_196.08] + [9_736.80] * 9


def test_an_overnight_only_strategy_buys_at_the_close_and_sells_at_the_next_open():
    # Signals on d0 and d1. d0: buy 100 at 100. d1 open: sold at 102 (+200), cash 10,200; d1 close: buy
    # 10200 / 104 = 98.076923 at 104. d2 open: sold at 105, 10,298.08 (+98.08).
    r = run(on_signal(["AAA"], max_positions=1, fill="same_close", exit_next_open=True), HandMade({"AAA": path(on=[0, 1])}))
    q2 = 10_200 / 104
    assert brief(r) == [(D[0], "buy", 100.0, 100.0, 10_000.0, "close"), (D[1], "sell", 100.0, 102.0, 10_200.0, "open"),
                        (D[1], "buy", round(q2, 6), 104.0, 10_200.0, "close"), (D[2], "sell", round(q2, 6), 105.0, 10_298.08, "open")]
    assert [t.get("pnl") for t in r["trades"]] == [None, 200.0, None, 98.08]
    assert equity(r) == [10_000.0, 10_200.0] + [10_298.08] * 10


def test_a_gap_condition_buys_when_the_open_is_far_enough_below_and_drops_the_order_when_it_is_not():
    # Day trades that need an open at least 2% below the previous close. Signals on d3 and d5.
    # d4 opens 103 after d3's close of 106: -2.83%, so it buys 10000 / 103 = 97.087379 and sells at the close, 98
    # (-5 x 97.087379 = -485.44). d6 opens 100 after d5's 101: -0.99%, not far enough: the order is dropped.
    r = run(on_signal(["AAA"], max_positions=1, fill="next_open", exit_same_close=True, gap_below=0.02), HandMade({"AAA": path(on=[3, 5])}))
    q = 10_000 / 103
    assert brief(r) == [(D[4], "buy", round(q, 6), 103.0, 10_000.0, "open"), (D[4], "sell", round(q, 6), 98.0, 9_514.56, "close")]
    assert r["trades"][0]["reason"] == "entry: signal true, opened -2.8% from the previous close"
    assert r["trades"][1]["pnl"] == -485.44
    assert equity(r)[-1] == 9_514.56


# ---------------------------------------------------------------- the three sizing modes


@pytest.mark.parametrize("sizing,extra,aaa,bbb,final", [
    # Two slots. AAA's signal on d0, BBB's on d3; a 20% target. AAA: 100, 110, 121 (+21%: sold d2), then 125.
    # equal_slice: d0 buys 10000 / 2 = 5,000 of AAA (50 shares); sold at 121 = 6,050 (+1,050); cash 11,050;
    #   d3: half the portfolio, 5,525, buys 110.5 BBB at 50. End: 5,525 cash + 110.5 x 50 = 11,050.
    ("equal_slice", {}, 50.0, 110.5, 11_050.0),
    # initial_slice: always half the starting cash: 50 AAA, then 5,000 / 50 = 100 BBB. End 11,050.
    ("initial_slice", {}, 50.0, 100.0, 11_050.0),
    # fixed_cash 3,000: 30 AAA (sold 30 x 121 = 3,630, +630), then 60 BBB. End 10,630.
    ("fixed_cash", {"cash_per_trade": 3_000.0}, 30.0, 60.0, 10_630.0),
    # fixed_cash without an amount: the starting cash over the slots, 5,000, like initial_slice.
    ("fixed_cash", {}, 50.0, 100.0, 11_050.0),
])
def test_each_sizing_mode_spends_what_was_worked_out(sizing, extra, aaa, bbb, final):
    a = [100, 110, 121] + [125] * 9
    provider = HandMade({"AAA": {"open": a, "close": a, "on": [0]}, "BBB": {"open": flat(50), "close": flat(50), "on": [3]}})
    r = run(on_signal(["AAA", "BBB"], max_positions=2, fill="same_close", take_profit=0.2, sizing=sizing, **extra), provider)
    assert brief(r) == [(D[0], "buy", aaa, 100.0, aaa * 100, "close"), (D[2], "sell", aaa, 121.0, aaa * 121, "close"),
                        (D[3], "buy", bbb, 50.0, bbb * 50, "close")]
    assert r["trades"][1]["pnl"] == aaa * 21
    assert equity(r)[-1] == final


# ---------------------------------------------------------------- recurring purchases


def test_recurring_purchases_invest_the_starting_cash_then_add_the_amount_on_each_first_day_of_a_week():
    # 1,000 to start, 100 a week, all into AAA at the close. AAA closes as the path, except 80 on d10.
    # d0: 1000 / 100 = 10 units. d5 (Mon Feb 5): +100, 100 / 101 = 0.990099 units. d10 (Mon Feb 12): +100,
    # 100 / 80 = 1.25 units. Equity = units x close: d5 10.990099 x 101 = 1,110.00, d6 10.990099 x 94 = 1,033.07,
    # d10 12.240099 x 80 = 979.21, d11 12.240099 x 96 = 1,175.05.
    c = P_CLOSE[:10] + [80, 96]
    r = run(equal_weights("execution.accumulate", ["AAA"], amount=100.0, every="weekly", fill="same_close", slippage_bps=0),
            HandMade({"AAA": {"open": P_OPEN, "close": c}}), cash=1_000.0)
    u0, u5, u10 = 10.0, 100 / 101, 100 / 80
    assert r["cash_flows"] == [{"date": D[5], "amount": 100.0}, {"date": D[10], "amount": 100.0}]
    assert brief(r) == [(D[0], "buy", 10.0, 100.0, 1_000.0, "close"), (D[5], "buy", round(u5, 6), 101.0, 100.0, "close"),
                        (D[10], "buy", 1.25, 80.0, 100.0, "close")]
    units = [u0] * 5 + [u0 + u5] * 5 + [u0 + u5 + u10] * 2
    assert equity(r) == cents([n * px for n, px in zip(units, c)])
    assert equity(r)[5] == 1_110.0 and equity(r)[10] == 979.21
    assert [e["contributed"] for e in r["equity"]] == [1_000.0] * 5 + [1_100.0] * 5 + [1_200.0] * 2
    assert r["summary"]["contributed"] == 1_200.0 and r["summary"]["final_value"] == round((u0 + u5 + u10) * 96, 2)


def test_recurring_purchases_at_the_next_open_buy_what_the_close_decided():
    # d0's close decides 1,000 -> bought at d1's open, 102: 9.803922 units. d5's close: +100, bought at d6's open, 100:
    # 1 unit. d10's close: +100, bought at d11's open, 96: 1.041667 units.
    r = run(equal_weights("execution.accumulate", ["AAA"], amount=100.0, every="weekly", fill="next_open", slippage_bps=0),
            HandMade({"AAA": path()}), cash=1_000.0)
    assert brief(r) == [(D[1], "buy", round(1000 / 102, 6), 102.0, 1_000.0, "open"), (D[6], "buy", 1.0, 100.0, 100.0, "open"),
                        (D[11], "buy", round(100 / 96, 6), 96.0, 100.0, "open")]
    assert equity(r)[0] == 1_000.0 and equity(r)[5] == round(1000 / 102 * 101 + 100, 2)  # d5: the new 100 waits in cash overnight


# ---------------------------------------------------------------- dividends


def test_a_dividend_is_paid_on_shares_held_coming_into_the_ex_date_and_not_on_shares_bought_that_day():
    # Two slots, fills at the next open. AAA's signal on d0: bought at d1's open, 102, with half of 10,000:
    # 5000 / 102 = 49.019608 shares. BBB's signal on d1: bought at d2's open, 50.
    # Dividends: AAA 1.00 on d2 (Jan 31), BBB 2.00 on d2, AAA 0.50 on Sat Feb 3 (paid on the next day, Mon Feb 5),
    # BBB 1.00 on d6.
    # d2, before the open: AAA's 49.019608 shares are paid 49.02. BBB is not held yet: nothing. Then BBB's buy: half
    # the portfolio at the open, (5049.02 + 49.019608 x 105) / 2 = 5,098.04, capped by the cash, 5,049.02:
    # 5049.019608 / 50 = 100.980392 shares. Cash 0.
    # d5: AAA pays 0.50 x 49.019608 = 24.51. d6: BBB pays 1.00 x 100.980392 = 100.98.
    provider = HandMade({"AAA": path(on=[0]), "BBB": {"open": flat(50), "close": flat(50), "on": [1]}},
                        dividends={"AAA": [("2024-01-31", 1.0), ("2024-02-03", 0.5)], "BBB": [("2024-01-31", 2.0), ("2024-02-06", 1.0)]})
    r = run(on_signal(["AAA", "BBB"], max_positions=2, fill="next_open"), provider)
    qa, qb = 5000 / 102, (5000 + 5000 / 102) / 50
    assert r["params"]["dividends"] == "paid"
    assert r["dividends"] == [
        {"date": D[2], "ticker": "AAA", "per_share": 1.0, "qty": round(qa, 6), "amount": 49.02},
        {"date": D[5], "ticker": "AAA", "per_share": 0.5, "qty": round(qa, 6), "amount": 24.51},
        {"date": D[6], "ticker": "BBB", "per_share": 1.0, "qty": round(qb, 6), "amount": 100.98}]
    assert brief(r)[1] == (D[2], "buy", round(qb, 6), 50.0, 5049.02, "open")
    # d2: 49.019608 x 112 + 100.980392 x 50 = 5,490.20 + 5,049.02 = 10,539.22
    # d5: 49.019608 x 101 + 100.980392 x 50 + 24.51 = 4,950.98 + 5,049.02 + 24.51 = 10,024.51
    assert equity(r)[2] == 10_539.22 and equity(r)[5] == 10_024.51
    assert r["summary"]["dividends_received"] == 174.51
    rows = {a["ticker"]: a for a in r["attribution"]}
    assert rows["AAA"]["dividends"] == 73.53 and rows["BBB"]["dividends"] == 100.98


# ---------------------------------------------------------------- five-minute bars


def one_day_of_bars(px=100.0):
    """Two sessions of 78 flat five-minute bars at `px`: Mar 3 and Mar 4, 2025."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(minutes=570 + 5 * k) for d in ("2025-03-03", "2025-03-04") for k in range(78)])
    f = {k: np.full((len(idx), 1), px) for k in ("open", "high", "low", "close")}
    return idx, f, np.zeros((len(idx), 1), dtype=bool)


def five_minutes(idx, f, entry, **x):
    p = REGISTRY.get("execution.intraday").resolve_params({"slippage_bps": 10, **x})
    return simulate_intraday(idx, f, ["AAA"], entry, None, p, 10_000.0, 0, len(idx) - 1)


def test_inside_one_five_minute_bar_that_holds_both_the_stop_and_the_target_the_stop_is_taken():
    # The rule fires on the 10:00 bar of Mar 4; the buy is at 10:05's open, 100, paying 100.1:
    # 10000 / 100.1 = 99.9000999 shares. Stop 1%: 100.1 x 0.99 = 99.099. Target 1%: 100.1 x 1.01 = 101.101.
    # The 10:15 bar opens at 100 and ranges 98 to 102: both levels inside it. The stop is taken, at its level, 99.099,
    # less the penalty: 99.099 x 0.999 = 98.999901. Proceeds 99.9000999 x 98.999901 = 9,890.10; pnl
    # (98.999901 - 100.1) x 99.9000999 = -109.90.
    idx, f, entry = one_day_of_bars()
    i = int(idx.get_loc(pd.Timestamp("2025-03-04 10:00")))
    entry[i, 0] = True
    f["high"][i + 3, 0], f["low"][i + 3, 0] = 102.0, 98.0
    eq, trades, opens, acct = five_minutes(idx, f, entry, take_profit=0.01, stop_loss=0.01)
    q = 10_000 / 100.1
    assert [(t["side"], t["time"], t["qty"], t["price"], t["value"], t.get("pnl")) for t in trades] == [
        ("buy", "10:05", round(q, 6), 100.1, 10_000.0, None),
        ("sell", "10:15", round(q, 6), 98.9999, round(q * 98.999901, 2), round((98.999901 - 100.1) * q, 2))]
    assert trades[1]["reason"] == "exit: stop loss -1.0%" and round(q * 98.999901, 2) == 9890.10
    assert acct.cash == pytest.approx(q * 99.099 * 0.999, abs=1e-9) and opens == []
    assert eq.loc["2025-03-04"] == pytest.approx(acct.cash, abs=1e-9)


def test_a_five_minute_price_that_opens_beyond_the_stop_sells_at_that_open():
    # Bought as above at 100.1, stop level 99.099. The 10:25 bar opens at 97, already through it: sold at 97 less the
    # penalty, 96.903. pnl (96.903 - 100.1) x 99.9000999 = -319.38.
    idx, f, entry = one_day_of_bars()
    i = int(idx.get_loc(pd.Timestamp("2025-03-04 10:00")))
    entry[i, 0] = True
    f["open"][i + 5, 0], f["high"][i + 5, 0], f["low"][i + 5, 0] = 97.0, 97.5, 96.5
    _, trades, _, acct = five_minutes(idx, f, entry, stop_loss=0.01)
    q = 10_000 / 100.1
    assert [(t["side"], t["time"], t["price"], t.get("pnl")) for t in trades] == [("buy", "10:05", 100.1, None), ("sell", "10:25", 96.903, -319.38)]
    assert acct.cash == pytest.approx(q * 96.903, abs=1e-9)


# ---------------------------------------------------------------- a buy with no money left


def test_a_buy_with_no_cash_left_is_not_made_and_takes_no_slot():
    # Two slots, each buy may spend 10,000 (fixed_cash), take profit 20%, no penalty.
    # d0: AAA's signal: all 10,000 at 129.06 = 77.483341 shares. Cash: none.
    # d1: BBB's signal: a slot is free but there is no money: nothing is bought.
    # d2: AAA closes at 160 (+24%): sold for 77.483341 x 160 = 12,397.33. Two free slots.
    # d3: CCC and DDD signal: CCC (first alphabetically) gets 10,000 at 50 = 200 shares; DDD the remaining 2,397.33 at 40.
    a = [129.06, 129.06] + [160.0] * 10
    provider = HandMade({"AAA": {"open": a, "close": a, "on": [0]}, "BBB": {"open": flat(50), "close": flat(50), "on": [1]},
                         "CCC": {"open": flat(50), "close": flat(50), "on": [3]}, "DDD": {"open": flat(40), "close": flat(40), "on": [3]}})
    r = run(on_signal(["AAA", "BBB", "CCC", "DDD"], max_positions=2, fill="same_close", sizing="fixed_cash", cash_per_trade=10_000.0,
                      take_profit=0.2), provider)
    q = 10_000 / 129.06
    assert [(t["date"], t["side"], t["ticker"]) for t in r["trades"]] == [(D[0], "buy", "AAA"), (D[2], "sell", "AAA"), (D[3], "buy", "CCC"), (D[3], "buy", "DDD")]
    assert r["trades"][3]["value"] == round(q * 160 - 10_000, 2) == 2_397.33
    assert r["trades"][2]["qty"] == 200.0 and r["trades"][3]["qty"] == round((q * 160 - 10_000) / 40, 6)
    assert r["summary"]["n_trades"] == 4 and {a["ticker"] for a in r["attribution"]} == {"AAA", "CCC", "DDD"}
    assert equity(r)[-1] == round(q * 160, 2)  # all of it in CCC and DDD, whose prices never move


# ---------------------------------------------------------------- holdings with no price on a day

NAN = float("nan")


def held_from_d0(close, open_):
    """100 shares of AAA bought at d0's close of 100, held to the end: its signal is on d0 only, it has no exit, no
    penalty."""
    return run(on_signal(["AAA"], max_positions=1, fill="same_close"), HandMade({"AAA": {"open": open_, "close": close, "on": [0]}}))


def test_a_holding_with_no_price_in_the_middle_and_on_the_last_day_is_valued_at_its_last_price_seen():
    # d2 has neither an open nor a close, nor has d11. The last price seen on d2 is d1's close, 104; on d11, d10's
    # close, 96. So with 100 shares (and no cash):
    #   equity        d0 10,000  d1 10,400  d2 10,400  d3 10,600 ... d10 9,600  d11 9,600
    #   contribution  0, 400, 400, 600, -200, 100, -600, -400, -400, -400, -400, -400
    # and at the end the open position is marked at 96: (96 - 100) x 100 = -400, which is AAA's attribution total.
    close = [100, 104, NAN, 106, 98, 101, 94, 96, 96, 96, 96, NAN]
    open_ = [99, 102, NAN, 111, 103, 99, 100, 93, 96, 96, 96, NAN]
    r = held_from_d0(close, open_)
    assert equity(r) == [10_000.0, 10_400.0, 10_400.0, 10_600.0, 9_800.0, 10_100.0, 9_400.0] + [9_600.0] * 5
    assert [pt["pnl"] for pt in r["contribution"]["AAA"]] == [0.0, 400.0, 400.0, 600.0, -200.0, 100.0, -600.0] + [-400.0] * 5
    assert r["open_positions"] == [{"ticker": "AAA", "qty": 100.0, "avg_cost": 100.0, "entry_date": D[0], "mark_date": D[11],
                                    "mark_price": 96.0, "pnl": -400.0}]
    assert r["attribution"][0]["unrealized"] == -400.0 and r["attribution"][0]["total"] == -400.0


def test_a_day_with_an_open_and_no_close_values_a_holding_at_that_open():
    # As above, but d2 and d11 each have an open (105 and 97) and no close. The open is the last price seen:
    # d2: 100 x 105 = 10,500 (contribution 500); d11: 100 x 97 = 9,700, the position marked at 97, -300.
    close = [100, 104, NAN, 106, 98, 101, 94, 96, 96, 96, 96, NAN]
    open_ = [99, 102, 105, 111, 103, 99, 100, 93, 96, 96, 96, 97]
    r = held_from_d0(close, open_)
    assert equity(r)[2] == 10_500.0 and equity(r)[11] == 9_700.0
    assert r["contribution"]["AAA"][2]["pnl"] == 500.0 and r["contribution"]["AAA"][11]["pnl"] == -300.0
    assert r["open_positions"][0]["mark_price"] == 97.0 and r["open_positions"][0]["pnl"] == -300.0
    assert r["attribution"][0]["total"] == -300.0


def test_a_ticker_bought_again_on_a_day_with_no_close_is_valued_at_that_buys_market_price():
    # Fills at the next open, 10 bps, one slot, sold after holding 2 days. AAA's signal on d0 and on d4.
    # d1 open 102: 10000 / 102.102 = 97.941274 shares. Held 2 days at d3's close: sold at d4's open, 103, receiving
    # 103 x 0.999 = 102.897: cash C = 97.941274 x 102.897 = 10,077.86.
    # d4's signal: bought at d5's open, 99, paying 99.099: C / 99.099 shares. d5 has no close. The holding is new, so the
    # last price seen for it is its buy's market price, 99 (not 103 or 106 from the earlier holding): equity on d5 is
    # C / 99.099 x 99 = C / 1.001 = 10,067.80.
    close = [100, 104, 112, 106, 98, NAN, 94, 96, 96, 96, 96, 96]
    r = run(on_signal(["AAA"], max_positions=1, fill="next_open", slippage_bps=10, max_hold_days=2),
            HandMade({"AAA": {"open": P_OPEN, "close": close, "on": [0, 4]}}))
    q1 = 10_000 / 102.102
    c = q1 * 102.897
    assert brief(r)[:3] == [(D[1], "buy", round(q1, 6), 102.102, 10_000.0, "open"), (D[4], "sell", round(q1, 6), 102.897, round(c, 2), "open"),
                            (D[5], "buy", round(c / 99.099, 6), 99.099, round(c, 2), "open")]
    assert equity(r)[4] == round(c, 2) == 10_077.86
    assert equity(r)[5] == round(c / 1.001, 2) == 10_067.80


def test_a_zero_close_is_no_price_and_does_not_trigger_a_stop():
    # 100 shares bought at d0's close of 100, a 5% stop, no penalty. d2's close is 0: that is no price, so nothing is
    # judged that day, and the holding is valued at d2's open, 105: 10,500. The stop fires on d6 (94, -6%): sold at 94.
    close = [100, 104, 0.0, 106, 98, 101, 94, 96, 96, 96, 96, 96]
    r = run(on_signal(["AAA"], max_positions=1, fill="same_close", stop_loss=-0.05), HandMade({"AAA": {"open": P_OPEN, "close": close, "on": [0]}}))
    assert brief(r) == [(D[0], "buy", 100.0, 100.0, 10_000.0, "close"), (D[6], "sell", 100.0, 94.0, 9_400.0, "close")]
    assert r["trades"][1]["reason"] == "exit: stop loss -6.0%"
    assert equity(r)[2] == 10_500.0


def test_a_zero_close_does_not_decide_a_sale_for_the_next_open_either():
    # The same with fills at the next open, where a stop wrongly triggered by the zero would really sell (at a close
    # the sale at a price of zero is refused anyway). The signal on d0 buys at d1's open, 102: 10,000 / 102 = 98.039216
    # shares. The stop is 5% under 102, so 96.90. d2's close of 0 is no price: nothing is decided, and nothing is sold
    # at d3's open of 111. d4 closes at 98 (-3.9%, held). d6 closes at 94 (-7.8%): sold at d7's open, 93, for
    # 98.039216 x 93 = 9,117.65.
    close = [100, 104, 0.0, 106, 98, 101, 94, 96, 96, 96, 96, 96]
    r = run(on_signal(["AAA"], max_positions=1, fill="next_open", stop_loss=-0.05), HandMade({"AAA": {"open": P_OPEN, "close": close, "on": [0]}}))
    assert brief(r) == [(D[1], "buy", 98.039216, 102.0, 10_000.0, "open"), (D[7], "sell", 98.039216, 93.0, 9_117.65, "open")]
    assert r["trades"][1]["reason"] == "exit: stop loss -7.8%"


def test_recurring_purchases_at_the_next_open_count_a_holding_being_sold_with_no_close_at_its_last_price_seen():
    # 1,000 to start, 100 a week, equal parts of AAA and BBB, fills at the next open, no penalty. BBB is always 50.
    # d0's close decides 500 each: at d1's open AAA 500 / 102 = 4.901961, BBB 500 / 50 = 10.
    # d5 (Mon Feb 5) is a scheduled day: 100 arrives. AAA's sell signal is on, and AAA has no close that day; its open
    # was 99, the last price seen. So everything goes to BBB, with a budget of the cash plus what AAA should fetch:
    # 100 + 4.901961 x 99 = 585.29. d6's open: AAA sold at 100 = 490.20; BBB bought for 585.29 at 50 = 11.705882.
    # 4.901961 x (100 - 99) = 4.90 is left in cash.
    a_close = [100, 104, 112, 106, 98, NAN, 94, 96, 96, 96, 96, 96]
    s = strategy([{"id": "u", "op": "universe.static", "params": {"tickers": ["AAA", "BBB"]}},
                  {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": 1.0}},
                  {"id": "v", "op": "source.volume", "params": {}},
                  {"id": "out", "op": "signal.greater_than", "params": {"threshold": 0.5}},
                  {"id": "x", "op": "execution.accumulate", "params": {"amount": 100.0, "every": "weekly", "fill": "next_open", "slippage_bps": 0}}],
                 [{"source": "u", "target": "w", "input": "selected"}, {"source": "w", "target": "x", "input": "weights"},
                  {"source": "u", "target": "v", "input": "universe"}, {"source": "v", "target": "out", "input": "x"},
                  {"source": "out", "target": "x", "input": "sell"}])
    provider = HandMade({"AAA": {"open": P_OPEN, "close": a_close, "on": [5]}, "BBB": {"open": flat(50), "close": flat(50)}})
    r = run(s, provider, cash=1_000.0)
    qa = 500 / 102
    budget = 100 + qa * 99
    assert brief(r)[:4] == [(D[1], "buy", round(qa, 6), 102.0, 500.0, "open"), (D[1], "buy", 10.0, 50.0, 500.0, "open"),
                            (D[6], "sell", round(qa, 6), 100.0, round(qa * 100, 2), "open"), (D[6], "buy", round(budget / 50, 6), 50.0, round(budget, 2), "open")]
    assert round(budget, 2) == 585.29
    # d5: the new 100 waits, AAA at its last price seen: 100 + 4.901961 x 99 + 10 x 50 = 1,085.29
    assert equity(r)[5] == round(100 + qa * 99 + 500, 2) == 1_085.29
    # d6: 4.90 cash + (10 + 11.705882) x 50 = 1,090.20
    assert equity(r)[6] == round(qa * 100 - qa * 99 + (10 + budget / 50) * 50, 2) == 1_090.20


def test_a_five_minute_sale_at_the_end_of_the_day_with_no_close_uses_that_bars_open():
    # Bought at 10:05's open, 100, no penalty: 100 shares. The day's last bar, 15:55, opens at 101 and has no close.
    # The forced sale at the end of the day uses the last price seen, that bar's open: 100 x 101 = 10,100.
    idx, f, entry = one_day_of_bars()
    i = int(idx.get_loc(pd.Timestamp("2025-03-04 10:00")))
    entry[i, 0] = True
    j = int(idx.get_loc(pd.Timestamp("2025-03-04 15:55")))
    f["open"][j, 0], f["high"][j, 0], f["close"][j, 0] = 101.0, 101.0, NAN
    eq, trades, opens, acct = five_minutes(idx, f, entry, slippage_bps=0)
    assert [(t["side"], t["time"], t["qty"], t["price"], t["value"]) for t in trades] == [("buy", "10:05", 100.0, 100.0, 10_000.0),
                                                                                          ("sell", "16:00", 100.0, 101.0, 10_100.0)]
    assert trades[1]["reason"] == "exit: end of day +1.0%" and opens == []
    assert eq.loc["2025-03-04"] == 10_100.0

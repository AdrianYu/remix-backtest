"""The account: cash, holdings at average cost, and the record of what happened to them. Every expected number below is
worked out by hand in the comment beside it."""
import json
import math

import pandas as pd
import pytest

from remix_backtest.core import Account, Position, priced

D1, D2, D3 = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-04"), pd.Timestamp("2025-03-05")
NAN = float("nan")


# ------------------------------------------------------------------ buying and selling

def test_a_first_buy_opens_a_position_at_its_price_and_takes_the_cash():
    a = Account(cash=10_000.0)
    assert a.record(D1, "AAA", "buy", 10, 100.05, "entry") is True
    # 10 shares at 100.05 = 1000.50; 10000 - 1000.50 = 8999.50
    assert a.cash == pytest.approx(8999.50, abs=1e-9)
    pos = a.positions["AAA"]
    assert (pos.qty, pos.avg_cost, pos.entry_date, pos.peak) == (10, 100.05, D1, 100.05)


def test_adding_to_a_position_averages_its_cost_and_keeps_the_first_entry_date():
    a = Account(cash=10_000.0)
    a.record(D1, "AAA", "buy", 10, 100.05, "entry")
    a.record(D2, "AAA", "buy", 5, 110.0, "add")
    pos = a.positions["AAA"]
    # (10 x 100.05 + 5 x 110) / 15 = (1000.50 + 550) / 15 = 1550.50 / 15 = 103.366666...
    assert pos.qty == 15 and pos.avg_cost == pytest.approx(103.3666666667, abs=1e-9)
    assert pos.entry_date == D1 and pos.peak == 110.0  # the peak is the higher of the two fill prices
    # 10000 - 1000.50 - 550 = 8449.50
    assert a.cash == pytest.approx(8449.50, abs=1e-9)


def test_a_partial_sell_books_profit_at_average_cost_and_a_full_sell_removes_the_position():
    a = Account(cash=10_000.0)
    a.record(D1, "AAA", "buy", 10, 100.05, "entry")
    a.record(D1, "AAA", "buy", 5, 110.0, "add")  # 15 at 103.3666...
    a.record(D2, "AAA", "sell", 6, 120.0, "trim")
    # (120 - 103.3666...) x 6 = 720 - 620.20 = 99.80
    assert a.realized["AAA"] == pytest.approx(99.80, abs=1e-9) and a.positions["AAA"].qty == 9
    assert a.positions["AAA"].avg_cost == pytest.approx(103.3666666667, abs=1e-9)  # a sell does not move the average cost
    # 8449.50 + 720 = 9169.50
    assert a.cash == pytest.approx(9169.50, abs=1e-9)
    a.record(D3, "AAA", "sell", 9, 100.0, "exit")
    # (100 - 103.3666...) x 9 = 900 - 930.30 = -30.30; realised 99.80 - 30.30 = 69.50; cash 9169.50 + 900 = 10069.50
    assert "AAA" not in a.positions
    assert a.realized["AAA"] == pytest.approx(69.50, abs=1e-9)
    assert a.sells["AAA"] == [pytest.approx(99.80, abs=1e-9), pytest.approx(-30.30, abs=1e-9)]
    assert a.cash == pytest.approx(10069.50, abs=1e-9)
    assert [t["pnl"] for t in a.trades if t["side"] == "sell"] == [99.8, -30.3]


def test_a_position_left_with_less_than_a_billionth_of_a_unit_is_removed_and_one_with_more_is_kept():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 1.0, 10.0, "entry")
    a.record(D2, "AAA", "sell", 1.0 - 1e-10, 10.0, "exit")  # 1e-10 left, under 1e-9
    assert "AAA" not in a.positions
    a.record(D1, "BBB", "buy", 1.0, 10.0, "entry")
    a.record(D2, "BBB", "sell", 0.999999, 10.0, "exit")  # 0.000001 left, over 1e-9
    assert a.positions["BBB"].qty == pytest.approx(1e-6, rel=1e-6)


def test_a_trade_record_has_exactly_these_keys_rounded_as_listed():
    a = Account(cash=1_000.0)
    a.phase = "open"
    a.record(D1, "AAA", "buy", 1 / 3, 123.456789, "entry")
    # qty 0.333333 (6 places); price 123.4568 (4); value 123.456789 / 3 = 41.152263 -> 41.15 (2)
    assert a.trades[-1] == {"date": "2025-03-03", "ticker": "AAA", "side": "buy", "qty": 0.333333, "price": 123.4568, "value": 41.15,
                            "reason": "entry", "at": "open"}
    a.phase = "bar"
    a.record(D2, "AAA", "sell", 1 / 3, 130.0, "exit", time="10:05")
    # value 130 / 3 = 43.3333 -> 43.33; pnl (130 - 123.456789) / 3 = 6.543211 / 3 = 2.181070 -> 2.18
    assert a.trades[-1] == {"date": "2025-03-04", "ticker": "AAA", "side": "sell", "qty": 0.333333, "price": 130.0, "value": 43.33,
                            "reason": "exit", "at": "bar", "pnl": 2.18, "time": "10:05"}


@pytest.mark.parametrize("qty", [0, 0.0, -1.0, NAN])
def test_a_quantity_that_is_zero_negative_or_not_a_number_records_nothing(qty):
    a = Account(cash=1_000.0)
    assert a.record(D1, "AAA", "buy", qty, 10.0, "entry") is False
    assert a.cash == 1_000.0 and a.positions == {} and a.trades == []
    a.record(D1, "AAA", "buy", 1.0, 10.0, "entry")
    assert a.record(D2, "AAA", "sell", qty, 10.0, "exit") is False
    assert a.positions["AAA"].qty == 1.0 and len(a.trades) == 1 and a.realized == {}


# ------------------------------------------------------------------ value

def test_value_is_cash_plus_holdings_and_a_missing_zero_or_negative_price_carries_the_last_one_seen():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")  # cash 500
    # 500 + 10 x 60 = 1100
    assert a.value({"AAA": 60.0}) == pytest.approx(1100.0)
    a.observe({"AAA": 60.0})
    for prices in ({}, {"AAA": NAN}, {"AAA": 0.0}, {"AAA": -5.0}, pd.Series({"AAA": NAN})):
        # carried at 60: 500 + 600 = 1100
        assert a.value(prices) == pytest.approx(1100.0)
        assert a.last_px["AAA"] == 60.0


def test_a_holding_never_seen_and_without_a_price_is_carried_at_its_cost():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 4, 25.0, "entry")  # cash 900
    # 900 + 4 x 25 = 1000
    assert a.value({}) == pytest.approx(1000.0)
    assert "AAA" not in a.last_px


def test_valuing_changes_nothing():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")  # cash 500
    a.observe({"AAA": 60.0})
    # 500 + 10 x 70 = 1200, and 60 stays the remembered price
    assert a.value({"AAA": 70.0}) == pytest.approx(1200.0)
    assert a.last_px == {"AAA": 60.0}
    assert a.value({}) == pytest.approx(1100.0)  # 500 + 10 x 60
    b = Account(cash=1_000.0)
    b.record(D1, "AAA", "buy", 10, 50.0, "entry")
    b.value({"AAA": 70.0})
    assert b.last_px == {}


def test_observe_remembers_only_usable_prices_and_only_for_holdings():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 1, 50.0, "entry")
    a.record(D1, "BBB", "buy", 1, 20.0, "entry")
    a.observe({"AAA": 55.0, "BBB": 21.0, "CCC": 9.0})        # CCC is not held: not remembered
    assert a.last_px == {"AAA": 55.0, "BBB": 21.0}
    for bad in (NAN, 0.0, -3.0):
        a.observe({"AAA": bad})                                # not a usable price: 55 stays
        assert a.last_px["AAA"] == 55.0
    a.observe(pd.Series({"AAA": 56.0}))                        # BBB missing from these prices: 21 stays
    assert a.last_px == {"AAA": 56.0, "BBB": 21.0}


def test_price_of_is_the_price_then_the_last_one_seen_then_the_cost():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 2, 40.0, "entry")
    a.record(D1, "AAA", "buy", 2, 50.0, "add")                 # cost (2 x 40 + 2 x 50) / 4 = 45
    assert a.price_of("AAA", {"AAA": 47.5}) == 47.5
    for missing in ({}, {"AAA": NAN}, {"AAA": 0.0}, {"AAA": -1.0}):
        assert a.price_of("AAA", missing) == pytest.approx(45.0)   # never seen: its cost
    a.observe({"AAA": 48.0})
    for missing in ({}, {"AAA": NAN}, {"AAA": 0.0}, {"AAA": -1.0}):
        assert a.price_of("AAA", missing) == 48.0              # the last one seen
    assert a.price_of("AAA", {"AAA": 46.0}) == 46.0            # a usable price always wins


@pytest.mark.parametrize("px, ok", [(1.0, True), (1e-12, True), (0.0, False), (-1.0, False), (NAN, False), (float("inf"), True)])
def test_priced_accepts_only_a_positive_number(px, ok):
    assert priced(px) is ok


def test_a_ticker_sold_out_forgets_its_remembered_price_and_a_rebuy_does_not_inherit_it():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")
    a.observe({"AAA": 80.0})
    a.record(D2, "AAA", "sell", 10, 80.0, "exit")
    assert "AAA" not in a.last_px
    a.record(D3, "AAA", "buy", 1, 30.0, "entry again")
    # no price today: valued at its new cost, 30, not at the 80 remembered for the earlier holding
    assert a.price_of("AAA", {}) == 30.0
    assert a.open_positions(D3, {})[0]["mark_price"] == 30.0

# ------------------------------------------------------------------ dividends and deposits

def test_dividends_are_paid_on_shares_held_and_summed_into_income_and_payouts():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")  # cash 500
    divs = {D2: {"AAA": 0.5, "BBB": 1.0}, D3: {"AAA": 0.25}}
    a.pay_dividends(D2, divs)
    # 10 x 0.50 = 5.00; BBB is not held, so it pays nothing
    assert a.cash == pytest.approx(505.0) and a.income == {"AAA": pytest.approx(5.0)}
    a.pay_dividends(D3, divs)
    # 10 x 0.25 = 2.50; income 5.00 + 2.50 = 7.50
    assert a.cash == pytest.approx(507.5) and a.income["AAA"] == pytest.approx(7.5)
    assert a.payouts == [{"date": "2025-03-04", "ticker": "AAA", "per_share": 0.5, "qty": 10, "amount": 5.0},
                         {"date": "2025-03-05", "ticker": "AAA", "per_share": 0.25, "qty": 10, "amount": 2.5}]


def test_no_dividend_is_paid_on_a_day_without_one_or_on_a_holding_already_sold():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")
    a.pay_dividends(D1, {D2: {"AAA": 1.0}})
    a.pay_dividends(D1, None)
    a.pay_dividends(D1, {})
    assert a.cash == pytest.approx(500.0) and a.income == {} and a.payouts == []
    a.record(D1, "AAA", "sell", 10, 50.0, "exit")
    a.pay_dividends(D2, {D2: {"AAA": 1.0}})
    assert a.cash == pytest.approx(1000.0) and a.income == {}


def test_a_dividend_rounds_its_listed_figures():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 1 / 3, 30.0, "entry")
    a.pay_dividends(D2, {D2: {"AAA": 0.1234567}})
    # per share 0.123457 (6 places); qty 0.333333; amount 0.1234567 / 3 = 0.0411522 -> 0.04
    assert a.payouts[-1] == {"date": "2025-03-04", "ticker": "AAA", "per_share": 0.123457, "qty": 0.333333, "amount": 0.04}
    assert a.income["AAA"] == pytest.approx(0.1234567 / 3, abs=1e-12)  # income is kept unrounded


def test_a_deposit_adds_cash_and_is_listed_as_new_money():
    a = Account(cash=1_000.0)
    a.deposit(D2, 250.0)
    a.deposit(D3, 100.0)
    assert a.cash == pytest.approx(1350.0)
    assert a.flows == [(D2, 250.0), (D3, 100.0)]


# ------------------------------------------------------------------ what the receipt reads

def test_contributions_sum_to_the_account_value_minus_the_money_put_in():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")   # cash 500
    a.deposit(D2, 200.0)                              # cash 700; money put in 1200
    a.record(D2, "BBB", "buy", 2, 100.0, "entry")    # cash 500
    a.record(D3, "AAA", "sell", 4, 60.0, "trim")     # realised (60 - 50) x 4 = 40; cash 740
    a.pay_dividends(D3, {D3: {"BBB": 1.0}})          # 2 x 1.00 = 2; cash 742
    closes = {"AAA": 55.0, "BBB": 90.0}
    a.mark_contribution(D3, closes)
    # AAA: 40 + (55 - 50) x 6 = 70; BBB: 0 + (90 - 100) x 2 + 2 = -18
    assert a.contrib == {"AAA": {D3: pytest.approx(70.0)}, "BBB": {D3: pytest.approx(-18.0)}}
    # value 742 + 6 x 55 + 2 x 90 = 1252; minus 1200 put in = 52 = 70 - 18
    assert a.value(closes) - 1200.0 == pytest.approx(sum(v[D3] for v in a.contrib.values()))


def test_a_ticker_sold_out_keeps_its_realised_contribution():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")
    a.record(D2, "AAA", "sell", 10, 45.0, "exit")  # (45 - 50) x 10 = -50
    a.mark_contribution(D2, {})
    assert a.contrib == {"AAA": {D2: pytest.approx(-50.0)}}


def test_contributions_still_sum_to_the_account_value_on_a_day_a_held_ticker_has_no_close():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")  # cash 500
    a.observe({"AAA": 60.0})                         # remembered at 60
    gap = {"AAA": NAN}
    v = a.value(gap)                                 # 500 + 10 x 60 = 1100
    a.mark_contribution(D2, gap)
    # value minus money put in: 1100 - 1000 = 100 = AAA's (60 - 50) x 10
    assert a.contrib["AAA"][D2] == pytest.approx(v - 1000.0)


def test_a_zero_close_is_read_as_no_price_by_open_positions_and_contributions_as_it_is_by_value():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 10, 50.0, "entry")
    a.observe({"AAA": 60.0})                         # remembered at 60; value(0) carries it: 500 + 600 = 1100
    assert a.value({"AAA": 0.0}) == pytest.approx(1100.0)
    a.mark_contribution(D2, {"AAA": 0.0})
    # held at 60: (60 - 50) x 10 = 100, not (0 - 50) x 10 = -500
    assert a.contrib["AAA"][D2] == pytest.approx(100.0)
    mark = a.open_positions(D2, {"AAA": 0.0})[0]
    assert mark["mark_price"] == 60.0 and mark["pnl"] == 100.0


def test_open_positions_lists_each_holding_by_ticker_marked_at_the_close():
    a = Account(cash=10_000.0)
    a.record(D2, "ZZZ", "buy", 3, 20.0, "entry")
    a.record(D1, "AAA", "buy", 1 / 3, 99.99999, "entry")
    out = a.open_positions(D3, {"AAA": 110.0, "ZZZ": 18.5})
    # AAA: (110 - 99.99999) / 3 = 3.3333367 -> 3.33; ZZZ: (18.5 - 20) x 3 = -4.50
    assert out == [{"ticker": "AAA", "qty": 0.333333, "avg_cost": 100.0, "entry_date": "2025-03-03", "mark_date": "2025-03-05", "mark_price": 110.0, "pnl": 3.33},
                   {"ticker": "ZZZ", "qty": 3, "avg_cost": 20.0, "entry_date": "2025-03-04", "mark_date": "2025-03-05", "mark_price": 18.5, "pnl": -4.5}]


def test_open_positions_marks_a_holding_without_a_close_at_the_last_price_seen_or_its_cost():
    a = Account(cash=1_000.0)
    a.record(D1, "AAA", "buy", 2, 40.0, "entry")
    out = a.open_positions(D2, {})
    assert out[0]["mark_price"] == 40.0 and out[0]["pnl"] == 0.0     # never seen: its cost
    a.observe({"AAA": 43.0})
    out = a.open_positions(D2, {"AAA": NAN})
    assert out[0]["mark_price"] == 43.0 and out[0]["pnl"] == 6.0     # (43 - 40) x 2 = 6


def test_attribution_puts_the_largest_total_first_breaks_ties_by_ticker_and_counts_wins():
    a = Account(cash=10_000.0)
    a.record(D1, "AAA", "buy", 10, 100.0, "entry")
    a.record(D2, "AAA", "sell", 5, 110.0, "trim")   # +50
    a.record(D2, "AAA", "sell", 1, 90.0, "trim")    # -10; AAA realised 40, 4 left at 100
    a.record(D1, "BBB", "buy", 1, 50.0, "entry")
    a.record(D2, "BBB", "sell", 1, 40.0, "exit")    # -10
    a.record(D1, "CCC", "buy", 2, 10.0, "entry")
    a.pay_dividends(D2, {D2: {"CCC": 2.5}})         # 2 x 2.50 = 5 of dividends
    a.record(D1, "DDD", "buy", 1, 20.0, "entry")
    a.record(D2, "DDD", "sell", 1, 25.0, "exit")    # +5
    opens = a.open_positions(D3, {"AAA": 107.5, "CCC": 10.0})
    # AAA: 40 + (107.5 - 100) x 4 = 70; CCC: 0 + 0 + 5 = 5; DDD: 5; BBB: -10. CCC and DDD tie at 5: by ticker
    got = a.attribution(opens)
    assert got == [
        {"ticker": "AAA", "realized": 40.0, "unrealized": 30.0, "dividends": 0.0, "total": 70.0, "sells": 2, "wins": 1, "win_rate": 0.5},
        {"ticker": "CCC", "realized": 0.0, "unrealized": 0.0, "dividends": 5.0, "total": 5.0, "sells": 0, "wins": 0, "win_rate": None},
        {"ticker": "DDD", "realized": 5.0, "unrealized": 0.0, "dividends": 0.0, "total": 5.0, "sells": 1, "wins": 1, "win_rate": 1.0},
        {"ticker": "BBB", "realized": -10.0, "unrealized": 0.0, "dividends": 0.0, "total": -10.0, "sells": 1, "wins": 0, "win_rate": 0.0},
    ]


def test_a_win_rate_is_rounded_to_four_places():
    a = Account(cash=10_000.0)
    a.record(D1, "AAA", "buy", 3, 10.0, "entry")
    for px in (11.0, 9.0, 9.0):  # one win in three sells: 1 / 3 = 0.3333
        a.record(D2, "AAA", "sell", 1, px, "trim")
    assert a.attribution([])[0]["win_rate"] == 0.3333


def test_costs_start_at_zero_for_the_price_penalty_and_nothing_is_refused():
    a = Account(cash=1.0)
    assert a.costs == {"price_penalty": 0.0} and a.penalty == 0.0 and a.refused == {} and a.phase == "close"
    a.costs["price_penalty"] += 1.25
    assert a.penalty == 1.25
    assert Account(cash=1.0).costs == {"price_penalty": 0.0}  # each account has its own


# ------------------------------------------------------------------ saving and carrying on

def held_account():
    a = Account(cash=1_000.0)
    a.record(D1, "ZZZ", "buy", 0.1 + 0.2, 33.333333333, "entry")  # bought first, so listed first
    a.record(D1, "AAA", "buy", 1 / 7, 70.0000001, "entry")
    a.record(D2, "AAA", "buy", 2 / 7, 71.123456789, "add")
    a.record(D2, "ZZZ", "sell", 0.1, 35.0, "trim")
    a.pay_dividends(D2, {D2: {"AAA": 0.3}})
    a.observe({"AAA": 72.1234567891, "ZZZ": 34.9876543})
    return a


def test_restore_without_state_is_a_new_account_with_the_starting_cash():
    a, pending = Account.restore(None, 5_000.0)
    assert a.cash == 5_000.0 and a.positions == {} and pending == {}
    a, pending = Account.restore({}, 7.0)
    assert a.cash == 7.0 and pending == {}


def test_a_snapshot_survives_json_and_restores_an_account_that_behaves_identically():
    a = held_account()
    a.snapshot({"weights": {"ZZZ": 0.5}, "target": None})
    state = json.loads(json.dumps(a.resume))
    b, pending = Account.restore(state, 123.0)
    assert pending == {"weights": {"ZZZ": 0.5}, "target": None}
    assert b.cash == a.cash  # exactly, not rounded
    assert list(b.positions) == ["ZZZ", "AAA"] == list(a.positions)  # in the order they were bought
    for tk in a.positions:
        assert b.positions[tk] == a.positions[tk]
    assert b.last_px == a.last_px and b.realized == a.realized and b.income == a.income
    assert b.trades == [] and b.payouts == [] and b.flows == []  # a continued run reports only what it adds
    # the same next steps give the same numbers to the last digit
    for acct in (a, b):
        acct.trades.clear()
        acct.pay_dividends(D3, {D3: {"ZZZ": 0.07}})
        acct.record(D3, "AAA", "sell", 1 / 7, 73.3, "trim")
        acct.record(D3, "ZZZ", "buy", 0.123, 34.0, "add")
    assert a.cash == b.cash and a.trades == b.trades and a.realized == b.realized and a.income == b.income
    assert a.value({}) == b.value({}) and a.value({"AAA": 74.0}) == b.value({"AAA": 74.0})
    assert [(p.qty, p.avg_cost, p.peak) for p in a.positions.values()] == [(p.qty, p.avg_cost, p.peak) for p in b.positions.values()]


def test_restore_drops_remembered_prices_of_tickers_not_held():
    state = {"cash": 10.0, "positions": [{"ticker": "AAA", "qty": 1.0, "avg_cost": 5.0, "entry_date": "2025-03-03", "peak": 5.0}],
             "last_px": {"AAA": 6.0, "OLD": 99.0}, "realized": {"OLD": 3.0}, "income": {}}
    b, _ = Account.restore(state, 0.0)
    assert b.last_px == {"AAA": 6.0} and b.realized == {"OLD": 3.0}


def test_a_snapshot_keeps_numbers_unrounded_and_entry_dates_as_days():
    a = held_account()
    a.snapshot({})
    zzz = a.resume["positions"][0]
    assert zzz["ticker"] == "ZZZ" and zzz["qty"] == (0.1 + 0.2) - 0.1 and zzz["avg_cost"] == 33.333333333 and zzz["entry_date"] == "2025-03-03"
    assert set(a.resume) == {"cash", "positions", "last_px", "realized", "income", "pending"}


def test_position_peak_only_rises():
    p = Position(qty=1.0, avg_cost=10.0, entry_date=D1, peak=10.0)
    p.saw(12.0)
    p.saw(11.0)
    assert p.peak == 12.0
    assert not math.isnan(p.peak)

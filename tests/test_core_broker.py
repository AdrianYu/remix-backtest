"""The broker: from an order to a trade, at a price with the price penalty, sized by dollars or by units, and never
for something that cannot be bought. Every expected number is worked out by hand beside it."""
import pandas as pd
import pytest

from remix_backtest.core import Account, Broker, Instrument, Order, Position, PricePenalty
from remix_backtest.core.instruments import NOT_TRADABLE

D1, D2 = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-04")
NAN = float("nan")


def broker(cash=10_000.0, bps=5.0, fractional=True):
    a = Account(cash=cash)
    return a, Broker(a, PricePenalty(bps), fractional)


# ------------------------------------------------------------------ the penalty

def test_the_penalty_makes_a_buy_dearer_and_a_sell_cheaper_by_its_rate():
    p = PricePenalty(5)
    assert p.rate == pytest.approx(0.0005)                     # 5 / 10000
    assert p.buy(100.0) == pytest.approx(100.05)               # 100 x 1.0005
    assert p.sell(100.0) == pytest.approx(99.95)               # 100 x 0.9995
    assert p.cost(10, 100.0) == pytest.approx(1000.50)         # 10 x 100 x 1.0005
    assert p.proceeds(10, 100.0) == pytest.approx(999.50)      # 10 x 100 x 0.9995
    assert p.taken(10, 100.0) == pytest.approx(0.50)           # 10 x 100 x 0.0005
    zero = PricePenalty(0)
    assert zero.buy(42.0) == 42.0 and zero.sell(42.0) == 42.0 and zero.taken(3, 42.0) == 0.0


def test_a_buy_by_units_pays_the_penalty_on_top_and_a_sell_receives_less():
    a, b = broker()
    assert b.buy(D1, "AAA", 100.0, "entry", qty=10) is True
    # 10 at 100 x 1.0005 = 100.05 -> 1000.50; cash 10000 - 1000.50 = 8999.50
    assert a.cash == pytest.approx(8999.50) and a.positions["AAA"].avg_cost == pytest.approx(100.05)
    assert a.trades[-1]["price"] == 100.05 and a.trades[-1]["value"] == 1000.5
    assert a.costs["price_penalty"] == pytest.approx(0.50)     # 10 x 100 x 0.0005
    assert b.sell(D2, "AAA", 110.0, "exit") is True
    # 10 at 110 x 0.9995 = 109.945 -> 1099.45; cash 8999.50 + 1099.45 = 10098.95; profit (109.945 - 100.05) x 10 = 98.95
    assert a.cash == pytest.approx(10098.95) and "AAA" not in a.positions
    assert a.trades[-1]["price"] == 109.945 and a.trades[-1]["pnl"] == 98.95
    # penalty 0.50 + 10 x 110 x 0.0005 = 0.50 + 0.55 = 1.05
    assert a.costs["price_penalty"] == pytest.approx(1.05)


def test_the_penalty_dollars_accumulate_over_every_fill():
    a, b = broker(bps=20)                                         # rate 0.002
    b.buy(D1, "AAA", 50.0, "entry", qty=4)                        # 4 x 50 x 0.002 = 0.40
    b.buy(D1, "BBB", 25.0, "entry", qty=8)                        # 8 x 25 x 0.002 = 0.40
    b.sell(D2, "AAA", 60.0, "exit", qty=1)                        # 1 x 60 x 0.002 = 0.12
    b.sell(D2, "BBB", 20.0, "exit")                               # 8 x 20 x 0.002 = 0.32
    assert a.costs["price_penalty"] == pytest.approx(1.24)        # 0.40 + 0.40 + 0.12 + 0.32
    assert a.penalty == a.costs["price_penalty"]


# ------------------------------------------------------------------ sizing

def test_a_buy_by_dollars_buys_what_the_dollars_buy_penalty_included():
    a, b = broker()
    assert b.buy(D1, "AAA", 100.0, "entry", spend=1_000.0) is True
    # 1000 / 100.05 = 9.995002...; it costs exactly the 1000; cash 9000
    assert a.positions["AAA"].qty == pytest.approx(9.995002499, abs=1e-9)
    assert a.cash == pytest.approx(9_000.0, abs=1e-9)
    assert a.trades[-1]["qty"] == 9.995002 and a.trades[-1]["value"] == 1000.0
    # penalty 9.995002... x 100 x 0.0005 = 0.49975
    assert a.costs["price_penalty"] == pytest.approx(0.49975, abs=1e-6)


def test_a_buy_by_dollars_in_whole_units_rounds_down():
    a, b = broker(fractional=False)
    b.buy(D1, "AAA", 100.0, "entry", spend=1_000.0)
    # floor(9.995) = 9; 9 x 100.05 = 900.45; cash 10000 - 900.45 = 9099.55; penalty 9 x 100 x 0.0005 = 0.45
    assert a.positions["AAA"].qty == 9 and a.cash == pytest.approx(9099.55) and a.costs["price_penalty"] == pytest.approx(0.45)


def test_a_buy_by_dollars_never_spends_more_than_the_cash():
    a, b = broker(cash=500.0, bps=0)
    b.buy(D1, "AAA", 100.0, "entry", spend=1_000.0)
    # only 500 on hand: 500 / 100 = 5 units, cash 0
    assert a.positions["AAA"].qty == pytest.approx(5.0) and a.cash == pytest.approx(0.0)
    assert b.buy(D1, "BBB", 100.0, "entry", spend=1_000.0) is False  # nothing left: 0 units, nothing recorded
    assert "BBB" not in a.positions and len(a.trades) == 1


def test_a_buy_by_units_within_cash_is_cut_to_what_the_cash_buys():
    a, b = broker(cash=1_000.0)
    b.buy(D1, "AAA", 100.0, "entry", qty=20, within_cash=True)
    # 20 x 100.05 = 2001 > 1000: cut to 1000 / 100.05 = 9.995002...
    assert a.positions["AAA"].qty == pytest.approx(9.995002499, abs=1e-9) and a.cash == pytest.approx(0.0, abs=1e-9)
    a2, b2 = broker(cash=1_000.0, fractional=False)
    b2.buy(D1, "AAA", 100.0, "entry", qty=20, within_cash=True)
    # whole units: floor(9.995) = 9; 1000 - 900.45 = 99.55
    assert a2.positions["AAA"].qty == 9 and a2.cash == pytest.approx(99.55)


def test_a_buy_by_units_within_cash_that_fits_is_not_changed():
    a, b = broker(cash=1_000.0)
    b.buy(D1, "AAA", 100.0, "entry", qty=5, within_cash=True)
    # 5 x 100.05 = 500.25 <= 1000: all 5; cash 499.75
    assert a.positions["AAA"].qty == 5 and a.cash == pytest.approx(499.75)


def test_a_buy_by_units_within_cash_with_no_cash_buys_nothing():
    a, b = broker(cash=-10.0)
    assert b.buy(D1, "AAA", 100.0, "entry", qty=1, within_cash=True) is False
    assert a.positions == {} and a.cash == -10.0 and a.costs["price_penalty"] == 0.0


def test_a_buy_by_units_without_within_cash_is_taken_as_asked_even_past_the_cash():
    """What Order says: only `within_cash` cuts a buy sized in units. The rules that size in units always ask for it."""
    a, b = broker(cash=100.0, bps=0)
    assert b.buy(D1, "AAA", 100.0, "entry", qty=2) is True
    assert a.cash == pytest.approx(-100.0)  # 100 - 2 x 100


def test_whole_units_absorb_a_quantity_a_hair_below_a_whole_number():
    _, b = broker(fractional=False)
    assert b.lot(2.9999999999) == 3      # floor(2.9999999999 + 1e-9) = floor(3.0000000009) = 3
    assert b.lot(2.999) == 2             # a real shortfall is not rounded up
    assert b.lot(3.0) == 3 and b.lot(0.4) == 0
    _, frac = broker(fractional=True)
    assert frac.lot(2.9999999999) == 2.9999999999


def test_a_dollar_buy_that_floating_point_makes_a_hair_short_still_buys_the_whole_unit():
    a, b = broker(cash=0.3, bps=0, fractional=False)
    assert 0.3 / 0.1 < 3  # 2.9999999999999996 in floating point
    b.buy(D1, "AAA", 0.1, "entry", spend=0.3)
    assert a.positions["AAA"].qty == 3   # 3 units at 0.10 = 0.30
    assert a.cash == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------ what fills nothing

@pytest.mark.parametrize("price", [NAN, 0.0, -1.0, float("-inf")])
def test_no_price_a_zero_price_or_a_negative_price_fills_nothing(price):
    a, b = broker()
    assert b.buy(D1, "AAA", price, "entry", spend=1_000.0) is False
    assert b.buy(D1, "AAA", price, "entry", qty=1) is False
    assert a.cash == 10_000.0 and a.positions == {} and a.trades == [] and a.costs["price_penalty"] == 0.0
    b.buy(D1, "AAA", 100.0, "entry", qty=1)
    cash = a.cash
    assert b.sell(D2, "AAA", price, "exit") is False
    assert a.positions["AAA"].qty == 1 and a.cash == cash and len(a.trades) == 1


def test_a_price_given_as_a_numpy_number_fills():
    import numpy as np

    a, b = broker(bps=0)
    assert b.buy(D1, "AAA", np.float64(10.0), "entry", qty=1) is True
    assert a.trades[-1]["price"] == 10.0


def test_selling_something_not_held_returns_false_and_changes_nothing():
    a, b = broker()
    assert b.sell(D1, "AAA", 100.0, "exit") is False
    assert b.sell(D1, "AAA", 100.0, "exit", qty=1) is False
    assert a.cash == 10_000.0 and a.trades == [] and a.costs["price_penalty"] == 0.0


def test_a_sell_with_a_quantity_sells_only_that_much():
    a, b = broker(bps=0)
    b.buy(D1, "AAA", 10.0, "entry", qty=5)       # cash 9950
    b.sell(D2, "AAA", 12.0, "trim", qty=2)       # +24, profit (12 - 10) x 2 = 4
    assert a.positions["AAA"].qty == 3 and a.cash == pytest.approx(9974.0) and a.realized["AAA"] == pytest.approx(4.0)


def test_buying_an_index_or_a_bond_yield_is_refused_with_the_reason_and_nothing_changes():
    a, b = broker()
    assert b.buy(D1, "index:SPX", 5_000.0, "entry", spend=1_000.0) is False
    assert b.buy(D1, "bond:US10Y", 4.2, "entry", qty=10) is False
    assert a.refused == {"index:SPX": NOT_TRADABLE["index"], "bond:US10Y": NOT_TRADABLE["yield"]}
    assert a.cash == 10_000.0 and a.positions == {} and a.trades == [] and a.costs["price_penalty"] == 0.0


def test_a_second_refusal_keeps_the_first_reason():
    a, b = broker()
    b.buy(D1, "index:SPX", 5_000.0, "entry", spend=1.0)
    a.refused["index:SPX"] = "first"
    b.buy(D2, "index:SPX", 5_000.0, "entry", spend=1.0)
    assert a.refused == {"index:SPX": "first"}


def test_a_broker_can_be_told_what_each_ticker_is():
    a = Account(cash=1_000.0)
    b = Broker(a, PricePenalty(0), instruments=lambda t: Instrument(t, tradable=False))
    assert b.buy(D1, "AAA", 10.0, "entry", qty=1) is False
    assert a.refused == {"AAA": "it cannot be traded"}  # no reason given: the plain one


def test_selling_a_holding_that_cannot_be_bought_is_still_allowed():
    a, b = broker(bps=0)
    a.positions["index:SPX"] = Position(qty=2, avg_cost=100.0, entry_date=D1, peak=100.0)
    assert b.sell(D2, "index:SPX", 110.0, "exit") is True
    # 10000 + 2 x 110 = 10220; profit (110 - 100) x 2 = 20
    assert "index:SPX" not in a.positions and a.cash == pytest.approx(10_220.0) and a.realized["index:SPX"] == pytest.approx(20.0)
    assert a.refused == {}


def test_submit_takes_an_order_and_a_time():
    a, b = broker(bps=0)
    assert b.submit(Order("AAA", "buy", "entry", qty=2), 10.0, D1, time="09:35") is True
    assert a.trades[-1]["time"] == "09:35" and a.trades[-1]["at"] == "close"
    a.phase = "open"
    assert b.submit(Order("AAA", "sell", "exit"), 11.0, D2) is True
    assert a.trades[-1]["at"] == "open" and "time" not in a.trades[-1]


# ------------------------------------------------------------------ what the broker remembers, and the half-cent floor

def test_a_buy_remembers_the_market_price_it_traded_at_not_the_price_paid():
    a, b = broker()
    b.buy(D1, "AAA", 100.0, "entry", qty=1)
    # paid 100 x 1.0005 = 100.05, but the market price was 100
    assert a.last_px == {"AAA": 100.0} and a.positions["AAA"].avg_cost == pytest.approx(100.05)
    b.buy(D2, "AAA", 104.0, "add", qty=1)
    assert a.last_px == {"AAA": 104.0}
    assert a.price_of("AAA", {}) == 104.0


def test_a_partial_sell_remembers_its_market_price_and_a_full_sell_forgets_it():
    a, b = broker()
    b.buy(D1, "AAA", 100.0, "entry", qty=3)
    b.sell(D2, "AAA", 90.0, "trim", qty=1)
    assert a.last_px == {"AAA": 90.0}
    b.sell(D2, "AAA", 95.0, "exit")
    assert a.last_px == {}


def test_a_rebought_ticker_starts_from_its_new_fill_not_an_earlier_holding_s_price():
    a, b = broker(bps=0)
    b.buy(D1, "AAA", 100.0, "entry", qty=1)
    a.observe({"AAA": 150.0})
    b.sell(D2, "AAA", 150.0, "exit")
    b.buy(D2, "AAA", 120.0, "entry again", qty=1)
    # no price later: valued at 120, the price it was just bought at, not the 150 of the earlier holding
    assert a.price_of("AAA", {}) == 120.0


def test_a_buy_worth_just_under_half_a_cent_is_not_made():
    a, b = broker(cash=10.0, bps=0)
    # 0.0049 units at 1.00 = 0.0049 < 0.005
    assert b.buy(D1, "AAA", 1.0, "entry", qty=0.0049) is False
    assert b.buy(D1, "AAA", 1.0, "entry", spend=0.0049) is False
    assert a.positions == {} and a.trades == [] and a.cash == 10.0 and a.costs["price_penalty"] == 0.0 and a.last_px == {}


def test_a_buy_worth_just_over_half_a_cent_is_made():
    a, b = broker(cash=10.0, bps=0)
    # 0.0051 units at 1.00 = 0.0051 >= 0.005; cash 10 - 0.0051 = 9.9949
    assert b.buy(D1, "AAA", 1.0, "entry", qty=0.0051) is True
    assert a.positions["AAA"].qty == 0.0051 and a.cash == pytest.approx(9.9949)
    assert a.trades[-1]["value"] == 0.01  # 0.0051 rounds to a cent


def test_the_half_cent_floor_counts_the_price_paid_with_the_penalty():
    from remix_backtest.core.broker import MIN_BUY
    assert MIN_BUY == 0.005
    a, b = broker(cash=10.0, bps=100)  # rate 0.01
    # 0.00496 x 1.00 x 1.01 = 0.0050096 >= 0.005: made, though the market value 0.00496 is under it
    assert b.buy(D1, "AAA", 1.0, "entry", qty=0.00496) is True


def test_dust_left_after_spending_all_the_cash_buys_nothing():
    a, b = broker(cash=0.003, bps=0)
    assert b.buy(D1, "AAA", 1.0, "entry", spend=1_000.0) is False  # 0.003 of cash: under half a cent
    assert a.trades == [] and a.cash == 0.003


def test_a_sell_of_a_tiny_holding_still_goes_through():
    a, b = broker(cash=0.0, bps=0)
    a.positions["AAA"] = Position(qty=0.001, avg_cost=1.0, entry_date=D1, peak=1.0)
    # 0.001 x 2.00 = 0.002, under half a cent, but a sell of any size is made
    assert b.sell(D2, "AAA", 2.0, "exit") is True
    assert a.positions == {} and a.cash == pytest.approx(0.002) and a.realized["AAA"] == pytest.approx(0.001)  # (2 - 1) x 0.001


@pytest.mark.parametrize("price", [NAN, 0.0, -1.0])
def test_a_buy_of_something_not_tradable_is_noted_even_without_a_price(price):
    a, b = broker()
    assert b.buy(D1, "index:SPX", price, "entry", spend=100.0) is False
    assert a.refused == {"index:SPX": NOT_TRADABLE["index"]}
    assert a.cash == 10_000.0 and a.trades == []

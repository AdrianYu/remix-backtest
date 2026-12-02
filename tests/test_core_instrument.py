"""What a ticker is, read from its prefix: the kind of instrument, its session, and whether it can be bought."""
import pytest

from remix_backtest.core import Instrument, instrument


@pytest.mark.parametrize("ticker, kind", [
    ("AAPL", "share"),
    ("SPY", "share"),
    ("crypto:BTC", "coin"),
    ("index:SPX", "index"),
    ("bond:US10Y", "yield"),
    ("fx:EURUSD", "currency"),
    ("commodity:GOLD", "commodity"),
    ("future:CL", "commodity"),
    ("fund:VFIAX", "mutual_fund"),
])
def test_each_prefix_names_its_kind_of_instrument(ticker, kind):
    assert instrument(ticker).kind == kind
    assert instrument(ticker).ticker == ticker
    assert instrument(ticker).currency == "USD"


@pytest.mark.parametrize("ticker, kind", [("CRYPTO:BTC", "coin"), ("Index:SPX", "index"), ("BOND:US10Y", "yield"), ("FX:EURUSD", "currency"),
                                          ("Fund:VFIAX", "mutual_fund"), ("FUTURE:CL", "commodity")])
def test_the_case_of_the_prefix_does_not_matter(ticker, kind):
    assert instrument(ticker).kind == kind


def test_an_unknown_prefix_is_read_as_a_share():
    assert instrument("weird:THING").kind == "share"
    assert instrument("weird:THING").tradable is True


@pytest.mark.parametrize("ticker", ["index:SPX", "bond:US10Y", "INDEX:NDX"])
def test_an_index_and_a_bond_yield_cannot_be_traded_and_say_why(ticker):
    what = instrument(ticker)
    assert what.tradable is False
    assert what.why_not and "not something that can be bought" in what.why_not


@pytest.mark.parametrize("ticker", ["SPY", "crypto:ETH", "fx:EURUSD", "commodity:GOLD", "future:CL", "fund:VFIAX"])
def test_everything_else_can_be_traded_and_has_no_reason_not_to(ticker):
    what = instrument(ticker)
    assert what.tradable is True and what.why_not is None


def test_a_coin_trades_around_the_clock_and_everything_else_on_the_exchange():
    assert instrument("crypto:BTC").session == "around_the_clock"
    assert instrument("crypto:btc").session == "around_the_clock"
    for t in ("SPY", "index:SPX", "fx:EURUSD", "fund:VFIAX", "bond:US10Y"):
        assert instrument(t).session == "exchange"


def test_as_dict_lists_kind_currency_session_and_tradability_and_a_reason_only_when_there_is_one():
    assert instrument("SPY").as_dict() == {"kind": "share", "currency": "USD", "session": "exchange", "tradable": True}
    assert instrument("crypto:BTC").as_dict() == {"kind": "coin", "currency": "USD", "session": "around_the_clock", "tradable": True}
    idx = instrument("index:SPX").as_dict()
    assert set(idx) == {"kind", "currency", "session", "tradable", "why_not"}
    assert idx["kind"] == "index" and idx["tradable"] is False and idx["why_not"].startswith("an index is a published number")
    assert instrument("bond:US10Y").as_dict()["why_not"].startswith("a bond yield is a rate")


def test_an_instrument_is_a_frozen_record_and_the_same_ticker_gives_an_equal_one():
    assert instrument("SPY") == Instrument("SPY")
    with pytest.raises(Exception):
        instrument("SPY").tradable = False  # type: ignore[misc]

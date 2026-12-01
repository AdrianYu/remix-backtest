"""The Alpaca client for older daily history: symbol mapping, paging, and the clock each market is dated on. No network: every call is mocked."""
import pandas as pd
import pytest

from remix_backtest.data.alpaca import AlpacaClient, AlpacaError, alpaca_symbol
from remix_backtest.testing import FakeAlpaca, OLD_DAYS as OLD, bars_json


def test_our_tickers_map_to_alpaca_symbols_only_where_it_has_history():
    assert alpaca_symbol("AAPL") == ("stock", "AAPL") and alpaca_symbol("BRK.B") == ("stock", "BRK.B") and alpaca_symbol("crypto:BTC") == ("crypto", "BTC/USD")
    assert alpaca_symbol("index:SPX") is None and alpaca_symbol("commodity:Gold") is None and alpaca_symbol("fx:USDJPY") is None
    with pytest.raises(AlpacaError):
        AlpacaClient("", "")


def test_daily_bars_follow_pages_and_date_stocks_by_new_york_and_coins_by_utc():
    fake = FakeAlpaca(bars={"AAPL": bars_json(OLD[:7], range(100, 107)), "MSFT": bars_json(OLD[:3], [50, 51, 52])},
                      coins={"BTC/USD": bars_json(pd.date_range("2024-01-06", periods=3), [40_000, 41_000, 42_000], crypto=True)}, page=4)
    got = fake.client().daily_bars(["AAPL", "MSFT", "crypto:BTC", "index:SPX", "NOPE"], "2016-01-01", "2026-01-01")
    assert set(got) == {"AAPL", "MSFT", "crypto:BTC"}  # an index has no older source; an unknown symbol is simply absent
    assert list(got["AAPL"].index) == list(OLD[:7]) and list(got["AAPL"]["close"]) == [float(x) for x in range(100, 107)]
    assert list(got["crypto:BTC"].index) == list(pd.date_range("2024-01-06", periods=3))  # a Saturday bar stays on Saturday
    assert len([c for c in fake.calls if c[0] == "/v2/stocks/bars"]) == 3  # ten rows, four to a page

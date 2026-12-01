"""Asset types derived from what a strategy trades, and how the synthetic provider classifies tickers."""
from remix_backtest.data.assets import derive_assets
from remix_backtest.data.synthetic import SyntheticProvider


def test_derive_assets_orders_types_and_flags_leverage():
    classes = {"AAPL": "stocks", "SPY": "etfs", "crypto:BTC": "coins", "TQQQ": "etfs"}
    a = derive_assets(classes, ["TQQQ", "crypto:BTC", "AAPL", "SPY"])
    assert a["types"] == ["stocks", "etfs", "coins"] and a["labels"] == ["US stocks", "Funds (ETFs)", "Coins"]
    assert a["leveraged"] == [{"ticker": "TQQQ", "note": "moves about three times the daily move of the Nasdaq 100, both ways"}]
    assert derive_assets({}, ["XYZ"])["types"] == ["stocks"]  # unknown plain symbols count as stocks


def test_synthetic_provider_classifies_prefixes_and_known_funds():
    c = SyntheticProvider().classify(["AAPL", "SPY", "crypto:ETH", "commodity:Gold", "fx:USDJPY", "index:VIX", "fund:VFIAX", "bond:US3M"])
    assert c == {"AAPL": "stocks", "SPY": "etfs", "crypto:ETH": "coins", "commodity:Gold": "commodities", "fx:USDJPY": "currencies",
                 "index:VIX": "indices", "fund:VFIAX": "funds", "bond:US3M": "bonds"}

"""Benchmarks in plain English. A benchmark is the lazy alternative a strategy is measured against:
the fund or index that tracks what it trades. SPY is the fallback, not the rule."""
from __future__ import annotations

# symbol -> (what it tracks, in words a novice can read)
BENCHMARKS: dict[str, str] = {
    "SPY": "the S&P 500, the broad US stock market",
    "VTI": "the whole US stock market",
    "QQQ": "the Nasdaq 100, large US tech",
    "DIA": "the Dow Jones Industrial Average, 30 large US companies",
    "IWM": "the Russell 2000, small US companies",
    "EFA": "developed markets outside the US",
    "EEM": "emerging markets",
    "XLU": "US utilities",
    "XLE": "US energy companies",
    "XLF": "US banks and financials",
    "XLV": "US health care",
    "XLK": "US technology",
    "GLD": "the price of gold",
    "SLV": "the price of silver",
    "USO": "the price of oil",
    "TLT": "long-term US Treasury bonds",
    "AGG": "the US bond market",
    "BND": "the US bond market",
    "index:SPX": "the S&P 500 index, the broad US stock market",
    "index:NDX": "the Nasdaq 100 index, large US tech",
    "index:COMP": "the Nasdaq Composite index",
    "index:DJI": "the Dow Jones Industrial Average",
    "index:RUT": "the Russell 2000 index, small US companies",
    "crypto:BTC": "bitcoin",
    "crypto:ETH": "ether",
    "commodity:Gold": "the price of gold",
    "fx:USDJPY": "the US dollar against the Japanese yen",
}


def benchmark_label(ticker: str | None) -> str | None:
    """'SPY' -> 'SPY, a fund that tracks the S&P 500, the broad US stock market'. Unknown tickers return the ticker."""
    if not ticker:
        return None
    what = BENCHMARKS.get(ticker)
    if what is None:
        return ticker
    if ticker.startswith(("index:", "crypto:", "commodity:", "fx:", "bond:")):
        return f"{ticker.split(':', 1)[1]}, {what}"
    return f"{ticker}, a fund that tracks {what}"

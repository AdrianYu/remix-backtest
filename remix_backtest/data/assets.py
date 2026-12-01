"""Asset types for cards and filters: what a strategy actually trades, in plain words.

The provider classifies each ticker (`classify`); this module turns those classes into the card's `assets` block.
Everything here is derived at publish from the verification receipt's traded tickers (falling back to the universe),
never typed by the author, so the filter cannot disagree with the strategy.
"""
from __future__ import annotations

from typing import Any

# type key -> (short label, one plain sentence for the hover)
ASSET_TYPES: dict[str, tuple[str, str]] = {
    "stocks": ("US stocks", "Shares of individual companies listed in the US."),
    "etfs": ("Funds (ETFs)", "Exchange-traded funds: one ticker that holds a basket, such as the S&P 500 or a sector."),
    "coins": ("Coins", "Cryptocurrencies such as bitcoin and ether, priced in US dollars, traded seven days a week."),
    "commodities": ("Gold and commodities", "Continuous futures contracts on gold, oil, copper and other raw materials."),
    "currencies": ("Currencies", "Currency pairs such as the US dollar against the Japanese yen."),
    "indices": ("Indices", "A market index itself, such as the S&P 500 or the VIX; used as a signal, not something you can buy."),
    "funds": ("Mutual funds", "Traditional mutual funds, priced once a day."),
    "bonds": ("Bonds", "Government bond yields."),
}
ASSET_ORDER = list(ASSET_TYPES)

PREFIX_TYPE = {"index": "indices", "fx": "currencies", "crypto": "coins", "commodity": "commodities", "future": "commodities", "fund": "funds", "bond": "bonds"}

# Leveraged and inverse funds the data provider serves, with the sentence a novice needs (Maya's thread, Nov 14).
LEVERAGED: dict[str, str] = {
    "TQQQ": "moves about three times the daily move of the Nasdaq 100, both ways",
    "SQQQ": "moves about three times the opposite of the Nasdaq 100's daily move",
    "QLD": "moves about twice the daily move of the Nasdaq 100",
    "QID": "moves about twice the opposite of the Nasdaq 100's daily move",
    "PSQ": "moves opposite to the Nasdaq 100 each day",
    "UPRO": "moves about three times the daily move of the S&P 500, both ways",
    "SPXU": "moves about three times the opposite of the S&P 500's daily move",
    "SSO": "moves about twice the daily move of the S&P 500",
    "SDS": "moves about twice the opposite of the S&P 500's daily move",
    "SH": "moves opposite to the S&P 500 each day",
    "SOXL": "moves about three times the daily move of semiconductor stocks",
    "SOXS": "moves about three times the opposite of semiconductor stocks' daily move",
    "TNA": "moves about three times the daily move of small US stocks",
    "TZA": "moves about three times the opposite of small US stocks' daily move",
    "TMF": "moves about three times the daily move of long-term Treasury bonds",
    "TBT": "moves about twice the opposite of long-term Treasury bonds' daily move",
    "UGL": "moves about twice the daily move of gold",
    "GLL": "moves about twice the opposite of gold's daily move",
    "NVDL": "moves about twice the daily move of Nvidia",
    "UVXY": "tracks volatility futures at one and a half times, and loses value over time by design",
    "VXX": "tracks volatility futures, and loses value over time by design",
    "BITX": "moves about twice the daily move of bitcoin",
}


def derive_assets(classes: dict[str, str], tickers: list[str]) -> dict[str, Any]:
    """The card's `assets` block from per-ticker types: types in a fixed order, their labels, and any leveraged or
    inverse funds with their plain-English note."""
    present = {classes.get(t, "stocks") for t in tickers}
    types = [k for k in ASSET_ORDER if k in present]
    lev = [{"ticker": t, "note": LEVERAGED[t.split(":")[-1].upper()]} for t in tickers if t.split(":")[-1].upper() in LEVERAGED]
    return {"types": types, "labels": [ASSET_TYPES[k][0] for k in types], "leveraged": lev, "tickers": list(tickers)}

"""Data provider interface and the catalogs of what a strategy may read.

A provider answers the engine's questions about the market: daily bars, five-minute bars, dividends, macro series,
company events and fundamentals, investors' reported holdings. Everything above this layer only sees `Bars` and plain
data frames. Two providers ship here: `SyntheticProvider` (made-up prices, deterministic, no network; the tests run on
it) and `AlpacaProvider` (real prices from public sources: Alpaca, FRED, the SEC). Any other source is added with
`register_provider`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume")

# Macro series a strategy may read. `source` is where a series comes from: "fred" (the St. Louis Fed, public; `id` is
# the FRED series id) or "external" (this package ships no source for it: it carries the series' name, unit and
# publication lag so a strategy that names one validates, and a provider that has a feed for it can serve it). `lag_days` is the conservative publication lag applied when a point carries no release date: the value
# is visible from reference_date + lag_days, never earlier. `transform` turns an index level into a rate (yoy_pct, mom_pct).
MACRO_CATALOG: dict[str, dict[str, object]] = {
    "inflation": {"name": "Inflation rate, CPI year over year", "unit": "percent", "lag_days": 15},
    "unemployment": {"name": "Unemployment rate", "unit": "percent", "lag_days": 7},
    "nonfarm_payrolls": {"name": "Non-farm payrolls, monthly change", "unit": "thousand", "lag_days": 7},
    "gdp_growth": {"name": "GDP growth rate, quarter over quarter", "unit": "percent", "lag_days": 30},
    "gdp_growth_annual": {"name": "GDP growth rate, year over year", "unit": "percent", "lag_days": 30},
    "fed_funds_rate": {"name": "Federal funds target rate", "unit": "percent", "lag_days": 0},
    "consumer_confidence": {"name": "Consumer confidence", "unit": "points", "lag_days": 2},
    "business_confidence": {"name": "ISM manufacturing PMI", "unit": "points", "lag_days": 3},
    "industrial_production": {"name": "Industrial production, year over year", "unit": "percent", "lag_days": 16},
    "retail_sales": {"name": "Retail sales, month over month", "unit": "percent", "lag_days": 16},
    "trade_balance": {"name": "Balance of trade", "unit": "USD billion", "lag_days": 40},
    "current_account": {"name": "Current account", "unit": "USD billion", "lag_days": 80},
    "initial_jobless_claims": {"name": "Initial jobless claims, weekly", "unit": "thousand", "lag_days": 5},
    "cpi_index": {"name": "Consumer price index level", "unit": "points", "lag_days": 15},
    "inflation_mom": {"name": "Inflation rate, CPI month over month", "unit": "percent", "lag_days": 15},
    "capacity_utilization": {"name": "Capacity utilization", "unit": "percent", "lag_days": 16},
    "durable_goods_orders": {"name": "Durable goods orders, month over month", "unit": "percent", "lag_days": 26},
    "personal_income": {"name": "Personal income, month over month", "unit": "percent", "lag_days": 30},
    "personal_spending": {"name": "Personal spending, month over month", "unit": "percent", "lag_days": 30},
    "job_openings": {"name": "JOLTS job openings", "unit": "thousand", "lag_days": 35},
    "housing_starts": {"name": "Housing starts", "unit": "thousand units", "lag_days": 20},
    "building_permits": {"name": "Building permits", "unit": "thousand", "lag_days": 20},
    "existing_home_sales": {"name": "Existing home sales", "unit": "thousand", "lag_days": 22},
    "pending_home_sales": {"name": "Pending home sales, year over year", "unit": "percent", "lag_days": 30},
    "construction_spending": {"name": "Construction spending, month over month", "unit": "percent", "lag_days": 32},
    "fiscal_expenditure": {"name": "Federal fiscal expenditure", "unit": "USD million", "lag_days": 12},
    "crude_oil_supply_change": {"name": "API crude oil stock change, weekly", "unit": "million barrels", "lag_days": 3},
    # FRED
    "core_inflation": {"source": "fred", "id": "CPILFESL", "transform": "yoy_pct", "name": "Core CPI inflation, year over year", "unit": "percent", "lag_days": 15},
    "pce_inflation": {"source": "fred", "id": "PCEPI", "transform": "yoy_pct", "name": "PCE price inflation, year over year", "unit": "percent", "lag_days": 30},
    "core_pce_inflation": {"source": "fred", "id": "PCEPILFE", "transform": "yoy_pct", "name": "Core PCE inflation, year over year", "unit": "percent", "lag_days": 30},
    "treasury_10y": {"source": "fred", "id": "DGS10", "name": "10-year Treasury yield, daily", "unit": "percent", "lag_days": 1},
    "treasury_2y": {"source": "fred", "id": "DGS2", "name": "2-year Treasury yield, daily", "unit": "percent", "lag_days": 1},
    "treasury_3m": {"source": "fred", "id": "DGS3MO", "name": "3-month Treasury yield, daily", "unit": "percent", "lag_days": 1},
    "yield_curve_10y2y": {"source": "fred", "id": "T10Y2Y", "name": "10-year minus 2-year Treasury spread, daily", "unit": "percent", "lag_days": 1},
    "breakeven_inflation_10y": {"source": "fred", "id": "T10YIE", "name": "10-year breakeven inflation, daily", "unit": "percent", "lag_days": 1},
    "fed_funds_effective": {"source": "fred", "id": "DFF", "name": "Effective federal funds rate, daily", "unit": "percent", "lag_days": 1},
    "high_yield_spread": {"source": "fred", "id": "BAMLH0A0HYM2", "name": "US high-yield option-adjusted spread, daily", "unit": "percent", "lag_days": 1},
    "m2": {"source": "fred", "id": "M2SL", "name": "M2 money supply", "unit": "USD billion", "lag_days": 25},
    "consumer_sentiment": {"source": "fred", "id": "UMCSENT", "name": "University of Michigan consumer sentiment", "unit": "points", "lag_days": 5},
    "mortgage_rate_30y": {"source": "fred", "id": "MORTGAGE30US", "name": "30-year fixed mortgage rate, weekly", "unit": "percent", "lag_days": 1},
    "wti_oil_price": {"source": "fred", "id": "DCOILWTICO", "name": "WTI crude oil spot price, daily", "unit": "USD per barrel", "lag_days": 1},
    "natural_gas_price": {"source": "fred", "id": "DHHNGSP", "name": "Henry Hub natural gas spot price, daily", "unit": "USD per million BTU", "lag_days": 1},
    "electricity_production": {"source": "fred", "id": "IPG2211A2N", "name": "Industrial production: electric power generation, index", "unit": "index", "lag_days": 16},
}
for _k, _v in MACRO_CATALOG.items():
    _v.setdefault("source", "external")
    _v.setdefault("transform", None)
EVENT_KINDS = ("earnings", "dividend", "split")
FUNDAMENTAL_FIELDS = ("earningsPerShare", "revenuePerShare", "freeCashFlowPerShare", "dividendPerShare", "bookValuePerShare",
                      "revenueGrowthRate", "grossMargin", "operatingMargin", "netMargin", "roe")


@dataclass
class Bars:
    """Daily bars as one frame per field, each dates x tickers, aligned."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {f: getattr(self, f) for f in FIELDS}

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.close.index)

    def tickers(self) -> list[str]:
        return list(self.close.columns)


class DataProvider(Protocol):
    name: str

    def get_bars(self, tickers: list[str], start: str, end: str) -> Bars:
        """Return daily bars for tickers in [start, end]. Missing tickers raise KeyError."""
        ...

    def default_window(self) -> tuple[str, str]:
        """The window backtests and verification use when none is given: whatever the provider can serve."""
        ...

    def get_macro(self, indicator: str, start: str, end: str) -> pd.DataFrame:
        """Points of a MACRO_CATALOG series: columns reference_date, value, release_date (NaT when unknown)."""
        ...

    def get_events(self, kind: str, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Per ticker, dated events of one EVENT_KINDS kind: column `date` (release date for earnings, ex-date for
        dividends, effective date for splits) plus kind-specific columns (eps_surprise_pct, amount, ...)."""
        ...

    def get_fundamentals(self, field: str, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Per ticker, quarterly values of one FUNDAMENTAL_FIELDS field: columns period_end, value."""
        ...

    def expert_holdings(self, cik: str, start: str, end: str) -> list[dict[str, Any]]:
        """An investor's reported portfolios from their 13F filings : see remix_backtest.data.sec13f.Sec13F.history."""
        ...


_FACTORIES: dict[str, Callable[[], DataProvider]] = {}


def register_provider(name: str, factory: Callable[[], DataProvider]) -> None:
    """Make `REMIX_DATA_PROVIDER=<name>` resolve to `factory()`. This is how a data source that is not part of this
    package (a licensed feed, a broker's API, a local file store) is plugged in."""
    _FACTORIES[name.lower()] = factory


def get_provider() -> DataProvider:
    """Resolve the provider from REMIX_DATA_PROVIDER (default: synthetic)."""
    kind = os.environ.get("REMIX_DATA_PROVIDER", "synthetic").lower()
    if kind in _FACTORIES:
        return _FACTORIES[kind]()
    if kind == "synthetic":
        from remix_backtest.data.synthetic import SyntheticProvider

        return SyntheticProvider()
    if kind == "alpaca":
        from remix_backtest.data.public import AlpacaProvider

        return AlpacaProvider()
    raise RuntimeError(f"unknown data provider '{kind}'. Known: synthetic, alpaca" + "".join(f", {k}" for k in sorted(_FACTORIES)) + ". Add one with register_provider().")

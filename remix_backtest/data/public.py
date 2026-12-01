"""Real prices from public sources.

`AlpacaProvider` answers the engine from three places anyone can reach:

- Alpaca Market Data (a free account's keys in ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY): daily bars of US stocks
  and funds from 2016 and of the main coins from 2021, five-minute bars, and cash dividends;
- FRED, the St. Louis Fed (no key needed; FRED_API_KEY adds first-print values and real release dates): the macro
  series whose catalog entry says `source: fred`;
- the SEC and OpenFIGI (no key; set SEC_CONTACT to your own contact): investors' 13F filings.

What it cannot serve, it says so: indices, commodities and currencies; earnings dates and surprises; company
fundamentals; the macro series the catalog marks `source: external`.

Prices are adjusted for splits and spin-offs and not for dividends. Measured against a second price feed on the same
adjustment (Nov 17, 2026, 108 symbols) they agreed to 0.03% on the worst day, so the same strategy run on another
source should land close, but is not guaranteed to match to the cent.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from remix_backtest.data.alpaca import HISTORY_START, AlpacaClient, alpaca_symbol
from remix_backtest.data.fred import FredClient
from remix_backtest.data.intraday import IntradayStore, history_bars, market_of
from remix_backtest.data.provider import EVENT_KINDS, FIELDS, FUNDAMENTAL_FIELDS, MACRO_CATALOG, Bars

STALE_AFTER_BDAYS = 5  # a series that ends this many business days before the others has stopped trading
WINDOW_YEARS = 5       # the standard test period when none is given


def cache_dir() -> Path:
    """Where fetched data is kept between runs: REMIX_CACHE_DIR, or ~/.cache/remix-backtest."""
    return Path(os.environ.get("REMIX_CACHE_DIR") or Path.home() / ".cache" / "remix-backtest")


class AlpacaProvider:
    name = "alpaca"

    def __init__(self, client: AlpacaClient | None = None, cache: Path | None = None, fred: FredClient | None = None, sec: Any = None) -> None:
        self.history = client or AlpacaClient()  # `history`: the engine reads this to know dividends can be paid
        self.cache = Path(cache) if cache is not None else cache_dir()
        self.fred = fred or FredClient(self.cache / "fred")
        self._sec = sec
        self.now = lambda: pd.Timestamp.now(tz="America/New_York")  # the exchange's clock; tests set it
        self._daily: dict[tuple[str, str], pd.DataFrame] = {}  # (ticker, first day asked for) -> every finished day since
        self._dividends: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------------- the calendar
    def last_session(self, market: str = "stocks") -> str:
        """The latest day whose bars are final: for stocks, today from 16:30 New York time, otherwise the weekday
        before; for coins, yesterday on UTC time."""
        if market == "coins":
            return (self.now().tz_convert("UTC").normalize().tz_localize(None) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        now = self.now()
        day = now.normalize().tz_localize(None)
        if (now.hour, now.minute) < (16, 30):
            day -= pd.Timedelta(days=1)
        while day.weekday() >= 5:
            day -= pd.Timedelta(days=1)
        return day.strftime("%Y-%m-%d")

    def _finished_daily(self, ticker: str, start: str) -> pd.DataFrame | None:
        """Every finished daily bar of one ticker from `start`: fetched once per run and reused."""
        kind = (alpaca_symbol(ticker) or ("", ""))[0]
        if not kind:
            raise KeyError(f"no daily bars for {ticker}: this provider serves US stocks, funds and coins only")
        for (t, first), df in self._daily.items():
            if t == ticker and first <= start:
                return df
        last = self.last_session("coins" if kind == "crypto" else "stocks")
        upto = last  # a date alone includes that day's bar
        if kind == "stock":  # the free plan refuses a request that reaches into the last 15 minutes: stop 20 minutes before now
            day_end = (pd.Timestamp(last, tz="America/New_York") + pd.Timedelta(days=1)).tz_convert("UTC")
            upto = min(day_end, self.now().tz_convert("UTC") - pd.Timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
        df = self.history.daily_bars([ticker], max(start, HISTORY_START), upto).get(ticker)
        if df is not None:
            df = df[df.index <= pd.Timestamp(last)]
            self._daily[(ticker, start)] = df
        return df

    # ---------------------------------------------------------------- prices
    def get_bars(self, tickers: list[str], start: str, end: str) -> Bars:
        frames: dict[str, pd.DataFrame] = {}
        for t in tickers:
            df = self._finished_daily(t, start)
            if df is None or df.empty:
                raise KeyError(f"no daily bars for {t}")
            frames[t] = df.loc[start:end]
        empty = [t for t, f in frames.items() if f.empty]
        if empty:
            raise ValueError(f"no bars for {empty} in {start}..{end}; this history starts {HISTORY_START} for stocks and funds, 2021 for coins")
        latest = max(f.index.max() for f in frames.values())
        stale = {t: f.index.max() for t, f in frames.items() if f.index.max() < latest - pd.tseries.offsets.BDay(STALE_AFTER_BDAYS)}
        if stale:
            raise ValueError("stale series: " + ", ".join(f"{t} ends {d.date()}" for t, d in stale.items()) + f" while others run to {latest.date()}; drop it or end the window earlier")
        # Calendar rule: only days every requested series traded. A seven-day coin series next to stocks loses its
        # weekends. No forward-filled phantom bars.
        common = set.intersection(*(set(f.index) for f in frames.values()))
        if not common:
            raise ValueError(f"the requested tickers share no trading days in {start}..{end}")
        idx = pd.DatetimeIndex(sorted(common))
        return Bars(**{field: pd.DataFrame({t: frames[t][field].reindex(idx) for t in tickers}, index=idx).ffill() for field in FIELDS})

    def get_intraday_bars(self, tickers: list[str], start: str, end: str) -> Bars:
        """Five-minute bars of finished sessions in [start, end], kept on disk so a ticker is fetched once and then
        only extended. A session still trading is never included."""
        end = min(end, self.last_session(market_of(tickers)))
        if start > end:
            raise ValueError("no finished trading session in the range asked for")
        return history_bars(self.history, IntradayStore(self.cache / "intraday"), tickers, start, end, self.now())

    def get_dividends(self, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Cash dividends per ticker with an ex-date in [start, end]: columns `date`, `amount` (dollars per share on
        the basis the prices are on), `raw` and `special`. Tickers without dividends are absent."""
        names = [t for t in tickers if (alpaca_symbol(t) or ("", ""))[0] == "stock"]
        need = [t for t in names if t not in self._dividends]
        if need:
            got = self.history.dividends(need, HISTORY_START, "2100-01-01")
            for t in need:
                self._dividends[t] = got.get(t, pd.DataFrame(columns=["date", "amount", "raw", "special"]))
        out: dict[str, pd.DataFrame] = {}
        for t in names:
            df = self._dividends[t]
            df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].reset_index(drop=True) if len(df) else df
            if len(df):
                out[t] = df
        return out

    def default_window(self) -> tuple[str, str]:
        """The last WINDOW_YEARS years of finished sessions, or as much of that as SPY's history holds."""
        end = self.last_session()
        floor = (pd.Timestamp(end) - pd.DateOffset(years=WINDOW_YEARS)).strftime("%Y-%m-%d")
        df = self._finished_daily("SPY", floor)
        if df is None or df.empty:
            raise KeyError("no data for SPY")
        return max(df.index.min().strftime("%Y-%m-%d"), floor), df.index.max().strftime("%Y-%m-%d")

    # ---------------------------------------------------------------- beyond prices
    def get_macro(self, indicator: str, start: str, end: str) -> pd.DataFrame:
        if indicator not in MACRO_CATALOG:
            raise KeyError(f"unknown macro indicator '{indicator}'; known: {sorted(MACRO_CATALOG)}")
        entry = MACRO_CATALOG[indicator]
        if entry.get("source") != "fred":
            public = sorted(k for k, v in MACRO_CATALOG.items() if v.get("source") == "fred")
            raise KeyError(f"'{indicator}' has no public source in this package (catalog source 'external'). Series from FRED: {public}")
        return self.fred.series(str(entry["id"]), start, end, transform=entry.get("transform"), vintages=int(entry["lag_days"]) > 1)  # type: ignore[arg-type]

    def get_events(self, kind: str, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        if kind not in EVENT_KINDS:
            raise KeyError(f"unknown event kind '{kind}'")
        if kind != "dividend":
            raise KeyError(f"'{kind}' events are not available from this provider's sources; 'dividend' is")
        s0, e0 = pd.Timestamp(start) - pd.Timedelta(days=120), pd.Timestamp(end) + pd.Timedelta(days=120)
        paid = self.get_dividends(tickers, "1990-01-01", "2100-01-01")
        out: dict[str, pd.DataFrame] = {}
        for t in tickers:
            df = paid.get(t)
            rows = [] if df is None else [{"date": d, "amount": float(a), "pay_date": None, "announced": None} for d, a in zip(df["date"], df["raw"]) if s0 <= d <= e0]
            out[t] = pd.DataFrame(rows, columns=["date", "amount", "pay_date", "announced"])
        return out

    def get_fundamentals(self, field: str, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        if field not in FUNDAMENTAL_FIELDS:
            raise KeyError(f"unknown fundamental field '{field}'; known: {FUNDAMENTAL_FIELDS}")
        raise KeyError("company fundamentals are not available from this provider's sources")

    def expert_holdings(self, cik: str, start: str, end: str) -> list[dict[str, Any]]:
        """What an investor reported holding, filing by filing, from the SEC. A ticker is accepted on OpenFIGI's word
        that it is a US listing; a stricter caller passes `confirm` to `Sec13F.history` to check each ticker against its
        own price source's company name."""
        if self._sec is None:
            from remix_backtest.data.sec13f import Sec13F

            self._sec = Sec13F(self.cache / "sec13f")
        return self._sec.history(cik, start, end)

    def describe(self) -> dict[str, str]:
        start, end = self.default_window()
        return {"provider": "alpaca",
                "prices": "Alpaca daily bars for US stocks, funds and the main coins",
                "history": f"the standard test period is {start} to {end}; stocks and funds reach back to 2016, coins to 2021",
                "macro": "FRED series, each visible from its release date or its reference date plus a publication lag",
                "adjustment": "prices are adjusted for splits and spin-offs, not for dividends. Cash dividends are paid into the account on the "
                              "ex-dividend date, and the benchmark reinvests its own, so returns include dividends."}

"""Deterministic synthetic market data for tests and demos.

Any ticker works: its seed is derived from its symbol, so the same ticker
always produces the same path. Business-day calendar, no holidays.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from remix_backtest.data.provider import EVENT_KINDS, FUNDAMENTAL_FIELDS, MACRO_CATALOG, Bars


def _seed(ticker: str) -> int:
    return int(hashlib.sha1(ticker.encode()).hexdigest()[:8], 16)


class SyntheticProvider:
    name = "synthetic"

    def __init__(self, annual_drift: float = 0.08, annual_vol: float = 0.25) -> None:
        self.drift = annual_drift
        self.vol = annual_vol
        self.now = lambda: pd.Timestamp.now(tz="America/New_York")  # the exchange's clock; tests set it
        self._five: dict[tuple[str, str], pd.DataFrame] = {}  # a ticker's made-up 5-minute bars up to a day, generated once

    def last_session(self, market: str = "stocks") -> str:
        """The latest weekday whose session has finished: today from 16:30 New York time, otherwise the weekday before.
        For coins: yesterday on UTC time."""
        if market == "coins":
            return (self.now().tz_convert("UTC").normalize().tz_localize(None) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        now = self.now()
        day = now.normalize().tz_localize(None)
        if (now.hour, now.minute) < (16, 30):
            day -= pd.Timedelta(days=1)
        while day.weekday() >= 5:
            day -= pd.Timedelta(days=1)
        return day.strftime("%Y-%m-%d")

    def live_bars(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        """Today's finished five-minute bars per ticker, by this provider's clock: the same made-up bars `get_intraday_bars`
        gives for the day, as far as the clock has got. Empty at a weekend and before 09:35."""
        coins = [t for t in tickers if t.lower().startswith("crypto:")]
        now = self.now().tz_convert("UTC").tz_localize(None) if coins else self.now().tz_localize(None)
        if not coins and now.weekday() >= 5:
            return {}
        day = now.normalize().strftime("%Y-%m-%d")
        tickers = coins or [t for t in tickers if ":" not in t]
        if not tickers:
            return {}
        if coins:  # like the live source: the current UTC day from its first bar, and the last two hours of the day before
            b = self.get_intraday_bars(tickers, (now.normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), day)
            keep = b.dates[b.dates >= now.normalize() - pd.Timedelta(hours=2)]
            b = type(b)(**{f: getattr(b, f).loc[keep] for f in ("open", "high", "low", "close", "volume")})
        else:
            b = self.get_intraday_bars(tickers, day, day)
        done = b.dates[b.dates + pd.Timedelta(minutes=5, seconds=20) <= now]
        return {t: pd.DataFrame({f: getattr(b, f)[t].loc[done] for f in ("open", "high", "low", "close", "volume")}) for t in tickers} if len(done) else {}

    def default_window(self) -> tuple[str, str]:
        return ("2024-01-01", "2025-10-31")

    def intraday(self, tickers: list[str]) -> dict[str, dict[str, object]]:
        """A made-up session for tests and demos: the 390 minutes of the latest weekday, each ticker drifting a little
        from its previous close on a path fixed by its symbol and the day. Not market data."""
        day = pd.Timestamp.now(tz="America/New_York").normalize()
        while day.weekday() >= 5:
            day -= pd.Timedelta(days=1)
        minutes = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=390, freq="min").tz_convert("UTC")
        out: dict[str, dict[str, object]] = {}
        for t in tickers:
            rng = np.random.default_rng(_seed(t + str(day.date())))
            prev = float(rng.uniform(20, 500))
            i = np.arange(390)
            path = prev * (1 + rng.uniform(-0.015, 0.015) * i / 389 + 0.002 * np.sin(i / 25 + rng.uniform(0, 6)))
            out[t] = {"prev_close": prev, "points": pd.Series(path, index=minutes), "updated": str(minutes[-1]), "session": True}
        return out

    INTRADAY_EPOCH = "2015-01-05"

    def get_intraday_bars(self, tickers: list[str], start: str, end: str) -> Bars:
        """Made-up five-minute bars, 78 a business day, on New York wall-clock time (data/intraday.py). Each ticker's
        path is fixed by its symbol and counted from a fixed first day, so the same bar has the same prices whatever
        range is asked for. Not market data, and not the same walk as the daily bars."""
        from remix_backtest.data.intraday import BAR_MINUTES, COIN_BARS, SESSION_BARS, SESSION_OPEN, market_of, to_bars

        if market_of(tickers) == "coins":  # 288 bars every day of the week, on UTC time
            SESSION_BARS, SESSION_OPEN = COIN_BARS, 0
            days = pd.date_range("2021-01-01", end)
        else:
            days = pd.bdate_range(self.INTRADAY_EPOCH, end)
        if len(days) == 0 or pd.Timestamp(start) > days[-1]:
            raise ValueError("empty date range")
        offsets = pd.to_timedelta(SESSION_OPEN + BAR_MINUTES * np.arange(SESSION_BARS), unit="m")
        index = pd.DatetimeIndex((days.values[:, None] + offsets.values[None, :]).ravel())
        first = pd.Timestamp(start)
        n = len(index)
        per_year = (365 if SESSION_OPEN == 0 else 252) * SESSION_BARS
        frames: dict[str, pd.DataFrame] = {}
        for t in tickers:
            if (t, end) in self._five:
                frames[t] = self._five[(t, end)].loc[first:]
                continue
            rng = np.random.default_rng(_seed(t + ":5m"))
            vol = self.vol * rng.uniform(0.6, 1.6)
            drift = self.drift * rng.uniform(-0.5, 1.5)
            p0 = float(rng.uniform(20, 500))
            # one row of random numbers per day, so a day's bars never depend on how many days come after it
            z = rng.normal(size=(len(days), 1 + 4 * SESSION_BARS))
            step = (drift / per_year + vol / np.sqrt(per_year) * z[:, 1:1 + SESSION_BARS]).ravel()  # each bar's move, open to close
            gap = np.zeros(n)
            gap[::SESSION_BARS] = (0.0 if SESSION_OPEN == 0 else vol / np.sqrt(252) * 0.3) * z[:, 0]  # overnight, before each day's first bar; a coin has no night
            gap[0] = 0.0
            close = p0 * np.exp(np.cumsum(step + gap))
            open_ = close / np.exp(step)
            wick = np.abs(vol / np.sqrt(per_year) * 0.5 * z[:, 1 + SESSION_BARS:1 + 3 * SESSION_BARS]).reshape(len(days), 2, SESSION_BARS)
            wick = [wick[:, 0, :].ravel(), wick[:, 1, :].ravel()]
            busy = 1.0 + 1.5 * np.abs(np.tile(np.linspace(-1, 1, SESSION_BARS), len(days)))  # more volume near the open and the close
            volume = 40_000 * np.exp(0.5 * z[:, 1 + 3 * SESSION_BARS:].ravel()) * busy
            if len(self._five) >= 24:
                self._five.pop(next(iter(self._five)))
            self._five[(t, end)] = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + wick[0]), "low": np.minimum(open_, close) * (1 - wick[1]),
                                                 "close": close, "volume": volume}, index=index)
            frames[t] = self._five[(t, end)].loc[first:]
        return to_bars(frames)

    def describe(self) -> dict[str, str]:
        return {"provider": "synthetic", "prices": "deterministic random walks, one per ticker; not market data",
                "history": "any date range", "adjustment": "not applicable",
                "five_minute_bars": "for a strategy whose bar is 5m: made-up five-minute bars, 78 a business day; not market data"}

    # Plain symbols that are funds in the real world, so tests and demos classify like the live provider would.
    ETFS = {"SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "IVV", "VEU", "VGK", "EFA", "EEM", "EWJ", "IEF", "TLT", "AGG", "BND", "LQD", "BIL", "SGOV", "SHV", "GLD", "SLV",
            "DBC", "USO", "VNQ", "IYR", "RWX", "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC", "VGT", "SMH", "VYM", "SCHD", "DVY",
            "HDV", "SPYD", "DGRO", "SCHG", "USMV", "SPLV", "TQQQ", "SQQQ", "UPRO", "SOXL", "SH", "PSQ", "UVXY", "VXX", "ARKK", "IBIT", "ETHA", "GBTC", "BITO",
            "INDA", "FXI", "EWZ", "KWEB", "EWG", "STK", "NVDL"}

    def classify(self, tickers: list[str]) -> dict[str, str]:
        from remix_backtest.data.assets import PREFIX_TYPE

        out: dict[str, str] = {}
        for t in tickers:
            cls = t.split(":", 1)[0].lower() if ":" in t else "stock"
            out[t] = PREFIX_TYPE.get(cls, "etfs" if t.upper() in self.ETFS else "stocks")
        return out

    def lookup(self, query: str) -> list[dict[str, object]]:
        q = query.strip()
        if not q:
            return []
        t = q if ":" in q else q.upper()
        return [{"ticker": t, "symbol": t.split(":")[-1].upper(), "name": f"Synthetic {t}", "class": t.split(":")[0] if ":" in t else "stock",
                 "exchange": "SYN", "currency": "USD", "price": None}]

    # ---- the other data sets, deterministic per key
    def get_macro(self, indicator: str, start: str, end: str) -> pd.DataFrame:
        if indicator not in MACRO_CATALOG:
            raise KeyError(f"unknown macro indicator '{indicator}'")
        rng = np.random.default_rng(_seed("macro:" + indicator))
        ref = pd.date_range("2010-01-31", end, freq="ME")
        base = {"inflation": 3.0, "core_inflation": 2.8, "pce_inflation": 2.5, "core_pce_inflation": 2.6, "unemployment": 4.5, "fed_funds_rate": 3.0,
                "fed_funds_effective": 3.0, "gdp_growth": 2.0, "treasury_10y": 4.0, "treasury_2y": 3.8, "treasury_3m": 3.9, "yield_curve_10y2y": 0.2,
                "breakeven_inflation_10y": 2.2, "high_yield_spread": 3.5, "wti_oil_price": 75.0, "natural_gas_price": 3.0}.get(indicator, 50.0)
        vals = base + np.cumsum(rng.normal(0, 0.15, len(ref)))
        lag = int(MACRO_CATALOG[indicator]["lag_days"])
        df = pd.DataFrame({"reference_date": ref, "value": vals, "release_date": ref + pd.Timedelta(days=lag)})
        return df[(df["reference_date"] >= pd.Timestamp(start) - pd.Timedelta(days=400)) & (df["reference_date"] <= pd.Timestamp(end))].reset_index(drop=True)

    def expert_holdings(self, cik: str, start: str, end: str) -> list[dict[str, object]]:
        """Made-up quarterly filings for tests and demos: a filing becomes public 45 days after each quarter's end, each
        holding a few of a fixed list with weights fixed by the investor and the quarter. Not anyone's real holdings."""
        names = ["AAPL", "MSFT", "KO", "AXP", "BAC", "CVX", "OXY", "KHC", "MCO", "DVA"]
        s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
        quarters = pd.date_range(s0 - pd.Timedelta(days=200), e0, freq="QE")
        states = []
        for q in quarters:
            visible = q + pd.Timedelta(days=45)
            if visible > e0:
                break
            rng = np.random.default_rng(_seed(f"13f:{cik}:{q.date()}"))
            picks = sorted(rng.choice(len(names), size=4, replace=False))
            raw = rng.uniform(1, 5, size=4)
            states.append({"visible": str(visible.date()), "report_date": str(q.date()), "accession": f"0000000000-{q.year % 100:02d}-{q.quarter:06d}",
                           "weights": {names[i]: float(w / raw.sum()) for i, w in zip(picks, raw)}, "unmapped": 0.0, "skipped_options": 0})
        before = [st for st in states if pd.Timestamp(st["visible"]) <= s0]
        return ([before[-1]] if before else []) + [st for st in states if pd.Timestamp(st["visible"]) > s0]

    def get_events(self, kind: str, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        if kind not in EVENT_KINDS:
            raise KeyError(f"unknown event kind '{kind}'")
        out: dict[str, pd.DataFrame] = {}
        s0, e0 = pd.Timestamp(start) - pd.Timedelta(days=120), pd.Timestamp(end) + pd.Timedelta(days=120)
        for t in tickers:
            rng = np.random.default_rng(_seed(f"{kind}:{t}"))
            if kind == "split":
                out[t] = pd.DataFrame({"date": pd.to_datetime([]), "description": []})
                continue
            offset = int(rng.integers(0, 28))  # each company reports on its own day of the month
            months = [1, 4, 7, 10] if kind == "earnings" else [2, 5, 8, 11]
            dates = [pd.Timestamp(year=y, month=m, day=1) + pd.Timedelta(days=offset) for y in range(s0.year, e0.year + 1) for m in months]
            dates = [d for d in dates if s0 <= d <= e0]
            if kind == "earnings":
                out[t] = pd.DataFrame({"date": dates, "eps_actual": rng.uniform(0.5, 3.0, len(dates)).round(2), "eps_surprise_pct": rng.normal(2.0, 6.0, len(dates)).round(2)})
            else:
                out[t] = pd.DataFrame({"date": dates, "amount": rng.uniform(0.1, 1.0, len(dates)).round(3)})
        return out

    def get_fundamentals(self, field: str, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        if field not in FUNDAMENTAL_FIELDS:
            raise KeyError(f"unknown fundamental field '{field}'")
        out: dict[str, pd.DataFrame] = {}
        ends = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=400), end, freq="QE")
        for t in tickers:
            rng = np.random.default_rng(_seed(f"fund:{field}:{t}"))
            base = {"earningsPerShare": 2.0, "revenuePerShare": 30.0, "roe": 15.0, "grossMargin": 40.0}.get(field, 10.0)
            out[t] = pd.DataFrame({"period_end": ends, "value": base + np.cumsum(rng.normal(0, base * 0.03, len(ends)))})
        return out

    def get_bars(self, tickers: list[str], start: str, end: str) -> Bars:
        dates = pd.bdate_range(start, end)
        if len(dates) == 0:
            raise ValueError("empty date range")
        frames = {f: {} for f in ("open", "high", "low", "close", "volume")}
        for t in tickers:
            rng = np.random.default_rng(_seed(t))
            # per-ticker character
            vol = self.vol * rng.uniform(0.6, 1.6)
            drift = self.drift * rng.uniform(-0.5, 1.5)
            p0 = float(rng.uniform(20, 500))
            daily = rng.normal(drift / 252, vol / np.sqrt(252), len(dates))
            close = p0 * np.exp(np.cumsum(daily))
            gap = rng.normal(0, vol / np.sqrt(252) * 0.3, len(dates))
            open_ = np.concatenate([[p0], close[:-1]]) * np.exp(gap)
            intraday = np.abs(rng.normal(0, vol / np.sqrt(252) * 0.5, len(dates)))
            high = np.maximum(open_, close) * (1 + intraday)
            low = np.minimum(open_, close) * (1 - intraday)
            volume = rng.lognormal(mean=np.log(2_000_000), sigma=0.4, size=len(dates))
            frames["open"][t] = open_
            frames["high"][t] = high
            frames["low"][t] = low
            frames["close"][t] = close
            frames["volume"][t] = volume
        mk = lambda f: pd.DataFrame(frames[f], index=dates)  # noqa: E731
        return Bars(open=mk("open"), high=mk("high"), low=mk("low"), close=mk("close"), volume=mk("volume"))

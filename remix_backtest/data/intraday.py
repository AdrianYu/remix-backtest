"""Five-minute bars for strategies that trade during the day.

A session is the exchange's regular hours, 09:30 to 16:00 New York time: 78 five-minute bars, each stamped with the
time it starts, in New York wall-clock time with no zone attached (so "10:00" means the same thing in summer and
winter, and a bar's day is simply its date). Half days have fewer bars; the last bar of a day is read from the data,
never from the clock.

History comes from Alpaca (1-minute and 5-minute bars back to 2016 on the free plan, measured Nov 17, 2026) and is
kept one parquet file per ticker, with the range of days it covers beside it. Only finished sessions are stored.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.data.provider import Bars

BAR = "5m"
BAR_MINUTES = 5
SESSION_OPEN = 9 * 60 + 30   # minutes after midnight, New York
SESSION_CLOSE = 16 * 60
SESSION_BARS = (SESSION_CLOSE - SESSION_OPEN) // BAR_MINUTES  # 78
FIELDS = ["open", "high", "low", "close", "volume"]
MAX_TICKERS = 10  # a 5-minute strategy may name this many tickers (first release)
DAY_MINUTES = 24 * 60
COIN_BARS = DAY_MINUTES // BAR_MINUTES  # 288: a coin trades every five minutes of every day


def market_of(tickers: list[str]) -> str:
    """What a 5-minute strategy's tickers trade on: "stocks" (US stocks and funds: a session a day,
    New York time) or "coins" (`crypto:` tickers: around the clock, every day, on UTC time, the day running from
    midnight to midnight UTC). The two cannot be mixed: they do not share a clock. Raises ValueError for a mix or for
    anything else (indices, gold and currencies have no 5-minute history)."""
    coins = [t for t in tickers if t.lower().startswith("crypto:")]
    other = [t for t in tickers if ":" in t and t not in coins]
    if other:
        raise ValueError(f"a 5-minute strategy can trade US stocks and funds, or coins; there is no 5-minute history for {', '.join(other)}")
    if coins and len(coins) != len(tickers):
        raise ValueError("a 5-minute strategy trades either stocks and funds or coins, not both: stocks have a session on New York time, coins trade around the clock")
    return "coins" if coins else "stocks"


def day_end(market: str, day: pd.Timestamp) -> int:
    """Minutes after midnight at which `day` ends on that market's clock."""
    return DAY_MINUTES if market == "coins" else session_close(day)


def day_start(market: str) -> int:
    return 0 if market == "coins" else SESSION_OPEN


def minutes_of(index: pd.DatetimeIndex) -> np.ndarray:
    """Minutes after midnight of each bar's start."""
    return (index.hour * 60 + index.minute).to_numpy()


def parse_clock(text: str, market: str = "stocks") -> int:
    """"09:45" -> 585. Raises ValueError for anything that is not a time inside the trading day: 09:30 to 16:00 New
    York time for stocks, 00:00 to 24:00 UTC for coins."""
    try:
        h, m = str(text).strip().split(":")
        minutes = int(h) * 60 + int(m)
    except (ValueError, AttributeError) as e:
        raise ValueError(f"'{text}' is not a time like 10:30") from e
    if int(m) > 59 or minutes > DAY_MINUTES or minutes < 0:
        raise ValueError(f"'{text}' is not a time of day")
    if market != "coins" and not SESSION_OPEN <= minutes <= SESSION_CLOSE:
        raise ValueError(f"'{text}' is outside the trading day (09:30 to 16:00 New York time)")
    return minutes


EARLY_CLOSE = 13 * 60  # on a half day the session ends at 13:00


def early_closes(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The days among `days` on which the US stock market closes at 13:00 New York time: the Friday after Thanksgiving
    (the fourth Thursday of November), Christmas Eve, and July 3, each when it is a trading day (July 3 is one from
    Monday to Thursday; on a Friday it is the holiday itself). The exchange's own rule, in force throughout the
    history kept here (2016 on); checked against the data for 2021 to 2025 and NYSE's calendar for 2026."""
    days = pd.DatetimeIndex(days).normalize().unique()
    weekday = days.day_of_week
    eve = (days.month == 12) & (days.day == 24) & (weekday < 5)
    july3 = (days.month == 7) & (days.day == 3) & (weekday < 4)
    # the fourth Thursday of November falls on the 22nd to the 28th, so the Friday after it on the 23rd to the 29th
    black_friday = (days.month == 11) & (weekday == 4) & (days.day >= 23) & (days.day <= 29)
    return days[eve | july3 | black_friday]


def session_only(df: pd.DataFrame) -> pd.DataFrame:
    """Without the bars after 13:00 on a half day. A data source keeps printing trades until 16:00 on those days
    (measured: Alpaca gives 76 to 78 bars), but that is thin after-hours trading, not a session a rule should trade in.
    Funds trade a quarter of an hour longer on half days; those three bars are left out too."""
    if df.empty:
        return df
    idx = pd.DatetimeIndex(df.index)
    half = idx.normalize().isin(early_closes(idx))
    return df[~(half & (minutes_of(idx) >= EARLY_CLOSE))]


def regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Bars stamped in UTC -> the regular session only, on New York wall-clock time."""
    if df.empty:
        return df
    idx = pd.DatetimeIndex(df.index)
    idx = (idx.tz_localize("UTC") if idx.tz is None else idx).tz_convert("America/New_York").tz_localize(None)
    out = df.set_axis(idx)
    m = minutes_of(idx)
    out = out[(m >= SESSION_OPEN) & (m < SESSION_CLOSE)]
    return session_only(out[~out.index.duplicated(keep="last")].sort_index())


def five_minute_bars(minutes: pd.DataFrame) -> pd.DataFrame:
    """One-minute bars stamped in UTC -> five-minute bars of the regular session on New York time, each stamped with
    its start: the first minute's open, the highest high, the lowest low, the last minute's close, the summed volume.
    This is how a session in progress is read from a feed of one-minute prices: bars built this way matched Alpaca's
    five-minute bars to a few hundredths of a percent on Nov 17, 2026."""
    m = regular_hours(minutes)
    if m.empty:
        return m
    return m.groupby(m.index.floor(f"{BAR_MINUTES}min")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                                            close=("close", "last"), volume=("volume", "sum"))


def five_minute_bars_utc(minutes: pd.DataFrame) -> pd.DataFrame:
    """One-minute bars stamped in UTC -> five-minute bars on UTC time with no zone attached, each stamped with its
    start. For coins, which have no session."""
    if minutes.empty:
        return minutes
    idx = pd.DatetimeIndex(minutes.index)
    m = minutes.set_axis((idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).tz_localize(None))
    m = m[~m.index.duplicated(keep="last")].sort_index()
    return m.groupby(m.index.floor(f"{BAR_MINUTES}min")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                                            close=("close", "last"), volume=("volume", "sum"))


def session_close(day: pd.Timestamp) -> int:
    """Minutes after midnight at which `day`'s session ends: 13:00 on a half day, otherwise 16:00."""
    return EARLY_CLOSE if len(early_closes(pd.DatetimeIndex([day]))) else SESSION_CLOSE


def to_bars(frames: dict[str, pd.DataFrame]) -> Bars:
    """One frame per field, bars x tickers, on the union of every ticker's bars. A ticker with no trade in a bar that
    others have gets a flat bar at its last price of that day (no volume); before its first trade of a day it has no
    value. Nothing is carried from one day into the next."""
    if not frames:
        raise ValueError("no intraday bars")
    index = None
    for df in frames.values():
        index = df.index if index is None else index.union(df.index)
    index = pd.DatetimeIndex(index).sort_values()
    day = index.normalize()
    out: dict[str, dict[str, pd.Series]] = {f: {} for f in FIELDS}
    for t, df in frames.items():
        df = df.reindex(index)
        last = df["close"].groupby(day).ffill()
        missing = df["close"].isna()
        for f in ("open", "high", "low", "close"):
            out[f][t] = df[f].where(~missing, last)
        out["volume"][t] = df["volume"].where(~missing, 0.0).where(last.notna())
    mk = lambda f: pd.DataFrame(out[f], index=index)  # noqa: E731
    return Bars(open=mk("open"), high=mk("high"), low=mk("low"), close=mk("close"), volume=mk("volume"))


def daily_from_intraday(fields: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Each day's open, high, low, close and volume, read off the 5-minute bars themselves: the first open, the highest
    high, the lowest low, the last close, the summed volume. Indexed by day."""
    day = pd.DatetimeIndex(fields["close"].index).normalize()
    return {
        "open": fields["open"].groupby(day).first(),
        "high": fields["high"].groupby(day).max(),
        "low": fields["low"].groupby(day).min(),
        "close": fields["close"].groupby(day).last(),
        "volume": fields["volume"].groupby(day).sum(min_count=1),
    }


class IntradayStore:
    """<dir>/<TICKER>.parquet holds a ticker's 5-minute bars; <dir>/<TICKER>.json the first and last day asked for and
    fetched, so a holiday inside the range is not asked for again."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _path(self, ticker: str, ext: str) -> Path:
        return self.folder / f"{ticker.replace(':', '__').replace('/', '_')}.{ext}"

    def span(self, ticker: str) -> tuple[str, str] | None:
        f = self._path(ticker, "json")
        if not f.exists() or not self._path(ticker, "parquet").exists():
            return None
        try:
            meta = json.loads(f.read_text())
            return str(meta["from"]), str(meta["to"])
        except (ValueError, KeyError, OSError):
            return None

    def load(self, ticker: str) -> pd.DataFrame | None:
        f = self._path(ticker, "parquet")
        if not f.exists():
            return None
        return pd.read_parquet(f).sort_index()

    def save(self, ticker: str, df: pd.DataFrame, first: str, last: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for ext, write in (("parquet", lambda tmp: df[FIELDS].sort_index().to_parquet(tmp)),
                           ("json", lambda tmp: tmp.write_text(json.dumps({"from": first, "to": last, "bar": BAR})))):
            f = self._path(ticker, ext)
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
            write(tmp)
            tmp.replace(f)  # a reader never sees a half-written file

    def add(self, ticker: str, new: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
        """Merge newly fetched bars covering [first, last] into what is stored, and widen the covered range."""
        old, span = self.load(ticker), self.span(ticker)
        merged = new if old is None else pd.concat([old, new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        lo, hi = (first, last) if span is None else (min(first, span[0]), max(last, span[1]))
        self.save(ticker, merged, lo, hi)
        return merged


def history_bars(source: Any, store: IntradayStore, tickers: list[str], start: str, end: str, now: pd.Timestamp) -> Bars:
    """Five-minute bars of the days [start, end] for one market's tickers, read through the store: a ticker is fetched
    from `source` (anything with `intraday_bars(tickers, start, end, now=)`, such as the Alpaca client) once and then
    only extended at either end. `end` must already be a finished day. Stock bars outside the session are dropped;
    coins have no session and keep every bar."""
    keep = (lambda df: df) if market_of(tickers) == "coins" else session_only
    day = pd.Timedelta(days=1)
    frames: dict[str, pd.DataFrame] = {}
    for t in tickers:
        span = store.span(t)
        wanted = [(start, end)] if span is None else (
            ([(start, (pd.Timestamp(span[0]) - day).strftime("%Y-%m-%d"))] if start < span[0] else [])
            + ([((pd.Timestamp(span[1]) + day).strftime("%Y-%m-%d"), end)] if end > span[1] else []))
        for lo, hi in wanted:
            got = source.intraday_bars([t], lo, hi, now=now)
            if t in got:
                store.add(t, got[t], lo, hi)
            elif span is not None:  # nothing new (a weekend, a holiday): remember the range was asked for
                old = store.load(t)
                store.save(t, old, min(lo, span[0]), max(hi, span[1]))
            span = store.span(t)
        df = store.load(t)
        df = None if df is None else keep(df[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end) + day)])
        if df is None or df.empty:
            raise KeyError(f"no 5-minute bars for {t} between {start} and {end}")
        frames[t] = df
    return to_bars(frames)

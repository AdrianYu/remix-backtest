"""The bars a simulation walks through, in order, whatever their size.

A `Clock` holds the prices of every bar for every ticker, and three facts about each bar that the loop needs: which
day it belongs to, whether it is the last bar of its session (the day's close, for a daily bar always), and what the
moments inside it are called in the record ("open" and "close" for a daily bar, "bar" for a bar inside the day).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NAN = float("nan")


class Quotes:
    """One bar's prices of one kind (its opens, its closes), read by ticker."""

    __slots__ = ("row", "col")

    def __init__(self, row: np.ndarray, col: dict[str, int]) -> None:
        self.row, self.col = row, col

    def get(self, ticker: str, default: float = NAN) -> float:
        j = self.col.get(ticker)
        return default if j is None else float(self.row[j])

    def __getitem__(self, ticker: str) -> float:
        return float(self.row[self.col[ticker]])


class Clock:
    def __init__(self, index: pd.DatetimeIndex, tickers: list[str], fields: dict[str, np.ndarray], day: pd.DatetimeIndex, ends: np.ndarray,
                 phases: tuple[str, str], **more: Any) -> None:
        self.index, self.tickers, self.day, self.phases = index, tickers, day, phases
        self.col = {t: j for j, t in enumerate(tickers)}
        self.O, self.H, self.L, self.C = fields["open"], fields["high"], fields["low"], fields["close"]
        self.day_code = day.asi8
        self.ends = ends.tolist()  # for each bar: is it the last of its session
        for k, v in more.items():
            setattr(self, k, v)

    def open(self, i: int) -> Quotes:
        return Quotes(self.O[i], self.col)

    def close(self, i: int) -> Quotes:
        return Quotes(self.C[i], self.col)

    @classmethod
    def daily(cls, bars: Any) -> "Clock":
        """One bar a day: every bar is a whole session, with an open and a close to trade at."""
        index = bars.dates
        tickers = list(bars.close.columns)
        fields = {f: getattr(bars, f)[tickers].to_numpy(dtype=float) for f in ("open", "high", "low", "close")}
        return cls(index, tickers, fields, index, np.ones(len(index), dtype=bool), ("open", "close"))

    @classmethod
    def inside_the_day(cls, index: pd.DatetimeIndex, tickers: list[str], fields: dict[str, np.ndarray], market: str = "stocks",
                       open_ended: bool = False) -> "Clock":
        """Bars inside the day (five minutes each), given as arrays in the order of `tickers`. A stock's session ends at
        16:00 New York time (13:00 on a half day); a coin's day runs from midnight to midnight UTC. `open_ended`: the bars
        stop in the middle of a session (a live record), so the last one is not the end of its day unless the clock says so."""
        from remix_backtest.data.intraday import BAR_MINUTES, DAY_MINUTES, EARLY_CLOSE, SESSION_CLOSE, early_closes, minutes_of

        minute = minutes_of(index)
        day = index.normalize()
        code = day.asi8
        session_end = np.full(len(index), DAY_MINUTES) if market == "coins" else np.where(day.isin(early_closes(day)), EARLY_CLOSE, SESSION_CLOSE)
        ends = minute + BAR_MINUTES >= session_end
        if len(index):
            ends[:-1] |= code[1:] != code[:-1]
            if not open_ended:
                ends[-1] = True
        return cls(index, tickers, fields, day, ends, ("bar", "bar"), minute=minute.tolist(), session_end=session_end.tolist(), market=market)

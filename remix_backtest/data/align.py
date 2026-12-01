"""Turning dated records into causal, calendar-aligned series and panels.

The rule everywhere: a value is visible from the day it was published, never from the day it describes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def visible_from(points: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Add a `visible` column: release_date when known, else reference_date + lag_days."""
    out = points.copy()
    ref = pd.to_datetime(out["reference_date"])
    rel = pd.to_datetime(out["release_date"]) if "release_date" in out else pd.Series(pd.NaT, index=out.index)
    out["visible"] = rel.where(rel.notna(), ref + pd.Timedelta(days=lag_days)).dt.normalize()
    return out.sort_values("visible")


def step_series(points: pd.DataFrame, dates: pd.DatetimeIndex, value_col: str = "value") -> pd.Series:
    """For each date, the latest value whose `visible` date is on or before it; NaN before the first one."""
    if points.empty:
        return pd.Series(np.nan, index=dates, dtype=float)
    pts = points.dropna(subset=["visible"]).sort_values("visible")
    pts = pts.groupby("visible", as_index=False).last()
    s = pd.Series(pts[value_col].to_numpy(dtype=float), index=pd.DatetimeIndex(pts["visible"]))
    return s.reindex(s.index.union(dates)).ffill().reindex(dates)


def event_mask(events: dict[str, pd.DataFrame], dates: pd.DatetimeIndex, tickers: list[str], days_before: int, days_after: int) -> pd.DataFrame:
    """True on the trading days from `days_before` sessions before each event to `days_after` sessions after it."""
    out = pd.DataFrame(False, index=dates, columns=tickers)
    pos = pd.Series(np.arange(len(dates)), index=dates)
    for t in tickers:
        ev = events.get(t)
        if ev is None or ev.empty:
            continue
        for d in pd.to_datetime(ev["date"]).dt.normalize():
            i = int(dates.searchsorted(d))  # first trading day on or after the event
            if i >= len(dates) and days_before == 0:
                continue
            lo, hi = max(0, i - days_before), min(len(dates) - 1, i + days_after)
            if lo <= hi:
                out.iloc[lo:hi + 1, out.columns.get_loc(t)] = True
    return out


def step_panel(values: dict[str, pd.DataFrame], dates: pd.DatetimeIndex, tickers: list[str], lag_days: int,
               date_col: str = "period_end", value_col: str = "value") -> pd.DataFrame:
    """Per ticker, the latest periodic value visible on each date (visible = date_col + lag_days)."""
    cols = {}
    for t in tickers:
        v = values.get(t)
        if v is None or v.empty:
            cols[t] = pd.Series(np.nan, index=dates, dtype=float)
            continue
        pts = pd.DataFrame({"reference_date": pd.to_datetime(v[date_col]), "value": v[value_col].astype(float)})
        cols[t] = step_series(visible_from(pts, lag_days), dates)
    return pd.DataFrame(cols, index=dates)

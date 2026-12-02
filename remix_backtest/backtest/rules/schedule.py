"""The days a schedule falls on."""
from __future__ import annotations

import pandas as pd


def rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> set[pd.Timestamp]:
    """Every day, or the first trading day of each week or month."""
    if freq == "daily":
        return set(dates)
    s = pd.Series(dates, index=dates)
    if freq == "weekly":
        key = s.dt.isocalendar().year.astype(str) + "-" + s.dt.isocalendar().week.astype(str)
    else:
        key = s.dt.year.astype(str) + "-" + s.dt.month.astype(str)
    return set(s.groupby(key.values).first())


def schedule_dates(dates: pd.DatetimeIndex, every: str) -> set[pd.Timestamp]:
    """Days new money arrives: the first trading day of each week, of every second week counted from the first week
    of the window, or of each month."""
    if every == "every_2_weeks":
        s = pd.Series(dates, index=dates)
        monday = s.iloc[0].normalize() - pd.Timedelta(days=s.iloc[0].weekday())  # the Monday of the window's first week
        week = (s - monday).dt.days // 7
        firsts = s.groupby(week.values).first()
        return {d for w, d in firsts.items() if w % 2 == 0}
    return rebalance_dates(dates, "monthly" if every == "monthly" else "weekly")

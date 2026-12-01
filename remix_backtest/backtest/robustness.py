"""Robustness report pieces.

The check here is a single split: simulate the same rules on the second half of
the period alone, with the graph outputs already computed, and report its return
and drawdown. It is NOT out-of-sample evidence: whoever wrote the
rules could see the whole period, so it only says whether the two halves agree.
The field names (walk_forward, oos_return, oos_max_drawdown) are kept because
stored receipts use them. Parameter sensitivity is a TODO (needs re-evaluation per perturbed
param; cheap thanks to the node cache).
"""
from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from remix_backtest.backtest.metrics import max_drawdown


def walk_forward(sim_dates: pd.DatetimeIndex, simulate: Callable[[pd.DatetimeIndex], pd.Series]) -> list[dict[str, Any]]:
    """`simulate` returns a growth curve for the dates it is given: equity for strategies without new money, the
    time-weighted index for recurring purchases, so the second-half figures never count deposits."""
    if len(sim_dates) < 40:
        return []
    mid = len(sim_dates) // 2
    oos = sim_dates[mid:]
    eq = simulate(oos)
    if eq.empty:
        return []
    return [{
        "train_end": str(sim_dates[mid - 1].date()),
        "oos_start": str(oos[0].date()),
        "oos_return": round(float(eq.iloc[-1] / eq.iloc[0] - 1.0), 6),
        "oos_max_drawdown": round(max_drawdown(eq), 6),
    }]

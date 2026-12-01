"""Performance metrics from an equity curve and a trade list."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MIN_ANNUAL_BARS = 63
"""About three months of daily bars. Below this, a yearly rate, the yearly ups and downs and the return for the risk are
not reported (null): stretching a few days to a year turns +1% into thousands of percent."""


def periods_per_year(index: pd.Index) -> int:
    """Bars in a year on this calendar: 252 for a stock-market calendar, 365 when the dates include weekends (a
    coin-only strategy trades every day)."""
    return 365 if any(d.weekday() >= 5 for d in index) else TRADING_DAYS


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    dd = equity / equity.cummax() - 1.0
    return float(dd.min())


def flow_series(index: pd.DatetimeIndex, flows: list[tuple[pd.Timestamp, float]] | None) -> pd.Series:
    """New money per day on `index` (0 on days without a deposit)."""
    f = pd.Series(0.0, index=index)
    for d, amt in flows or []:
        if d in f.index:
            f.loc[d] += float(amt)
    return f


def twr_index(equity: pd.Series, flows: list[tuple[pd.Timestamp, float]] | None = None) -> pd.Series:
    """Time-weighted growth of 1: each day's return is the change in value net of that day's new money,
    which arrives before the close it is valued at, so deposits never count as gain. Without flows it is equity / first."""
    if equity.empty:
        return equity
    if not flows:
        return equity / float(equity.iloc[0])
    f = flow_series(equity.index, flows)
    prev = equity.shift(1)
    r = ((equity - f) / prev - 1.0).fillna(0.0)
    r[prev <= 0] = 0.0
    return (1.0 + r).cumprod()


def summarize(equity: pd.Series, benchmark: pd.Series | None, trades: list[dict[str, Any]],
              open_positions: list[dict[str, Any]] | None = None, flows: list[tuple[pd.Timestamp, float]] | None = None,
              initial_cash: float | None = None) -> dict[str, Any]:
    """`win_rate` is the share of sells with positive P&L (each sell that closes all or part of a position is one outcome,
    so a rebalance that trims a holding counts), counting positions still open at the end of the window
    at their last-close mark (`open_positions`), so a losing holding cannot hide behind an all-winning list of closed
    trades. `n_open` and `unrealized_pnl` say how much of the record is still open.

    With `flows` (new money from execution.accumulate) every return, the drawdown, volatility and the return
    for the risk are time-weighted, so they compare with any other strategy, and the summary adds what was put in
    (`contributed`, starting cash included), what it is worth (`final_value`), `profit` and `profit_on_contributed`; the
    benchmark gets the same money on the same days (`benchmark_final_value`, `benchmark_profit`)."""
    opens = list(open_positions or [])
    if flows:
        out = summarize(twr_index(equity, flows) * float(initial_cash or equity.iloc[0]),
                        None if benchmark is None else twr_index(benchmark, flows) * float(initial_cash or benchmark.iloc[0]),
                        trades, open_positions)
        contributed = float(initial_cash if initial_cash is not None else equity.iloc[0]) + sum(float(a) for _, a in flows if _ in equity.index)
        final = float(equity.iloc[-1]) if len(equity) else contributed
        out.update({"contributed": round(contributed, 2), "final_value": round(final, 2), "profit": round(final - contributed, 2),
                    "profit_on_contributed": round((final - contributed) / contributed, 6) if contributed > 0 else None})
        if benchmark is not None and not benchmark.empty:
            bfinal = float(benchmark.iloc[-1])
            out.update({"benchmark_final_value": round(bfinal, 2), "benchmark_profit": round(bfinal - contributed, 2)})
        return out
    n = len(equity)
    if n < 2:
        return {
            "total_return": 0.0, "cagr": None, "max_drawdown": 0.0, "sharpe": None, "volatility": None,
            "n_trades": len(trades), "trades_per_month": 0.0, "win_rate": None, "n_open": len(opens),
            "unrealized_pnl": round(sum(float(o["pnl"]) for o in opens), 2), "benchmark_total_return": None,
        }
    total = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    ppy = periods_per_year(equity.index)
    rets = equity.pct_change().dropna()
    cagr: float | None = None
    vol: float | None = None
    sharpe: float | None = None
    if n - 1 >= MIN_ANNUAL_BARS:
        years = (n - 1) / ppy
        cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if total > -1 else -1.0
        vol = float(rets.std(ddof=0) * np.sqrt(ppy))
        sharpe = float(rets.mean() / rets.std(ddof=0) * np.sqrt(ppy)) if rets.std(ddof=0) > 0 else 0.0
    closes = [t for t in trades if t["side"] == "sell" and t.get("pnl") is not None]
    outcomes = [t["pnl"] > 0 for t in closes] + [float(o["pnl"]) > 0 for o in opens]
    win_rate = float(np.mean(outcomes)) if outcomes else None
    months = max((n - 1) / (ppy / 12.0), 1e-9)
    return {
        "total_return": round(total, 6),
        "cagr": None if cagr is None else round(cagr, 6),
        "max_drawdown": round(max_drawdown(equity), 6),
        "sharpe": None if sharpe is None else round(sharpe, 4),
        "volatility": None if vol is None else round(vol, 6),
        "n_trades": len(trades),
        "trades_per_month": round(len(trades) / months, 3),
        "win_rate": None if win_rate is None else round(win_rate, 4),
        "n_open": len(opens),
        "unrealized_pnl": round(sum(float(o["pnl"]) for o in opens), 2),
        "benchmark_total_return": None if benchmark is None or benchmark.empty else round(float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0), 6),
    }

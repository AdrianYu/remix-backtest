"""Reference curves: buy-and-hold of one instrument over a backtest's window, scaled to its starting cash, stored as a
receipt (`rs_`) so an interface can draw it beside a session's backtests and cite it.

A reference curve is a measurement, not a strategy: no fills, no fees, the close of each bar the provider serves."""
from __future__ import annotations

from typing import Any

from remix_backtest.backtest.metrics import max_drawdown
from remix_backtest.backtest.receipts import RECEIPTS, ReceiptStore
from remix_backtest.data.provider import DataProvider


def resolve_reference(provider: DataProvider, query: str) -> dict[str, Any]:
    """The ticker the provider serves for `query` plus a display label. A prefixed ticker is taken as is; a bare
    symbol goes through the provider's lookup so an index or pair resolves to the right class."""
    q = query.strip()
    if not q:
        raise ValueError("empty ticker")
    matches: list[dict[str, Any]] = []
    if hasattr(provider, "lookup"):
        try:
            matches = list(provider.lookup(q))
        except Exception:  # noqa: BLE001 - a lookup outage falls back to the query as typed
            matches = []
    if matches:
        m = matches[0]
        name = str(m.get("name") or "").strip()
        ticker = str(m["ticker"])
        symbol = str(m.get("symbol") or ticker.split(":")[-1])
        return {"ticker": ticker, "label": f"{symbol} · {name}" if name and name.upper() != symbol.upper() else symbol, "class": m.get("class")}
    return {"ticker": q, "label": q.split(":")[-1], "class": q.split(":")[0] if ":" in q else None}


def reference_curve(provider: DataProvider, ticker: str, start: str, end: str, initial_cash: float = 10_000.0, *,
                    label: str | None = None, receipts: ReceiptStore = RECEIPTS) -> dict[str, Any]:
    bars = provider.get_bars([ticker], start, end)
    close = bars.close[ticker].dropna()
    if close.empty:
        raise ValueError(f"no bars for '{ticker}' between {start} and {end}")
    equity = (close / float(close.iloc[0])) * float(initial_cash)
    receipt = {
        "receipt_id": receipts.new_id("rs"),
        "kind": "reference",
        "ticker": ticker,
        "label": label or ticker.split(":")[-1],
        "params": {"start": start, "end": end, "initial_cash": float(initial_cash)},
        "summary": {
            "total_return": round(float(equity.iloc[-1] / equity.iloc[0] - 1.0), 6),
            "max_drawdown": round(max_drawdown(equity), 6),
            "bars": int(len(equity)),
            "first_date": str(close.index[0].date()),
            "last_date": str(close.index[-1].date()),
        },
        "equity": [{"date": str(d.date()), "equity": round(float(v), 2)} for d, v in equity.items()],
    }
    receipts.put(receipt)
    return receipt

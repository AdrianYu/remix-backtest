"""What depends on a strategy's bar size and on the market its tickers trade on (decisions 90 and 93)."""
from __future__ import annotations

from typing import Any

from remix_backtest.data.intraday import market_of
from remix_backtest.operators import REGISTRY
from remix_backtest.schema import Node, Strategy


def strategy_tickers(s: Strategy) -> list[str]:
    out: list[str] = []
    for n in s.nodes:
        if n.op == "universe.static":
            tks = n.params.get("tickers") or []
            out.extend([tks] if isinstance(tks, str) else [t for t in tks if isinstance(t, str)])
    return list(dict.fromkeys(out))


def strategy_market(s: Strategy) -> str:
    """"stocks" or "coins" for a 5-minute strategy (data/intraday.market_of); "stocks" when that cannot be told."""
    try:
        return market_of(strategy_tickers(s))
    except ValueError:
        return "stocks"


def intraday_params(s: Strategy, node: Node) -> dict[str, Any]:
    """An execution.intraday node's parameters as the simulator and the description read them. Stocks have a close, so
    they are always out by `flat_by` (16:00 unless set earlier) and by default stop buying at 15:30. Coins have none:
    unless the node says otherwise there is no time by which everything is sold and no time after which nothing is
    bought, and a position is held, across days, until one of its exits. Adds `_market` and `_clock` (the name of
    the clock its times are on)."""
    p = REGISTRY.get(node.op).resolve_params(node.params)
    market = strategy_market(s)
    if market == "coins":
        for key in ("flat_by", "no_entries_after"):
            if node.params.get(key) is None:
                p[key] = None
    p["_market"] = market
    p["_clock"] = "UTC" if market == "coins" else "New York time"
    return p

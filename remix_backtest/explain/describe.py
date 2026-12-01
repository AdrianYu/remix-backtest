"""Deterministic plain-language description of a strategy graph.

Walks nodes in topological order and joins each operator's `describe`
template. No model involved: this is the v1 explainer and the Guardian-safe
baseline (describes, never endorses). A model may later rewrite it for flow,
but the facts come from here.
"""
from __future__ import annotations

from remix_backtest.graph.bars import intraday_params, strategy_market
from remix_backtest.graph.compile import topological_order
from remix_backtest.operators import REGISTRY
from remix_backtest.schema import Strategy


def describe(s: Strategy) -> str:
    nodes = s.node_map()
    coins = s.bar == "5m" and strategy_market(s) == "coins"
    parts: list[str] = []
    for nid in topological_order(s):
        n = nodes[nid]
        spec = REGISTRY.get(n.op)
        if spec.describe is None:
            continue
        try:
            params = intraday_params(s, n) if n.op == "execution.intraday" else spec.resolve_params(n.params)
        except ValueError:
            params = dict(n.params)
        text = spec.describe(params)
        if text and s.bar == "5m" and (spec.category in ("transform", "signal", "portfolio") or n.op in ("source.prices", "source.volume")):
            text = _in_bars(text)  # these operators count rows: in a 5-minute strategy a row is a bar, not a day
        if text and coins:
            text = text.replace("New York time", "UTC")
        if text:
            parts.append(text)
    if not parts:
        return f"{s.name} has no describable steps."
    body = parts[0]
    if len(parts) > 2:
        body += ", " + ", ".join(parts[1:-1])
    if len(parts) > 1:
        body += ", and " + parts[-1]
    lineage = ""
    if s.lineage.parent_id:
        lineage = f" It is a remix of {s.lineage.parent_id}."
    if coins:
        body = "works on 5-minute bars around the clock (coins trade every hour of every day; times are UTC and a day runs from midnight to midnight UTC): it " + body
    elif s.bar == "5m":
        body = "works on 5-minute bars during the trading day (09:30 to 16:00 New York time): it " + body
    return f"{s.name} {body}.{lineage} Past performance does not guarantee future results."


_BAR_WORDS = [(r"\bdaily\b", "5-minute"), (r"\btrading days\b", "bars"), (r"\bdays\b", "bars"), (r"\bday\(s\)", "bar(s)"), (r"\bday\b", "bar"),
              (r"\btoday\b", "this bar"), (r"\bToday\b", "This bar"), (r"\byesterday\b", "the bar before")]


def _in_bars(text: str) -> str:
    import re

    for pattern, word in _BAR_WORDS:
        text = re.sub(pattern, word, text)
    return text

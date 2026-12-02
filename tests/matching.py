"""Made-up cases for comparing two simulators, and the comparison itself.

`daily_case(seed)` and `intraday_case(seed)` each build one strategy, one data source and one period from a seed:
every execution style, every parameter, price histories with holes in them, cash dividends. The same seed always
gives the same case. `difference(a, b)` names the first place two records disagree, or returns None.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.backtest import BacktestParams
from remix_backtest.data.provider import Bars
from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.schema import Strategy
from remix_backtest.testing import CASES, Steady

FIELDS = ("open", "high", "low", "close", "volume")
POOL = ["XLK", "XLE", "XLU", "XLV", "XLF", "XLB", "XLI", "XLP"]


def _unit(*parts: Any) -> float:
    """A fixed number in [0, 1) for a tuple of values: the same on every machine and in every run."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16 ** 12


class Patchy(Steady):
    """Steady's daily bars with holes in them, as real histories have, and cash dividends.

    `gaps`: the share of (ticker, day) bars that are missing altogether. `half`: the share that have an open but no
    close, or a close but no open. A hole is fixed by the ticker and the day, so every fetch sees the same ones."""

    def __init__(self, seed: int, gaps: float = 0.0, half: float = 0.0, dividends: bool = False, spare: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.seed, self.gaps, self.half, self.pays, self.spare = seed, gaps, half, dividends, set(spare)

    def get_bars(self, tickers, start, end):
        b = super().get_bars(tickers, start, end)
        if not (self.gaps or self.half):
            return b
        frames = {f: getattr(b, f).copy() for f in FIELDS}
        for t in b.close.columns:
            if t in self.spare:
                continue
            u = np.array([_unit(self.seed, t, d.date()) for d in b.dates])
            whole = u < self.gaps
            no_close = (u >= self.gaps) & (u < self.gaps + self.half / 2)
            no_open = (u >= self.gaps + self.half / 2) & (u < self.gaps + self.half)
            for f in FIELDS:
                frames[f].loc[whole, t] = np.nan
            frames["close"].loc[no_close, t] = np.nan
            frames["open"].loc[no_open, t] = np.nan
        return Bars(**frames)

    def get_dividends(self, tickers, start, end):
        if not self.pays:
            return {}
        out = {}
        for t in tickers:
            if _unit(self.seed, t, "pays") < 0.6:
                # every 45 calendar days, so some fall on weekends and are paid on the next trading day
                days = pd.date_range("2023-01-07", end, freq="45D")
                days = days[days >= pd.Timestamp(start)]
                out[t] = pd.DataFrame({"date": days, "amount": [round(0.1 + _unit(self.seed, t, d.date(), "amt"), 4) for d in days]})
        return out


class PatchyBars(SyntheticProvider):
    """The synthetic five-minute bars with holes: a missing bar, or one with an open and no close."""

    def __init__(self, seed: int, gaps: float = 0.0, half: float = 0.0) -> None:
        super().__init__()
        self.seed, self.gaps, self.half = seed, gaps, half

    def get_intraday_bars(self, tickers, start, end):
        b = super().get_intraday_bars(tickers, start, end)
        if not (self.gaps or self.half):
            return b
        frames = {f: getattr(b, f).copy() for f in FIELDS}
        for t in b.close.columns:
            rng = np.random.default_rng(int(_unit(self.seed, t, "5m") * 2 ** 32))
            # one draw per bar of a fixed long calendar would be slow; a draw per bar of this fetch is fixed by its
            # first bar's time, and a case always fetches the same range
            u = rng.random(len(b.dates))
            whole = u < self.gaps
            no_close = (u >= self.gaps) & (u < self.gaps + self.half)
            for f in FIELDS:
                frames[f].loc[whole, t] = np.nan
            frames["close"].loc[no_close, t] = np.nan
        return Bars(**frames)


@dataclass
class Case:
    name: str
    strategy: Strategy
    provider: Any
    params: BacktestParams

    def __str__(self) -> str:
        return self.name

    @property
    def holes(self) -> str:
        """What is missing from this case's prices: "none"; "whole" (some bars are missing altogether); or "half" (some
        bars have an open and no close, or the other way round)."""
        if getattr(self.provider, "half", 0.0):
            return "half"
        return "whole" if getattr(self.provider, "gaps", 0.0) else "none"

    @property
    def sells_before_buying(self) -> bool:
        """Recurring purchases at the next open with a sell signal: the one style whose budget adds up several sales."""
        x = self.strategy.node_map()["x"]
        return x.op == "execution.accumulate" and x.params.get("fill") == "next_open" and "weak" in self.strategy.node_map()


def _pick(rng, choices):
    return choices[int(rng.integers(len(choices)))]


def _maybe(rng, value, p=0.5):
    return value if rng.random() < p else None


def _fill(rng) -> dict[str, Any]:
    return {"fill": _pick(rng, ["same_close", "next_open"]), "slippage_bps": _pick(rng, [0, 5, 5, 25, 150]), "fractional": bool(rng.random() < 0.7)}


def _strategy(nodes, edges, bar=None) -> Strategy:
    doc = {"id": "s", "name": "s", "version": 1, "author": "demo", "lineage": {}, "description": "t", "nodes": nodes, "edges": edges}
    if bar:
        doc["bar"] = bar
    return Strategy.model_validate(doc)


def daily_case(seed: int) -> Case:
    """One daily strategy, source and period. Every eleventh seed is the copy of an investor's filings."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-02") + pd.Timedelta(days=int(rng.integers(0, 420)))
    end = start + pd.Timedelta(days=int(rng.integers(45, 330)))
    cash = _pick(rng, [1_000.0, 10_000.0, 10_000.0, 123_456.78])
    gaps = _pick(rng, [0.0, 0.0, 0.01, 0.04])
    provider = Patchy(seed, gaps=gaps, half=_pick(rng, [0.0, 0.0, 0.01]) if gaps else 0.0, dividends=bool(rng.random() < 0.5), spare=("SPY",) if rng.random() < 0.7 else ())
    if seed % 11 == 10:
        s = CASES["a copy of an investor's filings"]
        return Case(f"{seed}: copy of filings", s, Steady(), BacktestParams(str(start.date()), str(end.date()), cash, "SPY"))
    tickers = [str(t) for t in rng.choice(POOL, size=int(rng.integers(2, 7)), replace=False)]
    window = int(rng.integers(2, 9))
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
             {"id": "c", "op": "source.prices", "params": {"field": "close"}},
             {"id": "m", "op": "transform.pct_change", "params": {"window": window}}]
    edges = [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "m", "input": "x"}]
    style = _pick(rng, ["entry_exit", "entry_exit", "rebalance", "accumulate"])
    if style == "entry_exit":
        x = {"max_positions": int(rng.integers(1, 6)), "gross": _pick(rng, [1.0, 1.0, 0.5, 0.8]),
             "sizing": _pick(rng, ["equal_slice", "equal_slice", "fixed_cash", "initial_slice"]), **_fill(rng)}
        for key, lo, hi in (("take_profit", 0.01, 0.08), ("stop_loss", 0.01, 0.08), ("trailing_stop", 0.01, 0.08)):
            if rng.random() < 0.4:
                x[key] = round(float(rng.uniform(lo, hi)), 4) * (-1 if key != "trailing_stop" and rng.random() < 0.3 else 1)
        if rng.random() < 0.4:
            x["max_hold_days"] = int(rng.integers(1, 12))
        if x["sizing"] == "fixed_cash" and rng.random() < 0.7:
            x["cash_per_trade"] = float(_pick(rng, [250.0, 1_500.0, 40_000.0]))
        kind = rng.random()
        if kind < 0.2:
            x["exit_same_close"] = True
            x["fill"] = "next_open" if rng.random() < 0.9 else x["fill"]
        elif kind < 0.4:
            x["exit_next_open"] = True
        if rng.random() < 0.3:
            x[_pick(rng, ["gap_below", "gap_above"])] = round(float(rng.uniform(0.0005, 0.01)), 4)
            x["fill"] = "next_open" if rng.random() < 0.9 else x["fill"]
        nodes += [{"id": "dip", "op": "signal.less_than", "params": {"threshold": -round(float(rng.uniform(0.002, 0.03)), 4)}},
                  {"id": "x", "op": "execution.entry_exit", "params": x}]
        edges += [{"source": "m", "target": "dip", "input": "x"}, {"source": "dip", "target": "x", "input": "entry"}]
        if rng.random() < 0.6:
            nodes.append({"id": "up", "op": "signal.greater_than", "params": {"threshold": round(float(rng.uniform(0.0, 0.03)), 4)}})
            edges += [{"source": "m", "target": "up", "input": "x"}, {"source": "up", "target": "x", "input": "exit"}]
    else:
        nodes += [{"id": "top", "op": "portfolio.top_n", "params": {"n": int(rng.integers(1, len(tickers) + 1))}},
                  {"id": "w", "op": "portfolio.equal_weight", "params": {"gross": _pick(rng, [1.0, 1.0, 0.6])}}]
        edges += [{"source": "m", "target": "top", "input": "score"}, {"source": "top", "target": "w", "input": "selected"}]
        last = "w"
        if rng.random() < 0.3:
            nodes.append({"id": "cap", "op": "portfolio.cap_weight", "params": {"max_weight": _pick(rng, [0.25, 0.4])}})
            edges.append({"source": last, "target": "cap", "input": "weights"})
            last = "cap"
        if rng.random() < 0.3:
            nodes.append({"id": "park", "op": "portfolio.park_cash", "params": {"ticker": "BIL"}})
            edges.append({"source": last, "target": "park", "input": "weights"})
            last = "park"
        if style == "rebalance":
            x = {"rebalance": _pick(rng, ["daily", "weekly", "monthly", "on_change"]), **_fill(rng)}
            nodes.append({"id": "x", "op": "execution.rebalance", "params": x})
        else:
            x = {"amount": float(_pick(rng, [50.0, 250.0, 1_000.0])), "every": _pick(rng, ["weekly", "every_2_weeks", "monthly"]),
                 "max_scale": float(_pick(rng, [3.0, 1.5])), **_fill(rng)}
            nodes.append({"id": "x", "op": "execution.accumulate", "params": x})
            if rng.random() < 0.5:
                nodes.append({"id": "weak", "op": "signal.less_than", "params": {"threshold": -round(float(rng.uniform(0.005, 0.04)), 4)}})
                edges += [{"source": "m", "target": "weak", "input": "x"}, {"source": "weak", "target": "x", "input": "sell"}]
            if rng.random() < 0.4:
                nodes += [{"id": "avg", "op": "transform.mean_across", "params": {}},
                          {"id": "dial", "op": "transform.tiers", "params": {"low": -0.01, "high": 0.01, "below": 2.0, "middle": 1.0, "above": 0.0}}]
                edges += [{"source": "m", "target": "avg", "input": "x"}, {"source": "avg", "target": "dial", "input": "x"}, {"source": "dial", "target": "x", "input": "scale"}]
        edges.append({"source": last, "target": "x", "input": "weights"})
    benchmark = _pick(rng, ["SPY", "SPY", tickers[0], None])
    return Case(f"{seed}: {style} {x}", _strategy(nodes, edges), provider, BacktestParams(str(start.date()), str(end.date()), cash, benchmark))


def intraday_nodes(seed: int) -> tuple[Strategy, bool]:
    """A five-minute strategy and whether it trades coins."""
    rng = np.random.default_rng(seed)
    coins = bool(rng.random() < 0.35)
    tickers = ["crypto:BTC", "crypto:ETH"][:int(rng.integers(1, 3))] if coins else [str(t) for t in rng.choice(["SPY", "QQQ", "IWM"], size=int(rng.integers(1, 4)), replace=False)]
    x: dict[str, Any] = {"max_positions": int(rng.integers(1, len(tickers) + 1)), "entries_per_day": int(rng.integers(1, 5)),
                         "gross": _pick(rng, [1.0, 1.0, 0.5]), "sizing": _pick(rng, ["equal_slice", "equal_slice", "fixed_cash", "initial_slice"]),
                         "slippage_bps": _pick(rng, [0, 5, 5, 25]), "fractional": bool(rng.random() < 0.7)}
    for key, lo, hi in (("take_profit", 0.001, 0.01), ("stop_loss", 0.001, 0.01), ("trailing_stop", 0.001, 0.01)):
        if rng.random() < 0.45:
            x[key] = round(float(rng.uniform(lo, hi)), 5)
    if rng.random() < 0.4:
        x["max_hold_bars"] = int(rng.integers(1, 40))
    if x["sizing"] == "fixed_cash" and rng.random() < 0.7:
        x["cash_per_trade"] = float(_pick(rng, [500.0, 3_000.0]))
    if coins:
        if rng.random() < 0.3:
            x["flat_by"] = _pick(rng, ["20:00", "12:00"])
        if rng.random() < 0.3:
            x["no_entries_after"] = "18:00"
    else:
        x["flat_by"] = _pick(rng, ["16:00", "16:00", "15:00", "12:30"])
        x["no_entries_after"] = _pick(rng, ["15:30", "14:00", "12:00"])
        if rng.random() < 0.3:
            x["no_entries_before"] = "10:00"
    nodes = [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}},
             {"id": "c", "op": "source.prices", "params": {"field": "close"}},
             {"id": "z", "op": "transform.zscore", "params": {"window": int(rng.integers(6, 30))}},
             {"id": "low", "op": "signal.less_than", "params": {"threshold": -round(float(rng.uniform(0.8, 2.2)), 3)}},
             {"id": "x", "op": "execution.intraday", "params": x}]
    edges = [{"source": "u", "target": "c", "input": "universe"}, {"source": "c", "target": "z", "input": "x"},
             {"source": "z", "target": "low", "input": "x"}, {"source": "low", "target": "x", "input": "entry"}]
    if rng.random() < 0.6:
        nodes.append({"id": "back", "op": "signal.greater_than", "params": {"threshold": round(float(rng.uniform(-0.5, 1.0)), 3)}})
        edges += [{"source": "z", "target": "back", "input": "x"}, {"source": "back", "target": "x", "input": "exit"}]
    return _strategy(nodes, edges, bar="5m"), coins


def intraday_case(seed: int) -> Case:
    rng = np.random.default_rng(seed + 10_000)
    s, coins = intraday_nodes(seed)
    start = pd.Timestamp("2026-03-02") + pd.Timedelta(days=int(rng.integers(0, 60)))
    end = start + pd.Timedelta(days=int(rng.integers(4, 12)))
    gaps = _pick(rng, [0.0, 0.0, 0.01, 0.05])
    provider = PatchyBars(seed, gaps=gaps, half=_pick(rng, [0.0, 0.01]) if gaps else 0.0)
    cash = _pick(rng, [2_000.0, 10_000.0, 50_000.0])
    return Case(f"{seed}: 5m {'coins' if coins else 'stocks'} {s.node_map()['x'].params}", s, provider,
                BacktestParams(str(start.date()), str(end.date()), cash, _pick(rng, ["SPY", None])))


# ---------------------------------------------------------------- comparing


def _plain(x: Any) -> Any:
    """A record as plain JSON values, so two can be compared key by key: timestamps as text, numpy numbers as Python's."""
    return json.loads(json.dumps(x, default=str))


def difference(a: Any, b: Any, path: str = "") -> str | None:
    """Where `a` and `b` first differ, as a path and the two values; None when they are the same to the last digit.
    Two missing numbers (NaN) count as the same."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ: only in the first {sorted(set(a) - set(b))}, only in the second {sorted(set(b) - set(a))}"
        for k in sorted(a):
            d = difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} items against {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return None
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool)):
        return f"{path}: {a!r} ({type(a).__name__}) against {b!r} ({type(b).__name__})"
    return None if a == b else f"{path}: {a!r} against {b!r}"


ADDED = ("receipt_version", "engine", "instruments", "costs")
"""Keys the engine's receipt has that the frozen simulators' never had. Everything else must be identical."""


def comparable(receipt: dict[str, Any]) -> dict[str, Any]:
    """A receipt without what is allowed to differ between two runs of the same case: its id, the keys added since
    the simulators were frozen, and the order of tickers whose contributions are exactly equal."""
    r = _plain({k: v for k, v in receipt.items() if k != "receipt_id" and k not in ADDED})
    if isinstance(r.get("attribution"), list):
        r["attribution"] = sorted(r["attribution"], key=lambda a: (-a["total"], a["ticker"]))
    return r


def same_record(new: dict[str, Any], old: dict[str, Any]) -> str | None:
    return difference(comparable(new), comparable(old))


TRADING = ("params", "summary", "equity", "cash_flows", "dividends", "trades", "pending_orders", "warnings", "robustness")
"""The parts of a record that say what was traded and what the account was worth."""


def same_trading(new: dict[str, Any], old: dict[str, Any]) -> str | None:
    """`same_record` on the trades and the account's value alone, leaving out the three views of a holding with no price
    (each ticker's contribution, the attribution, the open positions), which the frozen simulators got wrong."""
    def part(record: dict[str, Any]) -> dict[str, Any]:
        r = comparable(record)
        out = {k: r[k] for k in TRADING}
        # two summary figures are read off the open positions, and so off the price a holding without one is marked at
        out["summary"] = {k: v for k, v in out["summary"].items() if k not in ("unrealized_pnl", "win_rate")}
        return out

    return difference(part(new), part(old))


def no_money(record: dict[str, Any]) -> bool:
    """Did the frozen simulators make a trade of no money here (a value that rounds to $0.00)? The engine does not."""
    return any(t["value"] < 0.005 for t in record["trades"])


CARRY_ADDED = ("dividends_status",)
"""Keys a carried record's step has that the frozen simulators' never had."""


def exact(x: Any) -> Any:
    """Any result (a carried record's days, a saved account) as plain values with every digit kept, without the keys
    added since the simulators were frozen."""
    if not isinstance(x, dict):
        return _plain(x)
    out = _plain({k: v for k, v in x.items() if k not in CARRY_ADDED})
    state = out.get("state")
    if isinstance(state, dict) and isinstance(state.get("last_px"), dict):
        # the engine forgets the price remembered for a holding once it is sold; the frozen simulators kept it for ever
        held = {h["ticker"] for h in state.get("positions") or []}
        state["last_px"] = {k: v for k, v in state["last_px"].items() if k in held}
    return out

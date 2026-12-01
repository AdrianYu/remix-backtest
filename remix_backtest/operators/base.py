"""Operator registry and specs.

An operator is a pure function of its typed inputs and its params, evaluated
over the whole date range at once (vectorized). Public operators must be
causal by construction: only backward-looking pandas ops (rolling, shift,
pct_change, cumulative). User operators are checked separately (see
user_code.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from remix_backtest.schema import DataType


@dataclass
class ParamSpec:
    type: str  # int | float | bool | string | enum | list[string] | code | mapping
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: list[str] | None = None
    doc: str = ""
    required: bool = False  # when False, a missing value resolves to `default` (which may be None)

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type, "default": self.default}
        if self.min is not None:
            d["min"] = self.min
        if self.max is not None:
            d["max"] = self.max
        if self.choices is not None:
            d["choices"] = self.choices
        if self.doc:
            d["doc"] = self.doc
        return d


@dataclass
class EvalContext:
    """What an operator may see: the price bars of the window, and, through the provider, the other data sets
    (macro series, events, fundamentals), fetched on first use for the same window and memoised per run."""

    bars: dict[str, pd.DataFrame]  # field -> frame (dates x tickers): open, high, low, close, volume
    dates: pd.DatetimeIndex
    provider: Any = None
    start: str | None = None
    end: str | None = None
    tickers: list[str] | None = None  # what the strategy's universes name; a source with no universe wired in reads these, never the benchmark
    bar: str = "1d"  # the size of the bars in `bars`: "1d", or "5m" for a strategy that trades during the day
    market: str = "stocks"  # for 5-minute bars: "stocks" (a session a day, New York time) or "coins" (around the clock, UTC)
    _memo: dict[str, Any] = field(default_factory=dict)

    def daily(self) -> dict[str, pd.DataFrame]:
        """In a 5-minute strategy: each day's open, high, low, close and volume, read off the 5-minute bars."""
        if "daily" not in self._memo:
            from remix_backtest.data.intraday import daily_from_intraday

            self._memo["daily"] = daily_from_intraday(self.bars)
        return self._memo["daily"]

    def field(self, name: str) -> pd.DataFrame:
        if name not in self.bars:
            raise KeyError(f"unknown price field '{name}'")
        return self.bars[name]

    def _window(self) -> tuple[str, str]:
        start = self.start or self.dates[0].strftime("%Y-%m-%d")
        end = self.end or self.dates[-1].strftime("%Y-%m-%d")
        return start, end

    def _need_provider(self, what: str) -> Any:
        if self.provider is None:
            raise ValueError(f"{what} needs a data provider; this evaluation has none")
        return self.provider

    def macro(self, indicator: str) -> pd.DataFrame:
        key = f"macro:{indicator}"
        if key not in self._memo:
            start, end = self._window()
            self._memo[key] = self._need_provider("source.macro").get_macro(indicator, start, end)
        return self._memo[key]

    def events(self, kind: str, tickers: list[str]) -> dict[str, pd.DataFrame]:
        key = f"events:{kind}:{','.join(sorted(tickers))}"
        if key not in self._memo:
            start, end = self._window()
            self._memo[key] = self._need_provider("source.event_window").get_events(kind, list(tickers), start, end)
        return self._memo[key]

    def expert_holdings(self, cik: str) -> list[dict[str, Any]]:
        """An investor's reported portfolios over the window (remix_backtest.data.sec13f.Sec13F.history), memoised per run."""
        key = f"expert:{cik}"
        if key not in self._memo:
            start, end = self._window()
            self._memo[key] = self._need_provider("source.expert_holdings").expert_holdings(cik, start, end)
        return self._memo[key]

    def fundamentals(self, field_name: str, tickers: list[str]) -> dict[str, pd.DataFrame]:
        key = f"fundamentals:{field_name}:{','.join(sorted(tickers))}"
        if key not in self._memo:
            start, end = self._window()
            self._memo[key] = self._need_provider("source.fundamental").get_fundamentals(field_name, list(tickers), start, end)
        return self._memo[key]


RunFn = Callable[[dict[str, Any], dict[str, Any], EvalContext], Any]
DescribeFn = Callable[[dict[str, Any]], str]


@dataclass
class OperatorSpec:
    name: str
    category: str
    title: str
    doc: str
    inputs: dict[str, DataType]
    output: DataType
    params: dict[str, ParamSpec] = field(default_factory=dict)
    run: RunFn | None = None
    describe: DescribeFn | None = None
    public: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "title": self.title,
            "doc": self.doc,
            "inputs": {k: v.value for k, v in self.inputs.items()},
            "output": self.output.value,
            "params": {k: v.to_json() for k, v in self.params.items()},
            "public": self.public,
        }

    def resolve_params(self, given: dict[str, Any]) -> dict[str, Any]:
        """Fill defaults and range-check. Raises ValueError on bad params."""
        out: dict[str, Any] = {}
        for key, spec in self.params.items():
            if key not in given and spec.required:
                raise ValueError(f"missing required param '{key}'")
            val = given.get(key, spec.default)
            if val is None and spec.default is not None:
                val = spec.default  # an explicit null means "use the default"
            val = _check_type(key, spec, val)
            if spec.type in ("int", "float") and val is not None:
                if spec.min is not None and val < spec.min:
                    raise ValueError(f"param '{key}'={val} below min {spec.min}")
                if spec.max is not None and val > spec.max:
                    raise ValueError(f"param '{key}'={val} above max {spec.max}")
            if spec.type == "enum" and spec.choices and val not in spec.choices:
                raise ValueError(f"param '{key}'={val!r} not in {spec.choices}")
            out[key] = val
        unknown = set(given) - set(self.params)
        if unknown:
            raise ValueError(f"unknown params {sorted(unknown)}")
        return out


def _check_type(key: str, spec: ParamSpec, val: Any) -> Any:
    """The value in the declared type, or a ValueError a person can act on. A whole number given as 20.0 is an int."""
    if val is None:
        return None
    t = spec.type
    if t in ("int", "float"):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"param '{key}' must be a number, got {val!r}")
        if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
            raise ValueError(f"param '{key}' must be a finite number")
        if t == "int":
            if float(val) != int(val):
                raise ValueError(f"param '{key}' must be a whole number, got {val!r}")
            return int(val)
        return val
    if t == "bool" and not isinstance(val, bool):
        raise ValueError(f"param '{key}' must be true or false, got {val!r}")
    if t in ("string", "code") and not isinstance(val, str):
        raise ValueError(f"param '{key}' must be text, got {val!r}")
    if t == "list[string]":
        if isinstance(val, str) or not isinstance(val, (list, tuple)) or not all(isinstance(x, str) for x in val):
            raise ValueError(f"param '{key}' must be a list of names, e.g. [\"AAPL\", \"MSFT\"], got {val!r}")
    return val


class Registry:
    def __init__(self) -> None:
        self._ops: dict[str, OperatorSpec] = {}
        self.version = 0  # bumps on every change; caches of the catalog key on it

    def register(self, spec: OperatorSpec) -> OperatorSpec:
        if spec.name in self._ops:
            raise ValueError(f"operator '{spec.name}' already registered")
        self._ops[spec.name] = spec
        self.version += 1
        return spec

    def get(self, name: str) -> OperatorSpec:
        if name not in self._ops:
            raise KeyError(f"unknown operator '{name}'")
        return self._ops[name]

    def has(self, name: str) -> bool:
        return name in self._ops

    def unregister(self, name: str) -> None:
        if self._ops.pop(name, None) is not None:
            self.version += 1

    def all(self) -> list[OperatorSpec]:
        return sorted(self._ops.values(), key=lambda s: (s.category, s.name))

    def to_json(self) -> dict[str, Any]:
        return {"operators": [s.to_json() for s in self.all()]}


REGISTRY = Registry()


def operator(
    name: str,
    *,
    category: str,
    title: str,
    doc: str,
    inputs: dict[str, DataType],
    output: DataType,
    params: dict[str, ParamSpec] | None = None,
    describe: DescribeFn | None = None,
    public: bool = True,
) -> Callable[[RunFn], OperatorSpec]:
    """Decorator: register a run function as an operator."""

    def deco(fn: RunFn) -> OperatorSpec:
        spec = OperatorSpec(
            name=name,
            category=category,
            title=title,
            doc=doc,
            inputs=inputs,
            output=output,
            params=params or {},
            run=fn,
            describe=describe,
            public=public,
        )
        return REGISTRY.register(spec)

    return deco

"""Graph validation: ids, operators, ports, types, acyclicity, one execution node."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from typing import Callable

from remix_backtest.operators import REGISTRY
from remix_backtest.operators.execution import OPTIONAL_INPUTS
from remix_backtest.schema import DataType, Strategy

# Set by the app to the data provider's check (ticker -> problem). Lets a bad ticker fail at edit time, as a
# validation error on the universe node, instead of at backtest time.
TICKER_CHECKER: Callable[[list[str]], dict[str, str]] | None = None


@dataclass
class ValidationError:
    message: str
    node_id: str | None = None
    edge: dict[str, str] | None = None

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"message": self.message}
        if self.node_id is not None:
            d["node_id"] = self.node_id
        if self.edge is not None:
            d["edge"] = self.edge
        return d


def node_io(node_op: str, params: dict[str, Any]) -> tuple[dict[str, DataType], DataType]:
    """Resolve declared inputs/output for a node, honoring user.python overrides."""
    spec = REGISTRY.get(node_op)
    if node_op == "user.python":
        declared = params.get("inputs") or {}
        try:
            ins = {k: DataType(v) for k, v in declared.items()}
            out = DataType(params.get("output", "panel"))
        except ValueError as e:
            raise ValueError(f"bad type in user.python declaration: {e}") from e
        return ins, out
    return dict(spec.inputs), spec.output


# What a 5-minute strategy may be built from: prices, the session operators, daily figures as of the
# previous close, the transforms and signals (their windows then count bars), and the intraday execution rule.
BAR_5M_CATEGORIES = {"transform", "signal", "session"}
BAR_5M_OPS = {"universe.static", "source.prices", "source.volume", "source.daily", "portfolio.top_n", "execution.intraday"}
BAR_5M_ONLY = {"source.daily", "execution.intraday"}


def five_minute_only(spec: Any) -> bool:
    """An operator that exists only for 5-minute strategies: the session operators, source.daily, execution.intraday."""
    return spec.category == "session" or spec.name in BAR_5M_ONLY


def _bar_errors(s: Strategy) -> list[ValidationError]:
    """The rules that depend on the strategy's bar size."""
    from remix_backtest.data.intraday import MAX_TICKERS, market_of, parse_clock

    errors: list[ValidationError] = []
    five = s.bar == "5m"
    tickers: list[str] = []
    for n in s.nodes:
        if n.op == "universe.static":
            tks = n.params.get("tickers") or []
            tickers.extend([tks] if isinstance(tks, str) else [t for t in tks if isinstance(t, str)])
    tickers = list(dict.fromkeys(tickers))
    market = "stocks"
    if five:
        try:
            market = market_of(tickers)
        except ValueError as e:
            errors.append(ValidationError(str(e)))
    coins = market == "coins"
    for n in s.nodes:
        if not REGISTRY.has(n.op):
            continue
        spec = REGISTRY.get(n.op)
        only_5m = five_minute_only(spec)
        if not five and only_5m:
            errors.append(ValidationError(f"'{n.op}' works only in a 5-minute strategy: set the strategy's bar to 5m, or use the daily operators", node_id=n.id))
        if five and not (spec.category in BAR_5M_CATEGORIES or n.op in BAR_5M_OPS):
            hint = ("use execution.intraday, which buys and sells during the day and is always out by the close" if n.op.startswith("execution.")
                    else "bring daily information in with source.daily, which gives each figure as of the previous close")
            errors.append(ValidationError(f"'{n.op}' is not available in a 5-minute strategy yet: {hint}", node_id=n.id))
        if not five:
            continue
        for key in ("start", "end", "no_entries_before", "no_entries_after", "flat_by"):
            if key in spec.params and n.params.get(key) is not None:
                try:
                    parse_clock(n.params[key], market)
                except ValueError as e:
                    errors.append(ValidationError(f"param '{key}': {e}", node_id=n.id))
        if n.op == "session.opening_range" and isinstance(n.params.get("minutes"), int) and n.params["minutes"] % 5:
            errors.append(ValidationError("param 'minutes' must be a multiple of 5: the bars are five minutes long", node_id=n.id))
        if coins and (n.op in ("session.vwap", "source.volume") or (n.op == "source.daily" and n.params.get("field") == "volume")):
            errors.append(ValidationError(f"'{n.op}' needs trading volume, and there is no dependable 5-minute volume for coins: "
                                          "build the rule from prices (an average, a range, the day's open or high and low)", node_id=n.id))
        if n.op == "execution.intraday":
            try:
                p = spec.resolve_params(n.params)
                explicit = (lambda k: n.params.get(k) is not None) if coins else (lambda k: True)  # a coin has no close: these are off unless set
                flat = parse_clock(p["flat_by"], market) if explicit("flat_by") else None
                after = parse_clock(p["no_entries_after"], market) if p.get("no_entries_after") and explicit("no_entries_after") else None
                before = parse_clock(p["no_entries_before"], market) if p.get("no_entries_before") else None
            except ValueError:
                continue  # reported above
            if flat is not None and flat < (10 if coins else 9 * 60 + 40):
                errors.append(ValidationError(f"flat_by must leave at least one bar to trade in: {'00:10' if coins else '09:40'} or later", node_id=n.id))
            if before is not None and after is not None and before > after:
                errors.append(ValidationError("no_entries_before is later than no_entries_after, so the strategy could never buy", node_id=n.id))
            if before is not None and flat is not None and before >= flat - 5:
                errors.append(ValidationError("no_entries_before leaves no time to buy before flat_by", node_id=n.id))
            if coins and flat is None and not any(p.get(k) is not None for k in ("take_profit", "stop_loss", "trailing_stop", "max_hold_bars")) \
                    and "exit" not in s.inputs_of(n.id):
                errors.append(ValidationError("a coin has no close to sell at, so this strategy would never sell: give it an exit signal, a stop, a target, "
                                              "max_hold_bars or flat_by", node_id=n.id))
    if five and len(tickers) > MAX_TICKERS:
        errors.append(ValidationError(f"a 5-minute strategy can name at most {MAX_TICKERS} tickers; this one names {len(tickers)}"))
    return errors


def validate(s: Strategy) -> list[ValidationError]:
    errors: list[ValidationError] = []
    nodes = s.node_map()

    # ids unique
    seen: set[str] = set()
    for n in s.nodes:
        if n.id in seen:
            errors.append(ValidationError(f"duplicate node id '{n.id}'", node_id=n.id))
        seen.add(n.id)

    # operators exist, params resolve, io declared
    io: dict[str, tuple[dict[str, DataType], DataType]] = {}
    for n in s.nodes:
        if not REGISTRY.has(n.op):
            errors.append(ValidationError(f"unknown operator '{n.op}'", node_id=n.id))
            continue
        spec = REGISTRY.get(n.op)
        try:
            resolved = spec.resolve_params(n.params)
        except ValueError as e:
            errors.append(ValidationError(str(e), node_id=n.id))
            resolved = {}
        if n.op == "execution.entry_exit" and (resolved.get("gap_below") or resolved.get("gap_above")):
            if resolved.get("fill") != "next_open":
                errors.append(ValidationError("gap_below and gap_above compare the morning's opening price with the previous close, so they need fill: next_open", node_id=n.id))
            if resolved.get("gap_below") and resolved.get("gap_above"):
                errors.append(ValidationError("gap_below and gap_above cannot both be set: a price cannot open both below and above the previous close", node_id=n.id))
        if n.op == "execution.entry_exit" and resolved.get("exit_same_close"):
            if resolved.get("fill") != "next_open":
                errors.append(ValidationError("exit_same_close (a day trade) needs fill: next_open: it buys at the morning's open and sells at that day's close; "
                                              "bought at a close, it would be sold at the same price", node_id=n.id))
            if resolved.get("exit_next_open"):
                errors.append(ValidationError("exit_same_close and exit_next_open cannot both be on: one holds through the day only, the other overnight only", node_id=n.id))
        try:
            io[n.id] = node_io(n.op, n.params)
        except ValueError as e:
            errors.append(ValidationError(str(e), node_id=n.id))

    # universe tickers the data provider cannot serve as asked
    if TICKER_CHECKER is not None:
        for n in s.nodes:
            if n.op == "universe.static" and n.params.get("tickers"):
                try:
                    problems = TICKER_CHECKER([str(t) for t in n.params["tickers"]])
                except Exception:  # noqa: BLE001 - a provider outage is not a validation error
                    problems = {}
                for t, msg in problems.items():
                    errors.append(ValidationError(f"ticker '{t}': {msg}", node_id=n.id))

    # edges reference nodes and ports, types match, one edge per port
    seen_ports: set[tuple[str, str]] = set()
    for e in s.edges:
        ed = {"source": e.source, "target": e.target, "input": e.input}
        if e.source not in nodes:
            errors.append(ValidationError(f"edge source '{e.source}' is not a node", edge=ed))
            continue
        if e.target not in nodes:
            errors.append(ValidationError(f"edge target '{e.target}' is not a node", edge=ed))
            continue
        if (e.target, e.input) in seen_ports:
            errors.append(ValidationError(f"input '{e.input}' of '{e.target}' has more than one edge", edge=ed))
        seen_ports.add((e.target, e.input))
        if e.source in io and e.target in io:
            t_inputs, _ = io[e.target]
            _, s_out = io[e.source]
            if e.input not in t_inputs:
                errors.append(ValidationError(f"'{nodes[e.target].op}' has no input '{e.input}'", edge=ed))
            elif s_out != t_inputs[e.input] and not _compatible(s_out, t_inputs[e.input]):
                errors.append(ValidationError(
                    f"type mismatch: '{e.source}' outputs {s_out.value}, '{e.target}.{e.input}' expects {t_inputs[e.input].value}", edge=ed))

    # required inputs connected
    for n in s.nodes:
        if n.id not in io:
            continue
        ins, _ = io[n.id]
        connected = set(s.inputs_of(n.id))
        optional = OPTIONAL_INPUTS.get(n.op, set())
        for port in ins:
            if port not in connected and port not in optional:
                errors.append(ValidationError(f"input '{port}' is not connected", node_id=n.id))

    # exactly one execution node, and it is a sink
    exec_nodes = [n for n in s.nodes if n.op.startswith("execution.")]
    if len(exec_nodes) != 1:
        errors.append(ValidationError(f"strategy needs exactly one execution.* node, found {len(exec_nodes)}"))
    else:
        if any(e.source == exec_nodes[0].id for e in s.edges):
            errors.append(ValidationError("execution node must not feed other nodes", node_id=exec_nodes[0].id))

    # acyclic
    if _has_cycle(s):
        errors.append(ValidationError("graph has a cycle"))

    errors.extend(_bar_errors(s))
    return errors


def _compatible(out: DataType, expected: DataType) -> bool:
    # weights are a panel of floats; a panel may be read as weights only via portfolio ops, so be strict
    return out == expected


def _has_cycle(s: Strategy) -> bool:
    adj: dict[str, list[str]] = {n.id: [] for n in s.nodes}
    for e in s.edges:
        if e.source in adj and e.target in adj:
            adj[e.source].append(e.target)
    state: dict[str, int] = {}

    def visit(u: str) -> bool:
        state[u] = 1
        for v in adj[u]:
            if state.get(v) == 1:
                return True
            if state.get(v) is None and visit(v):
                return True
        state[u] = 2
        return False

    return any(state.get(n) is None and visit(n) for n in adj)

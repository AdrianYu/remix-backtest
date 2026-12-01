"""Backtests of strategies on five-minute bars.

The graph is evaluated once on the 5-minute bars, exactly as a daily graph is on daily bars. The execution rule
(`execution.intraday`) is then simulated bar by bar on plain arrays:

- a rule decides on a finished bar and trades at the next bar's open;
- a stop-loss, a trailing stop and a take-profit are checked against each bar's low and high, from the bar the
  position was opened in onward. When a bar's range holds both a stop and a target, the stop is taken: the order in
  which the two were touched is not known, and the loss is the cautious reading. A price that opens beyond a stop
  sells at that open, not at the stop; one that opens beyond a target sells at that open;
- a trailing stop is measured from the highest price of the bars BEFORE the one being checked;
- everything still held is sold at the close of the `flat_by` bar or of the day's last bar, whichever comes first
  (short days end early), and nothing decided on a day's last bar is carried into the next day;
- coins trade around the clock on UTC time and have no close: unless `flat_by` is set a position is held,
  across days, until one of its exits. The day, for the record, runs from midnight to midnight UTC; an order decided
  on its last bar is dropped like any other day's;
- every fill pays the same price penalty as a daily strategy's.

The first day of the window only starts the record at the starting cash, as the first close does for a daily strategy;
trading begins on the second. The receipt has the shape of a daily one: one equity point a day, so every figure, card
and check downstream reads it unchanged. Trades carry the time they were made.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.backtest.benchmarks import benchmark_label
from remix_backtest.backtest.metrics import summarize
from remix_backtest.backtest.receipts import RECEIPTS, ReceiptStore
from remix_backtest.backtest.robustness import walk_forward
from remix_backtest.data.intraday import BAR_MINUTES, DAY_MINUTES, EARLY_CLOSE, MAX_TICKERS, SESSION_CLOSE, early_closes, market_of, minutes_of, parse_clock
from remix_backtest.graph.compile import EvalResult, NodeCache, evaluate
from remix_backtest.operators import REGISTRY, EvalContext
from remix_backtest.operators.session import daily_days_needed
from remix_backtest.schema import DataType, Strategy

INTRADAY_REV = 2  # (a later change added coins, which no stored strategy traded on 5-minute bars: the revision did not move)
"""Raise this when a change alters the numbers a 5-minute backtest produces. A card on 5-minute bars records it, and
is verified again when it differs (Library.reverify_stale), without touching the daily cards.
2 (Nov 17, 2026): on a half day nothing is bought in the day's last bar only to be sold at its close.
1 (Nov 17, 2026): the first simulator."""

WARMUP_CALENDAR_DAYS = 45  # about 30 sessions, 2,300 bars: more than the longest window a transform accepts
PREVIEW_POINTS = 400


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def simulate_intraday(index: pd.DatetimeIndex, fields: dict[str, np.ndarray], tickers: list[str], entry: np.ndarray, exit_: np.ndarray | None,
                      p: dict[str, Any], cash0: float, first: int, last: int, start_cash: float | None = None, open_ended: bool = False,
                      marks: list[tuple[int, float]] | None = None, market: str = "stocks", start_positions: list[dict[str, Any]] | None = None):
    """Bars `first`..`last` (inclusive) of `index`. `fields` are bars x tickers arrays in the order of `tickers`.
    Returns (equity by day, trades, open positions, the account).

    `cash0` is the account's starting cash, which sizes buys under fixed or initial-slice sizing; `start_cash` is the
    money it holds at bar `first` when that differs (a later day of a running record). `open_ended`: the data stops in
    the middle of a session (a live record), so the last bar given is not treated as the end of the day
    unless the clock says the session has ended; whatever is held then stays held in the returned account.
    `marks` collects (bar, account value at that bar's close) for every bar. `market` "coins": no session and no
    forced sale at the day's end. `start_positions`: what the account already holds at bar `first` (a coin position
    carried from the day before): [{ticker, qty, avg_cost, peak, entry_date, bars_held}]. What it holds at the end
    is left in the same form on the returned account as `carry`."""
    from remix_backtest.backtest.engine import _buy_budget, _mark_open, _Position, _record, _round_qty, _Sim

    O, H, L, C = fields["open"], fields["high"], fields["low"], fields["close"]
    minute = minutes_of(index)
    day = index.normalize()
    day_code = day.asi8
    n_tk = len(tickers)
    slip = p["slippage_bps"] / 10_000.0
    max_pos = int(p["max_positions"])
    per_day = int(p["entries_per_day"])
    coins = market == "coins"
    flat_by = parse_clock(p["flat_by"], market) if p.get("flat_by") else None
    not_before = parse_clock(p["no_entries_before"], market) if p.get("no_entries_before") else 0
    not_after = parse_clock(p["no_entries_after"], market) if p.get("no_entries_after") else 24 * 60
    take_profit = abs(float(p["take_profit"])) if p.get("take_profit") else None
    stop_loss = abs(float(p["stop_loss"])) if p.get("stop_loss") else None
    trail = float(p["trailing_stop"]) if p.get("trailing_stop") else None
    max_hold = int(p["max_hold_bars"]) if p.get("max_hold_bars") else None

    sim = _Sim(cash=cash0 if start_cash is None else float(start_cash))
    sim.phase = "bar"
    # when each bar's day ends by the clock: 16:00, 13:00 on a half day, midnight UTC for coins
    session_end = np.full(len(index), DAY_MINUTES) if coins else np.where(day.isin(early_closes(day)), EARLY_CLOSE, SESSION_CLOSE)
    entry_any = entry.any(axis=1).tolist()
    held: dict[int, int] = {}          # ticker column -> the bar it was bought in
    for h in start_positions or []:
        if h["ticker"] in tickers and float(h["qty"]) > 0:
            sim.positions[h["ticker"]] = _Position(qty=float(h["qty"]), avg_cost=float(h["avg_cost"]), entry_date=pd.Timestamp(h["entry_date"]),
                                                   peak=float(h.get("peak") or h["avg_cost"]))
            held[tickers.index(h["ticker"])] = first - int(h.get("bars_held") or 0)
    pending_sell: list[tuple[int, str]] = []
    pending_buy: list[int] = []
    bought_today = [0] * n_tk
    equity: dict[pd.Timestamp, float] = {}

    def fill(i: int, j: int, side: str, qty: float, raw: float, reason: str, at_minute: int) -> None:
        price = raw * (1 + slip) if side == "buy" else raw * (1 - slip)
        before = len(sim.trades)
        _record(sim, index[i], tickers[j], side, qty, price, reason)
        if len(sim.trades) > before:
            sim.trades[-1]["time"] = _clock(at_minute)
            sim.penalty += qty * raw * slip

    def sell(i: int, j: int, raw: float, reason: str, at_minute: int) -> None:
        pos = sim.positions.get(tickers[j])
        if pos is not None:
            fill(i, j, "sell", pos.qty, raw, reason, at_minute)
        held.pop(j, None)

    def value_at(prices: np.ndarray) -> float:
        total = sim.cash
        for j in held:
            px = float(prices[j])
            pos = sim.positions[tickers[j]]
            total += pos.qty * (px if px == px and px > 0 else sim.last_px.get(tickers[j], pos.avg_cost))
        return total

    for i in range(first, last + 1):
        new_day = i == first or day_code[i] != day_code[i - 1]
        if new_day:
            bought_today = [0] * n_tk
            pending_sell, pending_buy = [], []
        m = int(minute[i])
        ends = m + BAR_MINUTES >= int(session_end[i])
        last_of_day = (i < len(index) - 1 and day_code[i + 1] != day_code[i]) or ends or (i == len(index) - 1 and not open_ended)
        if not held and not pending_buy and not entry_any[i] and not last_of_day:
            if marks is not None:
                marks.append((i, sim.cash))
            continue
        # the time by which everything is sold: stocks always have one (the close at the latest), coins only when asked
        flat_at = min(flat_by, int(session_end[i])) if flat_by is not None else (None if coins else int(session_end[i]))

        # 1. the open: what the previous bar decided
        for j, reason in pending_sell:
            px = float(O[i, j])
            if j in held and px == px:
                sell(i, j, px, reason, m)
        if pending_buy:
            budget = _buy_budget(p, value_at(O[i]), cash0)
            for j in pending_buy:
                px = float(O[i, j])
                if j in held or len(held) >= max_pos or px != px or px <= 0:
                    continue
                qty = _round_qty(min(budget, sim.cash) / (px * (1 + slip)), p["fractional"])
                if qty > 0:
                    fill(i, j, "buy", qty, px, "entry: signal true", m)
                    held[j] = i
                    bought_today[j] += 1
        pending_sell, pending_buy = [], []

        # 2. inside the bar: a stop before a target
        for j in list(held):
            pos = sim.positions[tickers[j]]
            op, hi, lo = float(O[i, j]), float(H[i, j]), float(L[i, j])
            if lo != lo or hi != hi:
                continue
            if stop_loss is not None:
                level = pos.avg_cost * (1 - stop_loss)
                if lo <= level:
                    px = min(op, level) if op == op else level
                    sell(i, j, px, f"exit: stop loss {px / pos.avg_cost - 1:+.1%}", m)
                    continue
            if trail is not None:
                level = pos.peak * (1 - trail)  # the high of the bars before this one
                if lo <= level:
                    px = min(op, level) if op == op else level
                    sell(i, j, px, f"exit: trailing stop {px / pos.peak - 1:+.1%} from its high ({px / pos.avg_cost - 1:+.1%} overall)", m)
                    continue
                pos.peak = max(pos.peak, hi)
            if take_profit is not None:
                level = pos.avg_cost * (1 + take_profit)
                if hi >= level:
                    px = max(op, level) if op == op else level
                    sell(i, j, px, f"exit: take profit {px / pos.avg_cost - 1:+.1%}", m)

        # 3. the bar's close: out for the day, or decisions for the next bar
        closes = C[i]
        if (last_of_day and not coins) or (flat_at is not None and m + BAR_MINUTES >= flat_at):
            for j in list(held):
                px = float(closes[j])
                pos = sim.positions[tickers[j]]
                if px != px:
                    px = sim.last_px.get(tickers[j], pos.avg_cost)
                sell(i, j, px, f"exit: end of day {px / pos.avg_cost - 1:+.1%}", m + BAR_MINUTES)
        else:
            leaving = set()
            for j, since in held.items():
                if exit_ is not None and exit_[i, j]:
                    pending_sell.append((j, "exit: signal"))
                    leaving.add(j)
                elif max_hold is not None and i - since + 1 >= max_hold:
                    pending_sell.append((j, f"exit: held {(i - since + 1) * BAR_MINUTES} minutes"))
                    leaving.add(j)
            buy_at = m + BAR_MINUTES  # the next bar's open
            if entry_any[i] and not last_of_day and not_before <= buy_at <= not_after and (flat_at is None or buy_at + BAR_MINUTES < flat_at):
                free = max_pos - (len(held) - len(leaving))
                if free > 0:
                    row = entry[i]
                    pending_buy = [j for j in range(n_tk) if row[j] and j not in held and bought_today[j] < per_day][:free]
        for j in held:  # a holding with no price in a later bar is carried at this one
            px = float(closes[j])
            if px == px and px > 0:
                sim.last_px[tickers[j]] = px
        if marks is not None:
            marks.append((i, value_at(closes)))
        if last_of_day:
            d = day[i]
            equity[d] = value_at(closes)
            for tk in set(sim.realized) | {tickers[j] for j in held}:
                pos, px = sim.positions.get(tk), float(closes[tickers.index(tk)])
                open_pnl = (px - pos.avg_cost) * pos.qty if pos is not None and px == px else 0.0
                sim.contrib.setdefault(tk, {})[d] = sim.realized.get(tk, 0.0) + open_pnl

    # what is still held when the bars run out: a session in progress, or a coin position that outlives the day
    sim.carry = [{"ticker": tickers[j], "qty": round(sim.positions[tickers[j]].qty, 8), "avg_cost": round(sim.positions[tickers[j]].avg_cost, 6),
                  "peak": round(sim.positions[tickers[j]].peak, 6), "entry_date": str(sim.positions[tickers[j]].entry_date.date()),
                  "bars_held": last - since + 1} for j, since in sorted(held.items())]
    eq = pd.Series(equity, name="equity", dtype=float)
    opens = _mark_open(sim, index[last], pd.Series(C[last], index=tickers))
    return eq, sim.trades, opens, sim


def _previews(s: Strategy, ev: EvalResult, bars: pd.DatetimeIndex) -> dict[str, Any]:
    """One point a day for each node, like a daily receipt's: a price-like value at the day's last bar, averaged across
    tickers; for a signal, how many bars it was true on that day, summed over tickers."""
    from remix_backtest.graph.validate import node_io

    out: dict[str, Any] = {}
    day = bars.normalize()
    for n in s.nodes:
        val = ev.outputs.get(n.id)
        try:
            _, otype = node_io(n.op, n.params)
        except ValueError:
            continue
        if val is None or not isinstance(val, pd.DataFrame):
            continue
        frame = val.reindex(bars)
        if otype == DataType.PANEL:
            sr, kind = frame.groupby(day).last().mean(axis=1), "mean_across_tickers"
        elif otype == DataType.MASK:
            sr, kind = frame.fillna(False).astype(bool).sum(axis=1).groupby(day).sum().astype(float), "count_true"
        else:
            continue
        if len(sr) > PREVIEW_POINTS:
            sr = sr.iloc[np.linspace(0, len(sr) - 1, PREVIEW_POINTS, dtype=int)]
        out[n.id] = {"type": otype.value, "preview_kind": kind,
                     "preview": [{"date": str(d.date()), "value": (None if pd.isna(v) else round(float(v), 6))} for d, v in sr.items()]}
    return out


class Prepared:
    """A 5-minute strategy evaluated on a set of bars: everything the simulator needs."""

    def __init__(self, s: Strategy, bars: Any, provider: Any = None, cache: NodeCache | None = None, start: str | None = None, end: str | None = None) -> None:
        from remix_backtest.graph.bars import intraday_params

        self.index = bars.dates
        tickers = list(bars.close.columns)
        self.market = market_of(tickers)
        ctx = EvalContext(bars=bars.as_dict(), dates=self.index, provider=provider, start=start, end=end, tickers=tickers, bar="5m", market=self.market)
        self.ev = evaluate(s, ctx, cache=cache)
        node = s.node_map()[self.ev.execution_node]
        if node.op != "execution.intraday":
            raise ValueError("a 5-minute strategy needs an execution.intraday node")
        self.p = intraday_params(s, node)
        wired = {port: self.ev.outputs[src] for port, src in s.inputs_of(node.id).items()}
        if wired.get("entry") is None:
            raise ValueError("execution.intraday needs an 'entry' input")
        self.cols = tickers
        self.fields = {f: getattr(bars, f)[tickers].to_numpy(dtype=float) for f in ("open", "high", "low", "close")}
        self.entry = wired["entry"].reindex(index=self.index, columns=tickers).fillna(False).to_numpy(dtype=bool)
        self.exit = wired["exit"].reindex(index=self.index, columns=tickers).fillna(False).to_numpy(dtype=bool) if wired.get("exit") is not None else None

    def day_range(self, first_day: pd.Timestamp, last_day: pd.Timestamp) -> tuple[int, int]:
        """The first bar of `first_day` and the last bar of `last_day`, as positions in the index."""
        return int(self.index.searchsorted(first_day, side="left")), int(self.index.searchsorted(last_day + pd.Timedelta(days=1), side="left")) - 1

    def simulate(self, first: int, last: int, cash0: float, **more: Any):
        return simulate_intraday(self.index, self.fields, self.cols, self.entry, self.exit, self.p, cash0, first, last, market=self.market, **more)


def warmup_days(s: Strategy) -> int:
    """Calendar days of bars to load before the first day simulated, so every lookback is filled."""
    return max(WARMUP_CALENDAR_DAYS, int(daily_days_needed(s.nodes) * 1.5) + 15)


def run_intraday_backtest(s: Strategy, provider: Any, params: Any, cache: NodeCache | None = None, receipts: ReceiptStore = RECEIPTS,
                          iterations: int | None = None) -> dict[str, Any]:
    from remix_backtest.backtest.engine import _benchmark_with_flows, attribution, collect_tickers, dividend_calendar

    tickers = collect_tickers(s)
    if not tickers:
        raise ValueError("strategy has no universe.static node; cannot determine tickers to load")
    if len(tickers) > MAX_TICKERS:
        raise ValueError(f"a 5-minute strategy can name at most {MAX_TICKERS} tickers")
    if not hasattr(provider, "get_intraday_bars"):
        raise ValueError("this data source has no 5-minute bars")
    fetch_start = (pd.Timestamp(params.start) - pd.Timedelta(days=warmup_days(s))).strftime("%Y-%m-%d")
    bars = provider.get_intraday_bars(tickers, fetch_start, params.end)
    index = bars.dates
    prep = Prepared(s, bars, provider, cache, fetch_start, params.end)
    ev = prep.ev

    day = index.normalize()
    days = pd.DatetimeIndex(day.unique())
    days = days[(days >= pd.Timestamp(params.start)) & (days <= pd.Timestamp(params.end))]
    if len(days) < 2:
        raise ValueError("backtest range has fewer than 2 trading days")

    def simulate(span: pd.DatetimeIndex):
        """The record over `span` (days): it starts at the starting cash at the first day's close and trades from the second."""
        first, last = prep.day_range(span[1], span[-1])
        eq, trades, opens, sim = prep.simulate(first, last, params.initial_cash)
        eq = pd.concat([pd.Series({span[0]: float(params.initial_cash)}), eq]).rename("equity")
        return eq, trades, opens, sim

    equity, trades, open_positions, sim = simulate(days)

    benchmark = None
    if params.benchmark:
        b_start = (days[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        daily = provider.get_bars([params.benchmark], b_start, params.end)
        b = daily.close[params.benchmark].reindex(daily.dates.union(equity.index)).ffill().reindex(equity.index).bfill()
        paid = {d: per[params.benchmark] for d, per in dividend_calendar(provider, [params.benchmark], equity.index, b_start, params.end).items()
                if params.benchmark in per}
        benchmark = _benchmark_with_flows(b, params.initial_cash, [], paid)

    summary = summarize(equity, benchmark, trades, open_positions, initial_cash=params.initial_cash)
    n_days = len(days) - 1
    buys = sum(1 for t in trades if t["side"] == "buy")
    summary.update({
        "dividends_received": 0.0,  # stocks are never held overnight, so never entitled to one; coins pay none
        "trading_days": n_days,
        "days_traded": len({t["date"] for t in trades}),
        "buys_per_day": round(buys / n_days, 3) if n_days else 0.0,
        # what the price penalty took in dollars over the whole record: on a strategy that trades every day it is often the whole story
        "price_penalty_paid": round(sim.penalty, 2),
    })
    if iterations is None:
        iterations = receipts.bump_iterations(s.id, s.version)
    wf = walk_forward(days, lambda d: simulate(d)[0])
    warnings = list(ev.warnings)
    late = (days[0] - pd.Timestamp(params.start)).days
    if late > 7:
        warnings.append(f"The test starts on {days[0].date()}, {late} days after the {params.start} asked for: 5-minute prices for "
                        f"everything this strategy needs only begin then, so the figures cover a shorter period.")
    sim_bars = index[(day >= days[0]) & (day <= days[-1])]
    result = {
        "receipt_id": receipts.new_id("bt"),
        "strategy_id": s.id,
        "strategy_version": s.version,
        "params": {"start": params.start, "end": params.end, "initial_cash": params.initial_cash, "benchmark": params.benchmark,
                   "benchmark_label": benchmark_label(params.benchmark), "bar": "5m",
                   "session": "around_the_clock" if prep.market == "coins" else "exchange",  # coins: every day, UTC time, no close
                   "dividends": "paid" if hasattr(provider, "get_dividends") and getattr(provider, "history", True) is not None else "none"},
        "summary": summary,
        "equity": [{"date": str(d.date()), "equity": round(float(e), 2), **({"benchmark": round(float(benchmark.loc[d]), 2)} if benchmark is not None else {})}
                   for d, e in equity.items()],
        "cash_flows": [],
        "dividends": [],
        "trades": trades,
        "open_positions": open_positions,
        "pending_orders": None,
        "attribution": attribution(sim, open_positions),
        "contribution": {tk: [{"date": str(d.date()), "pnl": round(v, 2)} for d, v in sorted(series.items())] for tk, series in sim.contrib.items()},
        "node_outputs": _previews(s, ev, sim_bars),
        "robustness": {"walk_forward": wf, "backtest_iterations": iterations},
        "warnings": warnings,
        "cache": {"hits": cache.hits, "misses": cache.misses} if cache else None,
    }
    receipts.put(result)
    return result

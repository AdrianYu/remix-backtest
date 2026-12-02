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
from remix_backtest.backtest.rules import Intraday
from remix_backtest.core import Account, Broker, Clock, PricePenalty, run
from remix_backtest.data.intraday import MAX_TICKERS, market_of
from remix_backtest.graph.compile import EvalResult, NodeCache, evaluate
from remix_backtest.operators import REGISTRY, EvalContext
from remix_backtest.operators.session import daily_days_needed
from remix_backtest.schema import DataType, Strategy

INTRADAY_REV = 3
"""Raise this when a change alters the numbers a 5-minute backtest produces. A card on 5-minute bars records it, and
is verified again when it differs (Library.reverify_stale), without touching the daily cards.
3 (Dec 2, 2026): a buy worth less than half a cent is not made; a holding with no close in a bar is valued at the last
  price seen for it everywhere (its contribution and the open positions as well as the account's value), and that last
  price includes the bar's own open, so a forced sale at the day's end with no close uses it.
   (an earlier change added coins, which no stored strategy traded on 5-minute bars: the revision did not move.)
2 (Nov 17, 2026): on a half day nothing is bought in the day's last bar only to be sold at its close.
1 (Nov 17, 2026): the first simulator."""

WARMUP_CALENDAR_DAYS = 45  # about 30 sessions, 2,300 bars: more than the longest window a transform accepts
PREVIEW_POINTS = 400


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
    carried from the day before): [{ticker, qty, avg_cost, peak, entry_date, bars_held, price}], `price` being the last
    price seen for it. What it holds at the end is left in the same form on the returned account as `carry`."""
    clock = Clock.inside_the_day(index, tickers, fields, market, open_ended)
    account = Account(cash=cash0 if start_cash is None else float(start_cash))
    broker = Broker(account, PricePenalty(p["slippage_bps"]), p["fractional"])
    rule = Intraday(clock, account, broker, entry, exit_, p, cash0, first, start_positions)
    equity = run(clock, rule, account, first, last, marks=marks)
    eq = pd.Series(equity, name="equity", dtype=float)
    return eq, account.trades, account.open_positions(index[last], clock.close(last)), account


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
    from remix_backtest.backtest.engine import DIVIDENDS_UNAVAILABLE, _benchmark_with_flows, collect_tickers, dividend_records, not_tradable_notes, stamp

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
    # stocks are never held overnight and coins pay nothing, so the only dividends in a five-minute record are the benchmark's
    dividends_status = "paid" if hasattr(provider, "get_dividends") and getattr(provider, "history", True) is not None else "none"
    if params.benchmark:
        b_start = (days[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        daily = provider.get_bars([params.benchmark], b_start, params.end)
        b = daily.close[params.benchmark].reindex(daily.dates.union(equity.index)).ffill().reindex(equity.index).bfill()
        per_day, dividends_status = dividend_records(provider, [params.benchmark], equity.index, b_start, params.end)
        paid = {d: per[params.benchmark] for d, per in per_day.items() if params.benchmark in per}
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
                   "dividends": dividends_status},
        "summary": summary,
        "equity": [{"date": str(d.date()), "equity": round(float(e), 2), **({"benchmark": round(float(benchmark.loc[d]), 2)} if benchmark is not None else {})}
                   for d, e in equity.items()],
        "cash_flows": [],
        "dividends": [],
        "trades": trades,
        "open_positions": open_positions,
        "pending_orders": None,
        "attribution": sim.attribution(open_positions),
        "contribution": {tk: [{"date": str(d.date()), "pnl": round(v, 2)} for d, v in sorted(series.items())] for tk, series in sim.contrib.items()},
        "node_outputs": _previews(s, ev, sim_bars),
        "robustness": {"walk_forward": wf, "backtest_iterations": iterations},
        "warnings": warnings + ([DIVIDENDS_UNAVAILABLE] if dividends_status == "unavailable" else []) + not_tradable_notes(sim),
        "cache": {"hits": cache.hits, "misses": cache.misses} if cache else None,
        **stamp(INTRADAY_REV, tickers, sim),
    }
    receipts.put(result)
    return result

"""Daily backtester.

Evaluates the graph once (vectorized, cached per node), then simulates the
execution node's rules day by day:

- decision at the close of day t using outputs[t]
- fills at the next day's open (`fill=next_open`) or at the same close
- slippage in basis points, optional whole-share rounding
- two archetypes: rebalance-to-weights on a schedule, or entry/exit positions
  with take-profit, stop-loss and max-hold evaluated at the close

The output (the receipt) is described in docs/receipt.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.backtest.benchmarks import benchmark_label
from remix_backtest.backtest.metrics import summarize, twr_index
from remix_backtest.backtest.receipts import RECEIPTS, ReceiptStore
from remix_backtest.backtest.robustness import walk_forward
from remix_backtest.data.provider import Bars, DataProvider

STALE_AFTER_BDAYS = 5  # a held series that ends this many business days before the benchmark has stopped trading
from remix_backtest.graph.compile import EvalResult, NodeCache, evaluate
from remix_backtest.operators import REGISTRY, EvalContext
from remix_backtest.schema import DataType, Strategy

WARMUP_DAYS = 400  # calendar days fetched before `start` so lookbacks are populated
MIN_REBALANCE_FRAC = 0.001  # a rebalance trade worth under 0.1% of the portfolio is drift, not a decision: skipped
PREVIEW_POINTS = 400


@dataclass
class BacktestParams:
    start: str
    end: str
    initial_cash: float = 10_000.0
    benchmark: str | None = "SPY"


@dataclass
class _Position:
    qty: float
    avg_cost: float
    entry_date: pd.Timestamp
    peak: float = 0.0  # highest close since entry (starts at the fill price), for the trailing stop


@dataclass
class _Sim:
    cash: float
    positions: dict[str, _Position] = field(default_factory=dict)
    trades: list[dict[str, Any]] = field(default_factory=list)
    realized: dict[str, float] = field(default_factory=dict)  # per ticker, cumulative realised P&L of its sells
    sells: dict[str, list[float]] = field(default_factory=dict)  # per ticker, each sell's P&L (for win rates)
    contrib: dict[str, dict[pd.Timestamp, float]] = field(default_factory=dict)  # per ticker, daily contribution to the portfolio's P&L
    flows: list[tuple[pd.Timestamp, float]] = field(default_factory=list)  # new money added (execution.accumulate), by day
    last_px: dict[str, float] = field(default_factory=dict)  # per ticker, the last price it was valued at
    income: dict[str, float] = field(default_factory=dict)  # per ticker, cash dividends received so far
    payouts: list[dict[str, Any]] = field(default_factory=list)  # every dividend paid, for the receipt
    phase: str = "close"  # whether the trades being recorded are made at the day's open or at its close ("bar": inside the day, 5-minute strategies)
    penalty: float = 0.0  # dollars the price penalty has taken so far (kept by the 5-minute simulator)
    pending_orders: dict[str, Any] | None = None  # what was decided at the last close for the next open (entry_exit)
    resume: dict[str, Any] | None = None  # how the account stands at the end of the run, to carry on from

    def value(self, prices: pd.Series) -> float:
        """Cash plus every holding at `prices`. A holding with no price today is carried at the last price it was valued
        at (its cost when there is none yet), so a gap in the data never reads as a loss and a recovery."""
        total = self.cash
        for t, p in self.positions.items():
            px = float(prices.get(t, np.nan))
            if math.isnan(px) or px <= 0:
                px = self.last_px.get(t, p.avg_cost)
            else:
                self.last_px[t] = px
            total += p.qty * px
        return total


def _restore(state: dict[str, Any] | None, cash0: float) -> tuple[_Sim, dict[str, Any]]:
    """An account as a paper record left it at its last close, and what it had decided for the next open;
    or a new one with `cash0` when there is no state. Trades, dividends and deposits start empty: a continued run
    reports only what it adds."""
    if not state:
        return _Sim(cash=cash0), {}
    sim = _Sim(cash=float(state["cash"]))
    for h in state.get("positions") or []:
        sim.positions[h["ticker"]] = _Position(qty=float(h["qty"]), avg_cost=float(h["avg_cost"]), entry_date=pd.Timestamp(h["entry_date"]), peak=float(h["peak"]))
    sim.last_px = {k: float(v) for k, v in (state.get("last_px") or {}).items()}
    sim.realized = {k: float(v) for k, v in (state.get("realized") or {}).items()}
    sim.income = {k: float(v) for k, v in (state.get("income") or {}).items()}
    return sim, dict(state.get("pending") or {})


def _snapshot(sim: _Sim, pending: dict[str, Any]) -> None:
    """Leave on the account how it stands now: cash, holdings, the last price each was valued at, each ticker's realised
    profit and dividends so far, and what was decided for the next open. Numbers are kept exactly, not rounded, so a
    run carried on from here makes the trades one unbroken run would."""
    sim.resume = {
        "cash": sim.cash,
        # in the order they were bought: the simulators go through holdings in that order, and it decides who is sold first
        "positions": [{"ticker": tk, "qty": pos.qty, "avg_cost": pos.avg_cost, "entry_date": str(pos.entry_date.date()), "peak": pos.peak}
                      for tk, pos in sim.positions.items()],
        "last_px": dict(sim.last_px), "realized": dict(sim.realized), "income": dict(sim.income), "pending": pending,
    }


ENGINE_REV = 4
"""Raise this when a change alters the numbers a backtest produces. A published card records the revision that verified
it, and the library verifies it again, on the same period, when the two differ (Library.reverify_stale).
   (a later change added exit_same_close, day trades; an option no stored strategy used, so the revision did not move.)
4 (Nov 17, 2026): the standard period is the last five years, on prices that reach back to 2016.
3 (Nov 17, 2026): cash dividends are paid into the account on the ex-dividend date and the benchmark
  reinvests its own, so every return is a total return.
2 (Nov 16, 2026): next-open rotation sells before it buys; rebalance buys capped by cash; a missing price
  carries the last one; earnings released after the close count from the next day; yearly figures need three months."""
WINDOW_REV = 4
"""The revision at which the standard verification period last changed (4: one year became five). A card
verified before it is verified again on the current period, not on its old one."""


def expert_tickers(s: Strategy, provider: Any, start: str, end: str, acts_from: str | None = None) -> tuple[list[str], list[str]]:
    """Every ticker an investor-copying strategy (source.expert_holdings) can hold in [start, end], and the warnings its
    filings carry. The warnings are about the filings the copy acts on: the one in force on `acts_from`
    (the first simulated day) and those after it, not the earlier ones read for the warm-up."""
    tickers: list[str] = []
    notes: list[str] = []
    for n in s.nodes:
        if n.op != "source.expert_holdings":
            continue
        if not hasattr(provider, "expert_holdings"):
            raise ValueError("this data provider has no investor filings (source.expert_holdings)")
        hist = provider.expert_holdings(str(n.params.get("cik", "0001067983")), start, end)
        if not hist:
            raise ValueError(f"no 13F filing from investor {n.params.get('cik')} is public by {end}")
        for h in hist:
            tickers.extend(h["weights"])
        acting = hist
        if acts_from is not None:
            before = [h for h in hist if pd.Timestamp(h["visible"]) <= pd.Timestamp(acts_from)]
            acting = (before[-1:] if before else []) + [h for h in hist if pd.Timestamp(h["visible"]) > pd.Timestamp(acts_from)]
        worst = max(acting or hist, key=lambda h: h.get("unmapped", 0.0))
        if worst.get("unmapped", 0.0) >= 0.005:
            notes.append(f"EXPERT_UNMAPPED: up to {worst['unmapped']:.1%} of a filing's value (quarter {worst['report_date']}) has no US ticker and is not copied")
        if any(h.get("skipped_options") for h in acting):
            notes.append("EXPERT_OPTIONS: the filings list option positions; a copy holds shares only, so those are left out")
    return list(dict.fromkeys(tickers)), notes


def load_bars_tolerant(provider: Any, tickers: list[str], start: str, end: str, anchor: str) -> tuple[Bars, list[str], list[str]]:
    """Bars for a list that changes over time: each ticker fetched on its own, on the calendar of
    `anchor` (the benchmark). A ticker the provider has no history for is left out; one that stops trading (taken over,
    delisted) keeps its last price, so holding it is like holding the cash it was worth, until the next filing sells it.
    Returns the bars, the tickers left out, and warnings."""
    from remix_backtest.data.provider import FIELDS

    frames: dict[str, Bars] = {}
    missing: list[str] = []
    for t in dict.fromkeys([anchor, *tickers]):
        try:
            frames[t] = provider.get_bars([t], start, end)
        except Exception:  # noqa: BLE001 - one holding without history must not stop the copy
            missing.append(t)
    if anchor not in frames:
        raise ValueError(f"no bars for the benchmark {anchor}")
    cal = frames[anchor].dates
    out = {f: pd.DataFrame({t: getattr(b, f)[t].reindex(cal) for t, b in frames.items()}, index=cal) for f in FIELDS}
    ended = [t for t, b in frames.items() if b.dates.max() < cal[-1] - pd.tseries.offsets.BDay(STALE_AFTER_BDAYS)]
    out = {f: df.ffill() for f, df in out.items()}
    notes = []
    if missing:
        notes.append(f"EXPERT_NO_PRICES: no price history for {', '.join(sorted(missing))}; the rest of each filing is copied in the same proportions")
    if ended:
        notes.append(f"EXPERT_ENDED: {', '.join(sorted(ended))} stopped trading during the period; each is held at its last price until a later filing drops it")
    return Bars(**out), missing, notes


def collect_tickers(s: Strategy) -> list[str]:
    """Every ticker the graph can trade: the static universes, plus the fund idle cash is parked in (portfolio.park_cash)."""
    out: list[str] = []
    for n in s.nodes:
        if n.op == "universe.static":
            tks = n.params.get("tickers", [])
            out.extend([tks] if isinstance(tks, str) else tks)
        elif n.op == "portfolio.park_cash":
            out.append(str(n.params.get("ticker") or "BIL"))
    return list(dict.fromkeys(out))


Dividends = dict[pd.Timestamp, dict[str, float]]
"""Trading day -> {ticker: dollars per share}: what each share held coming into that day is paid."""


def dividend_calendar(provider: DataProvider, tickers: list[str], dates: pd.DatetimeIndex, start: str, end: str) -> Dividends:
    """The provider's cash dividends placed on the trading calendar: an ex-date that is not a day in `dates` (a day the
    strategy's calendar skips) pays on the next day that is. Empty when the provider has no dividend records."""
    if not hasattr(provider, "get_dividends") or not len(dates):
        return {}
    try:
        found = provider.get_dividends(tickers, start, end)
    except Exception:  # noqa: BLE001 - no dividend records must never stop a backtest; the receipt says they are missing
        return {}
    out: Dividends = {}
    for tk, df in (found or {}).items():
        for d, amount in zip(pd.to_datetime(df["date"]), df["amount"].astype(float)):
            i = int(dates.searchsorted(d))
            if i < len(dates) and amount > 0:
                day = out.setdefault(dates[i], {})
                day[tk] = day.get(tk, 0.0) + float(amount)
    return out


def _pay_dividends(sim: _Sim, t: pd.Timestamp, dividends: Dividends | None) -> None:
    """Before anything trades on day `t`: every share held coming into an ex-dividend day is paid its dividend in
    cash. A share bought on the ex-date itself is not entitled, and at this point of the day none has been. The cash
    sits in the account until the strategy's own rules spend it."""
    today = (dividends or {}).get(t)
    if not today:
        return
    for tk, per_share in today.items():
        pos = sim.positions.get(tk)
        if pos is None or pos.qty <= 0:
            continue
        amount = pos.qty * per_share
        sim.cash += amount
        sim.income[tk] = sim.income.get(tk, 0.0) + amount
        sim.payouts.append({"date": str(t.date()), "ticker": tk, "per_share": round(per_share, 6), "qty": round(pos.qty, 6), "amount": round(amount, 2)})


def _schedule_dates(dates: pd.DatetimeIndex, every: str) -> set[pd.Timestamp]:
    """Days new money arrives: the first trading day of each week, of every second week counted from the first week
    of the window, or of each month."""
    if every == "every_2_weeks":
        s = pd.Series(dates, index=dates)
        monday = s.iloc[0].normalize() - pd.Timedelta(days=s.iloc[0].weekday())  # the Monday of the window's first week
        week = (s - monday).dt.days // 7
        firsts = s.groupby(week.values).first()
        return {d for w, d in firsts.items() if w % 2 == 0}
    return _rebalance_dates(dates, "monthly" if every == "monthly" else "weekly")


def _rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> set[pd.Timestamp]:
    if freq == "daily":
        return set(dates)
    s = pd.Series(dates, index=dates)
    if freq == "weekly":
        key = s.dt.isocalendar().year.astype(str) + "-" + s.dt.isocalendar().week.astype(str)
    else:
        key = s.dt.year.astype(str) + "-" + s.dt.month.astype(str)
    return set(s.groupby(key.values).first())


def _round_qty(qty: float, fractional: bool) -> float:
    return qty if fractional else math.floor(qty + 1e-9)


def run_backtest(
    s: Strategy,
    provider: DataProvider,
    params: BacktestParams,
    cache: NodeCache | None = None,
    receipts: ReceiptStore = RECEIPTS,
    iterations: int | None = None,
    carry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`iterations` is the disclosed backtest count for this draft. Callers that know the author's history (an editing
    session) pass it; otherwise the store's per-(strategy id, version) counter is used, which is only as fine as the id.

    `carry`: carry a paper record on instead of running a backtest. `{"state": how the account stood at
    its last recorded close (or None to begin), "after": that day (or None), "stop": optional day}`. The graph is
    evaluated over the whole window as always, but only the days after `after` are simulated, starting from `state`,
    up to and including the first day on or after `stop`. Returns what those days add (see `_carry_on`), not a receipt,
    and stores nothing."""
    if s.bar == "5m":  # a strategy that trades during the day has its own simulator and the same receipt
        if carry is not None:
            raise ValueError("a 5-minute strategy's record is carried on by its own ledger (the caller keeps it, bar by bar)")
        from remix_backtest.backtest.intraday import run_intraday_backtest

        return run_intraday_backtest(s, provider, params, cache=cache, receipts=receipts, iterations=iterations)
    tickers = collect_tickers(s)
    fetch_start = (pd.Timestamp(params.start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    copying = any(n.op == "source.expert_holdings" for n in s.nodes)
    expert_notes: list[str] = []
    if copying:  # an investor's holdings change with each filing: the tickers come from the filings
        held, expert_notes = expert_tickers(s, provider, fetch_start, params.end, acts_from=params.start)
        tickers = list(dict.fromkeys([*tickers, *held]))
    if not tickers:
        raise ValueError("strategy has no universe.static node; cannot determine tickers to load")
    fetch = list(tickers)
    if params.benchmark and params.benchmark not in fetch:
        fetch.append(params.benchmark)
    if copying:
        bars, _missing, more_notes = load_bars_tolerant(provider, fetch, fetch_start, params.end, params.benchmark or "SPY")
        expert_notes += more_notes
    else:
        bars = provider.get_bars(fetch, fetch_start, params.end)
    ctx = EvalContext(bars=bars.as_dict(), dates=bars.dates, provider=provider, start=fetch_start, end=params.end, tickers=tickers)

    ev = evaluate(s, ctx, cache=cache)
    dividends = dividend_calendar(provider, fetch, bars.dates, fetch_start, params.end)
    exec_node = s.node_map()[ev.execution_node]
    exec_spec = REGISTRY.get(exec_node.op)
    exec_params = exec_spec.resolve_params(exec_node.params)
    exec_inputs = {port: ev.outputs[src] for port, src in s.inputs_of(exec_node.id).items()}

    all_dates = bars.dates
    sim_dates = all_dates[(all_dates >= pd.Timestamp(params.start)) & (all_dates <= pd.Timestamp(params.end))]
    if len(sim_dates) < (1 if carry is not None else 2):
        raise ValueError("backtest range has fewer than 2 trading days")
    extra_warnings: list[str] = list(expert_notes)
    late = (sim_dates[0] - pd.Timestamp(params.start)).days
    if late > 7:
        extra_warnings.append(f"The test starts on {sim_dates[0].date()}, {late} days after the {params.start} asked for: prices for "
                              f"everything this strategy needs only begin then, so the figures cover a shorter period.")

    def simulate(dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex | None = None, state: dict[str, Any] | None = None):
        more = {"calendar": calendar, "state": state}
        if exec_node.op == "execution.rebalance":
            return _simulate_rebalance(bars, all_dates, dates, exec_inputs["weights"], exec_params, params.initial_cash, dividends, **more)
        if exec_node.op == "execution.accumulate":
            return _simulate_accumulate(bars, all_dates, dates, exec_inputs["weights"], exec_inputs.get("scale"), exec_inputs.get("sell"),
                                        exec_params, params.initial_cash, dividends, **more)
        return _simulate_entry_exit(bars, all_dates, dates, exec_inputs.get("entry"), exec_inputs.get("exit"), exec_params, params.initial_cash, dividends, **more)

    if carry is not None:
        return _carry_on(s, bars, sim_dates, simulate, dividends, params, ev, carry)

    equity, trades, open_positions, sim = simulate(sim_dates)
    flows = sim.flows

    benchmark = None
    if params.benchmark:
        b = bars.close[params.benchmark].reindex(equity.index).ffill()
        paid = {d: day[params.benchmark] for d, day in dividends.items() if params.benchmark in day}
        benchmark = _benchmark_with_flows(b, params.initial_cash, flows, paid)  # the same money on the same days, its dividends reinvested

    summary = summarize(equity, benchmark, trades, open_positions, flows=flows or None, initial_cash=params.initial_cash)
    summary["dividends_received"] = round(sum(d["amount"] for d in sim.payouts), 2)  # the listed payouts add up to it exactly
    if iterations is None:
        iterations = receipts.bump_iterations(s.id, s.version)

    def growth(d: pd.DatetimeIndex) -> pd.Series:
        eq, _, _, sm = simulate(d)
        return twr_index(eq, sm.flows) * params.initial_cash if sm.flows else eq
    wf = walk_forward(sim_dates, growth)
    contributed = None
    if flows:
        f = pd.Series(0.0, index=equity.index)
        for d, a in flows:
            f.loc[d] += a
        contributed = f.cumsum() + params.initial_cash

    result = {
        "receipt_id": receipts.new_id("bt"),
        "strategy_id": s.id,
        "strategy_version": s.version,
        "params": {"start": params.start, "end": params.end, "initial_cash": params.initial_cash, "benchmark": params.benchmark,
                   "benchmark_label": benchmark_label(params.benchmark),
                   # "paid": cash dividends were paid on their ex-dates and the benchmark reinvested its own. "none": the data source has no dividend records.
                   "dividends": "paid" if hasattr(provider, "get_dividends") and (dividends or getattr(provider, "history", True) is not None) else "none"},
        "summary": summary,
        "equity": [
            {"date": str(d.date()), "equity": round(float(e), 2), **({"benchmark": round(float(benchmark.loc[d]), 2)} if benchmark is not None else {}),
             **({"contributed": round(float(contributed.loc[d]), 2)} if contributed is not None else {})}
            for d, e in equity.items()
        ],
        "cash_flows": [{"date": str(d.date()), "amount": round(float(a), 2)} for d, a in flows],
        "dividends": sim.payouts,
        "trades": trades,
        "open_positions": open_positions,
        # orders decided at the last close for the next open (execution.entry_exit with next-open fills), or None
        "pending_orders": sim.pending_orders,
        "attribution": attribution(sim, open_positions),
        "contribution": {tk: [{"date": str(d.date()), "pnl": round(v, 2)} for d, v in sorted(series.items())] for tk, series in sim.contrib.items()},
        "node_outputs": _node_previews(s, ev, sim_dates),
        "robustness": {"walk_forward": wf, "backtest_iterations": iterations},
        "warnings": list(ev.warnings) + extra_warnings,
        "cache": {"hits": cache.hits, "misses": cache.misses} if cache else None,
    }
    receipts.put(result)
    return result


def _carry_on(s: Strategy, bars: Any, sim_dates: pd.DatetimeIndex, simulate: Any, dividends: Dividends, params: BacktestParams, ev: EvalResult,
              carry: dict[str, Any]) -> dict[str, Any]:
    """What the days after `carry["after"]` add to a paper record that stood at `carry["state"]`: each
    new day's closing value, the trades, dividends and deposits made on them, each ticker's running contribution, the
    account's new state, and the closing prices the record's benchmark needs. `days` is empty when there is no new day.

    A holding whose recorded price and today's history disagree by a split's worth for the last recorded day has been
    through a share split (the history is restated, the record is not): its share count and costs are restated to
    match, and a warning says so."""
    state, after, stop = carry.get("state"), carry.get("after"), carry.get("stop")
    new = sim_dates if after is None else sim_dates[sim_dates > pd.Timestamp(after)]
    if stop is not None and len(new):
        beyond = new[new >= pd.Timestamp(stop)]
        new = new[new <= beyond[0]] if len(beyond) else new
    out: dict[str, Any] = {"days": [], "trades": [], "dividends": [], "cash_flows": [], "contribution": {}, "state": state, "warnings": list(ev.warnings),
                           "open_positions": None, "pending_orders": None, "closes": {}}
    if not len(new):
        return out
    if state and after is not None and pd.Timestamp(after) in bars.close.index:
        state = {**state, "positions": [dict(h) for h in state.get("positions") or []], "last_px": dict(state.get("last_px") or {})}
        for h in state["positions"]:
            recorded = state["last_px"].get(h["ticker"])
            now = float(bars.close.at[pd.Timestamp(after), h["ticker"]]) if h["ticker"] in bars.close.columns else float("nan")
            if recorded and now == now and now > 0 and abs(now / recorded - 1.0) > 0.2:
                r = now / recorded
                h.update({"qty": float(h["qty"]) / r, "avg_cost": float(h["avg_cost"]) * r, "peak": float(h["peak"]) * r})
                state["last_px"][h["ticker"]] = now
                out["warnings"].append(f"{h['ticker']}: its price history was restated by a factor of {r:.4g} (a share split); the holding's share count "
                                       f"and cost were restated to match, and its value is unchanged.")
    equity, trades, open_positions, sim = simulate(new, calendar=sim_dates, state=state)
    out.update({
        "days": [{"date": str(d.date()), "equity": float(e)} for d, e in equity.items()],
        "trades": trades, "dividends": sim.payouts, "cash_flows": [{"date": str(d.date()), "amount": round(float(a), 2)} for d, a in sim.flows],
        "contribution": {tk: [{"date": str(d.date()), "pnl": float(v)} for d, v in sorted(series.items())] for tk, series in sim.contrib.items()},
        "state": sim.resume, "open_positions": open_positions, "pending_orders": sim.pending_orders,
        "node_outputs": _node_previews(s, ev, sim_dates),
        # the benchmark's closes on the new days and its dividends, for the record's own benchmark line
        "closes": ({str(d.date()): float(bars.close.at[d, params.benchmark]) for d in new} if params.benchmark and params.benchmark in bars.close.columns else {}),
        "benchmark_dividends": {str(d.date()): float(day[params.benchmark]) for d, day in dividends.items() if params.benchmark and params.benchmark in day and d in new},
    })
    return out


# ---------------------------------------------------------------- simulators


def _benchmark_with_flows(prices: pd.Series, cash0: float, flows: list[tuple[pd.Timestamp, float]], dividends: dict[pd.Timestamp, float] | None = None) -> pd.Series:
    """Dollar value of putting the starting cash into the benchmark on day one and every deposit on its day, with the
    benchmark's own cash dividends put back into it at the close of each ex-dividend day: what simply
    holding the fund would have been worth."""
    added = {d: a for d, a in flows}
    units, out = 0.0, []
    for i, (d, px) in enumerate(prices.items()):
        px = float(px)
        if i > 0 and dividends and d in dividends and px > 0:
            units += units * float(dividends[d]) / px  # held coming into the day: paid, and reinvested at the close
        if i == 0 and px > 0:
            units += cash0 / px
        if d in added and px > 0:
            units += added[d] / px
        out.append(units * px)
    return pd.Series(out, index=prices.index)


def _simulate_accumulate(bars, all_dates, dates, weights: pd.DataFrame, scale: pd.Series | None, sell: pd.DataFrame | None,
                         p: dict[str, Any], cash0: float, dividends: Dividends | None = None, calendar: pd.DatetimeIndex | None = None,
                         state: dict[str, Any] | None = None) -> tuple[pd.Series, list[dict[str, Any]], list[dict[str, Any]], _Sim]:
    """Recurring purchases. Day one invests the starting cash by the weights; on each scheduled day after it,
    `amount` × scale of new money arrives (recorded in `sim.flows`) and all idle cash is spent by that day's weights.
    While a ticker's `sell` signal is on it is sold and not bought; its cash waits for the next scheduled buy of something
    else, or of it once the signal turns off. Nothing is sold to rebalance."""
    # `calendar`: every day of the record, when `dates` is only its latest part (a record carried on):
    # the schedule and "the first day" are the record's, not this run's.
    calendar = dates if calendar is None else calendar
    sim, carried = _restore(state, cash0)
    slip = p["slippage_bps"] / 10_000.0
    sched = _schedule_dates(calendar, p["every"])
    amount, cap = float(p["amount"]), float(p["max_scale"])
    sc = scale.reindex(dates) if scale is not None else None
    equity: dict[pd.Timestamp, float] = {}
    pending_sells: list[str] = list(carried.get("sells") or [])
    pending_buys: dict[str, float] = dict(carried.get("buys") or {})  # ticker -> dollars, decided at the previous close (next_open fills)

    def buy(t: pd.Timestamp, tk: str, dollars: float, px: float) -> None:
        if math.isnan(px) or px <= 0 or dollars <= 0.005:
            return
        qty = _round_qty(min(dollars, sim.cash) / (px * (1 + slip)), p["fractional"])
        if qty > 0:
            _record(sim, t, tk, "buy", qty, px * (1 + slip), "scheduled buy")

    for t in dates:
        i = 0 if t == calendar[0] else 1  # only the record's first day is "day one"
        _pay_dividends(sim, t, dividends)
        if pending_sells or pending_buys:
            sim.phase = "open"
            opens = bars.open.loc[t]
            for tk in pending_sells:
                if tk in sim.positions and not math.isnan(float(opens.get(tk, np.nan))):
                    _record(sim, t, tk, "sell", sim.positions[tk].qty, float(opens[tk]) * (1 - slip), "exit: sell signal")
            for tk, dollars in pending_buys.items():
                buy(t, tk, dollars, float(opens.get(tk, np.nan)))
            pending_sells, pending_buys = [], {}
            sim.phase = "close"
        closes = bars.close.loc[t]
        blocked: set[str] = set()  # while a ticker's sell signal is on it is neither held nor bought
        if sell is not None and t in sell.index:
            row = sell.loc[t]
            blocked = {tk for tk in row.index if bool(row[tk])}
        selling = {tk for tk in sim.positions if tk in blocked}
        if i > 0 and t in sched:
            k = 1.0 if sc is None or pd.isna(sc.loc[t]) else min(max(float(sc.loc[t]), 0.0), cap)
            deposit = round(amount * k, 2)
            if deposit > 0:
                sim.cash += deposit
                sim.flows.append((t, deposit))
        targets: dict[str, float] = {}
        if (i == 0 or t in sched) and t in weights.index:
            row = weights.loc[t].dropna()
            row = row[(row > 0) & ~row.index.isin(list(blocked))]
            row = row[[not math.isnan(float(closes.get(tk, np.nan))) for tk in row.index]]
            if row.sum() > 0:
                targets = {tk: float(w) / float(row.sum()) for tk, w in row.items()}
        if p["fill"] == "same_close":
            for tk in sorted(selling):
                px = float(closes.get(tk, np.nan))
                if not math.isnan(px) and px > 0:
                    _record(sim, t, tk, "sell", sim.positions[tk].qty, px * (1 - slip), "exit: sell signal")
            budget = sim.cash
            for tk, w in sorted(targets.items(), key=lambda kv: -kv[1]):
                buy(t, tk, budget * w, float(closes[tk]))
        else:
            pending_sells = sorted(selling)
            budget = sim.cash + sum(sim.positions[tk].qty * float(closes.get(tk, 0.0)) * (1 - slip) for tk in selling)
            pending_buys = {tk: budget * w for tk, w in targets.items()}
        equity[t] = sim.value(closes)
        _mark_contrib(sim, t, closes)
    _snapshot(sim, {"sells": list(pending_sells), "buys": dict(pending_buys)})
    return pd.Series(equity, name="equity"), sim.trades, _mark_open(sim, dates[-1], bars.close.loc[dates[-1]]), sim


def _fill_price(bars, t_idx: int, ticker: str, side: str, p: dict[str, Any], all_dates: pd.DatetimeIndex) -> tuple[pd.Timestamp, float] | None:
    """Return (fill_date, price) for a decision made at close of all_dates[t_idx]."""
    slip = p["slippage_bps"] / 10_000.0
    if p["fill"] == "same_close":
        d = all_dates[t_idx]
        px = float(bars.close.at[d, ticker])
    else:
        if t_idx + 1 >= len(all_dates):
            return None
        d = all_dates[t_idx + 1]
        px = float(bars.open.at[d, ticker])
    if math.isnan(px) or px <= 0:
        return None
    return d, px * (1 + slip if side == "buy" else 1 - slip)


def _record(sim: _Sim, date: pd.Timestamp, ticker: str, side: str, qty: float, price: float, reason: str) -> None:
    if qty <= 0:
        return
    value = qty * price
    pnl = None
    if side == "buy":
        pos = sim.positions.get(ticker)
        if pos:
            new_qty = pos.qty + qty
            pos.avg_cost = (pos.avg_cost * pos.qty + price * qty) / new_qty
            pos.qty = new_qty
            pos.peak = max(pos.peak, price)
        else:
            sim.positions[ticker] = _Position(qty=qty, avg_cost=price, entry_date=date, peak=price)
        sim.cash -= value
    else:
        pos = sim.positions[ticker]
        pnl = (price - pos.avg_cost) * qty
        sim.realized[ticker] = sim.realized.get(ticker, 0.0) + pnl
        sim.sells.setdefault(ticker, []).append(pnl)
        pos.qty -= qty
        if pos.qty <= 1e-9:
            del sim.positions[ticker]
        sim.cash += value
    sim.trades.append({
        "date": str(date.date()), "ticker": ticker, "side": side, "qty": round(qty, 6),
        "price": round(price, 4), "value": round(value, 2), "reason": reason, "at": sim.phase,
        **({"pnl": round(pnl, 2)} if pnl is not None else {}),
    })


def _mark_contrib(sim: _Sim, date: pd.Timestamp, closes: pd.Series) -> None:
    """Each ticker's contribution to the portfolio's P&L at this close: realised P&L of its sells so far plus the
    unrealised P&L of what is still held. Average-cost accounting makes the contributions sum to equity minus
    starting cash, so this is a true breakdown of the shared pot, not a separate pot per stock."""
    for tk in set(sim.realized) | set(sim.positions) | set(sim.income):
        unreal = 0.0
        pos = sim.positions.get(tk)
        if pos is not None:
            px = float(closes.get(tk, np.nan))
            if not math.isnan(px):
                unreal = (px - pos.avg_cost) * pos.qty
        sim.contrib.setdefault(tk, {})[date] = sim.realized.get(tk, 0.0) + unreal + sim.income.get(tk, 0.0)  # dividends are part of what a holding earned


def attribution(sim: _Sim, open_positions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per ticker, largest contribution first: realised, unrealised, dividends received, total, number of sells, wins
    and win rate. The totals add up to the account's profit: price gains plus the cash dividends paid in."""
    unreal = {o["ticker"]: float(o["pnl"]) for o in open_positions}
    out = []
    for tk in set(sim.realized) | set(unreal) | set(sim.income):
        sells = sim.sells.get(tk, [])
        wins = sum(1 for x in sells if x > 0)
        total = sim.realized.get(tk, 0.0) + unreal.get(tk, 0.0) + sim.income.get(tk, 0.0)
        out.append({"ticker": tk, "realized": round(sim.realized.get(tk, 0.0), 2), "unrealized": round(unreal.get(tk, 0.0), 2),
                    "dividends": round(sim.income.get(tk, 0.0), 2), "total": round(total, 2),
                    "sells": len(sells), "wins": wins, "win_rate": round(wins / len(sells), 4) if sells else None})
    return sorted(out, key=lambda a: -a["total"])


def _mark_open(sim: _Sim, date: pd.Timestamp, closes: pd.Series) -> list[dict[str, Any]]:
    """Positions still held at the end of the window, marked at the last close, so the record shows them next to the
    closed trades instead of hiding a losing holding behind an all-winning trade list."""
    out = []
    for tk, pos in sorted(sim.positions.items()):
        px = float(closes.get(tk, np.nan))
        if math.isnan(px):
            px = pos.avg_cost
        out.append({"ticker": tk, "qty": round(pos.qty, 6), "avg_cost": round(pos.avg_cost, 4), "entry_date": str(pos.entry_date.date()),
                    "mark_date": str(date.date()), "mark_price": round(px, 4), "pnl": round((px - pos.avg_cost) * pos.qty, 2)})
    return out


def _simulate_rebalance(bars, all_dates, dates, weights: pd.DataFrame, p: dict[str, Any], cash0: float,
                        dividends: Dividends | None = None, calendar: pd.DatetimeIndex | None = None,
                        state: dict[str, Any] | None = None) -> tuple[pd.Series, list[dict[str, Any]], list[dict[str, Any]], _Sim]:
    sim, carried = _restore(state, cash0)
    # on_change (decisions 114, 117): trade when the weights differ from the ones last traded to, which the account
    # carries. Not "when today's weights differ from yesterday's": a paper record never redoes a day, so a filing that
    # reached the engine a day late would otherwise never be traded. A fresh account has traded to nothing yet.
    on_change = p["rebalance"] == "on_change"
    target: dict[str, float] | None = carried.get("target") if on_change else None
    adopt = on_change and bool(state) and "target" not in carried  # a record saved before targets were stored: it already holds the copy, so it takes today's weights as traded
    rdates = set() if on_change else _rebalance_dates(dates if calendar is None else calendar, p["rebalance"])  # the record's rebalance days, not this run's
    pending: pd.Series | None = pd.Series(carried["weights"], dtype=float) if carried.get("weights") is not None else None  # target weights decided at previous close
    equity: dict[pd.Timestamp, float] = {}
    pos_of = {d: i for i, d in enumerate(all_dates)}
    for t in dates:
        i = pos_of[t]
        _pay_dividends(sim, t, dividends)
        # fill pending orders at today's open
        if pending is not None:
            sim.phase = "open"
            opens = bars.open.loc[t]
            eq_open = sim.value(opens)
            slip = p["slippage_bps"] / 10_000.0
            targets = {k: float(v) for k, v in pending.items() if not math.isnan(float(v))}
            # sells first to free cash: holdings that left the targets, then holdings that shrink
            for tk in [k for k in sim.positions if k not in targets or targets[k] == 0]:
                px = float(opens.get(tk, np.nan))
                if not math.isnan(px) and px > 0:
                    _record(sim, t, tk, "sell", sim.positions[tk].qty, px * (1 - slip), "rebalance: removed")
            for tk, w in sorted(targets.items(), key=lambda kv: kv[1]):
                px = float(opens.get(tk, np.nan))
                if math.isnan(px) or px <= 0:
                    continue
                cur = sim.positions.get(tk)
                cur_qty = cur.qty if cur else 0.0
                tgt_qty = _round_qty(eq_open * w / px, p["fractional"])
                delta = tgt_qty - cur_qty
                if delta < -1e-9 and -delta * px >= eq_open * MIN_REBALANCE_FRAC:
                    _record(sim, t, tk, "sell", -delta, px * (1 - slip), f"rebalance to {w:.1%}")
            for tk, w in sorted(targets.items(), key=lambda kv: -kv[1]):
                px = float(opens.get(tk, np.nan))
                if math.isnan(px) or px <= 0:
                    continue
                cur = sim.positions.get(tk)
                cur_qty = cur.qty if cur else 0.0
                tgt_qty = _round_qty(eq_open * w / px, p["fractional"])
                delta = tgt_qty - cur_qty
                if delta > 1e-9 and delta * px >= eq_open * MIN_REBALANCE_FRAC:
                    cost = delta * px * (1 + slip)
                    if cost > sim.cash:
                        delta = _round_qty(sim.cash / (px * (1 + slip)), p["fractional"])
                    _record(sim, t, tk, "buy", delta, px * (1 + slip), f"rebalance to {w:.1%}")
            pending = None
            sim.phase = "close"
        # decision at close
        decide = t in rdates and t in weights.index
        if on_change and t in weights.index:
            now = weights.loc[t].dropna()
            now = {str(k): float(v) for k, v in now[now > 0].items()}
            if adopt:
                target, adopt = now, False
            decide = target is None or set(now) != set(target) or any(abs(now[k] - target[k]) > 1e-12 for k in now)
            if decide:
                target = now
        if decide:
            row = weights.loc[t].dropna()
            row = row[row > 0]
            if p["fill"] == "same_close":
                pending = row
                # execute immediately at close by treating close as the fill price
                closes = bars.close.loc[t]
                eq = sim.value(closes)
                slip = p["slippage_bps"] / 10_000.0
                for tk in [k for k in sim.positions if k not in row.index]:
                    px = float(closes.get(tk, np.nan))
                    if not math.isnan(px) and px > 0:
                        _record(sim, t, tk, "sell", sim.positions[tk].qty, px * (1 - slip), "rebalance: removed")
                buys: list[tuple[str, float, float, float]] = []
                for tk, w in row.items():
                    px = float(closes.get(tk, np.nan))
                    if math.isnan(px) or px <= 0:
                        continue
                    cur_qty = sim.positions[tk].qty if tk in sim.positions else 0.0
                    delta = _round_qty(eq * float(w) / px, p["fractional"]) - cur_qty
                    if delta > 0:  # a buy pays the price penalty out of the same slice, so the target never overspends the cash
                        delta = _round_qty(eq * float(w) / (px * (1 + slip)), p["fractional"]) - cur_qty
                    if abs(delta) * px < eq * MIN_REBALANCE_FRAC:
                        continue
                    if delta > 1e-9:
                        buys.append((tk, float(w), delta, px))
                    elif delta < -1e-9:
                        _record(sim, t, tk, "sell", -delta, px * (1 - slip), f"rebalance to {float(w):.1%}")
                for tk, w, delta, px in sorted(buys, key=lambda b: -b[1]):  # after every sell, and never past the cash on hand
                    if delta * px * (1 + slip) > sim.cash:
                        delta = _round_qty(max(sim.cash, 0.0) / (px * (1 + slip)), p["fractional"])
                    _record(sim, t, tk, "buy", delta, px * (1 + slip), f"rebalance to {w:.1%}")
                pending = None
            else:
                pending = row
        equity[t] = sim.value(bars.close.loc[t])
        _mark_contrib(sim, t, bars.close.loc[t])
    _snapshot(sim, {"weights": None if pending is None else {str(k): float(v) for k, v in pending.items()}, **({"target": target} if on_change else {})})
    return pd.Series(equity, name="equity"), sim.trades, _mark_open(sim, dates[-1], bars.close.loc[dates[-1]]), sim


def _buy_budget(p: dict[str, Any], equity_now: float, cash0: float) -> float:
    """What one buy may spend before the cash on hand caps it (execution.entry_exit `sizing`):
    equal_slice: an equal slice of the current portfolio value, so gains are reinvested;
    fixed_cash:  `cash_per_trade` dollars, or an equal slice of the starting cash when it is not set;
    initial_slice: an equal slice of the starting cash, so gains accumulate as cash and are never put back to work."""
    max_pos = max(1, int(p["max_positions"]))
    sizing = p.get("sizing") or "equal_slice"
    if sizing == "fixed_cash":
        amt = p.get("cash_per_trade")
        return float(amt) if amt else cash0 * p["gross"] / max_pos
    if sizing == "initial_slice":
        return cash0 * p["gross"] / max_pos
    return equity_now * p["gross"] / max_pos


OPEN_PARAMS = ("fill", "slippage_bps", "max_positions", "gross", "sizing", "cash_per_trade", "fractional", "exit_next_open", "exit_same_close",
               "gap_below", "gap_above")


def _open_entry_exit(sim: _Sim, t: pd.Timestamp, opens: pd.Series, prev_closes: pd.Series | None, pending: list[tuple[str, str, str]],
                     p: dict[str, Any], cash0: float) -> None:
    """Everything execution.entry_exit does at a day's open: overnight-only holdings are sold, then the orders decided
    at the previous close are filled, sells before buys. A buy with a gap condition (`gap_below`, `gap_above`) is made
    only when the open stands that far from the previous close, and is dropped otherwise. One function, so the live
    picture of a session in progress makes the same trades the record will."""
    slip = p["slippage_bps"] / 10_000.0
    max_pos = int(p["max_positions"])
    sim.phase = "open"
    # overnight-only rules: everything bought before today is sold at today's open, before any other fill
    if p.get("exit_next_open"):
        for tk, pos in list(sim.positions.items()):
            px = float(opens.get(tk, np.nan))
            if pos.entry_date < t and not math.isnan(px):
                _record(sim, t, tk, "sell", pos.qty, px * (1 - slip), f"exit: next open {px / pos.avg_cost - 1:+.1%}")
    sells = [o for o in pending if o[1] == "sell"]
    buys = [o for o in pending if o[1] == "buy"]
    for tk, _, reason in sells:
        if tk in sim.positions:
            px = float(opens.get(tk, np.nan))
            if not math.isnan(px):
                _record(sim, t, tk, "sell", sim.positions[tk].qty, px * (1 - slip), reason)
    if buys:
        below = abs(float(p["gap_below"])) if p.get("gap_below") else None
        above = abs(float(p["gap_above"])) if p.get("gap_above") else None
        slot_value = _buy_budget(p, sim.value(opens), cash0)
        for tk, _, reason in buys:
            if len(sim.positions) >= max_pos or tk in sim.positions:
                continue
            px = float(opens.get(tk, np.nan))
            if math.isnan(px) or px <= 0:
                continue
            if below is not None or above is not None:
                prev = float(prev_closes.get(tk, np.nan)) if prev_closes is not None else np.nan
                if math.isnan(prev) or prev <= 0:
                    continue  # no previous close to measure the gap from: no trade
                gap = px / prev - 1.0
                if (below is not None and gap > -below) or (above is not None and gap < above):
                    continue  # it did not open far enough from yesterday's close: the order is dropped
                reason = f"{reason}, opened {gap:+.1%} from the previous close"
            spend = min(slot_value, sim.cash)
            qty = _round_qty(spend / (px * (1 + slip)), p["fractional"])
            if qty > 0:
                _record(sim, t, tk, "buy", qty, px * (1 + slip), reason)
    sim.phase = "close"


def apply_open_orders(cash: float, holdings: list[dict[str, Any]], pending_orders: dict[str, Any], opens: dict[str, float],
                      prev_closes: dict[str, float], day: str) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
    """A paper account at a session's open: `cash` and `holdings` (a receipt's `open_positions`) as they stood at the
    previous close, the receipt's `pending_orders`, and the opening prices. Returns the cash and {ticker: quantity}
    after the open, and the trades made, by the same code the backtest runs. Used for the live picture of a session
    whose record is not written yet."""
    sim = _Sim(cash=float(cash))
    for o in holdings:
        sim.positions[o["ticker"]] = _Position(qty=float(o["qty"]), avg_cost=float(o["avg_cost"]), entry_date=pd.Timestamp(o["entry_date"]),
                                               peak=float(o["mark_price"]))
    orders = [(o["ticker"], o["side"], o["reason"]) for o in pending_orders.get("orders") or []]
    _open_entry_exit(sim, pd.Timestamp(day), pd.Series(opens, dtype=float), pd.Series(prev_closes, dtype=float), orders,
                     pending_orders["params"], float(pending_orders["initial_cash"]))
    return sim.cash, {tk: pos.qty for tk, pos in sim.positions.items()}, sim.trades


def _simulate_entry_exit(bars, all_dates, dates, entry: pd.DataFrame | None, exit_: pd.DataFrame | None, p: dict[str, Any], cash0: float,
                         dividends: Dividends | None = None, calendar: pd.DatetimeIndex | None = None,
                         state: dict[str, Any] | None = None) -> tuple[pd.Series, list[dict[str, Any]], list[dict[str, Any]], _Sim]:
    if entry is None:
        raise ValueError("execution.entry_exit needs an 'entry' input")
    sim, carried = _restore(state, cash0)
    pending: list[tuple[str, str, str]] = [tuple(o) for o in carried.get("orders") or []]  # (ticker, side, reason) decided at previous close
    equity: dict[pd.Timestamp, float] = {}
    pos_of = {d: i for i, d in enumerate(all_dates)}
    slip = p["slippage_bps"] / 10_000.0
    max_pos = int(p["max_positions"])
    exit_next_open = bool(p.get("exit_next_open"))
    exit_same_close = bool(p.get("exit_same_close"))
    trail = p.get("trailing_stop")
    # the size is what counts: a stop of 0.05 and of -0.05 both sell at a 5% loss, a target of either sign at that gain
    take_profit = abs(float(p["take_profit"])) if p.get("take_profit") else None
    stop_loss = -abs(float(p["stop_loss"])) if p.get("stop_loss") else None
    for t in dates:
        i = pos_of[t]
        _pay_dividends(sim, t, dividends)
        _open_entry_exit(sim, t, bars.open.loc[t], bars.close.loc[all_dates[i - 1]] if i > 0 else None, pending, p, cash0)
        pending = []
        # decisions at close
        closes = bars.close.loc[t]
        # day trades: whatever was bought at this morning's open is sold at this close, before anything else is decided,
        # so its slot is free for tonight's signals and nothing is held overnight
        if exit_same_close:
            for tk, pos in list(sim.positions.items()):
                px = float(closes.get(tk, np.nan))
                if not math.isnan(px) and px > 0:
                    _record(sim, t, tk, "sell", pos.qty, px * (1 - slip), f"exit: same-day close {px / pos.avg_cost - 1:+.1%}")
        to_sell: list[tuple[str, str, str]] = []
        for tk, pos in list(sim.positions.items()):
            px = float(closes.get(tk, np.nan))
            if math.isnan(px):
                continue
            ret = px / pos.avg_cost - 1.0
            pos.peak = max(pos.peak, px)
            from_peak = px / pos.peak - 1.0
            held = i - (pos_of[pos.entry_date] if pos.entry_date in pos_of else int(all_dates.searchsorted(pos.entry_date)))
            reason = None
            if exit_ is not None and t in exit_.index and tk in exit_.columns and bool(exit_.at[t, tk]):
                reason = "exit: signal"
            elif take_profit is not None and ret >= take_profit:
                reason = f"exit: take profit {ret:+.1%}"
            elif stop_loss is not None and ret <= stop_loss:
                reason = f"exit: stop loss {ret:+.1%}"
            elif trail is not None and from_peak <= -float(trail):
                reason = f"exit: trailing stop {from_peak:+.1%} from its high ({ret:+.1%} overall)"
            elif p.get("max_hold_days") is not None and held >= p["max_hold_days"]:
                reason = f"exit: held {held} days"
            if reason:
                to_sell.append((tk, "sell", reason))
        selling = {o[0] for o in to_sell}
        free = max_pos - (len(sim.positions) - len(selling))
        to_buy: list[tuple[str, str, str]] = []
        if free > 0 and t in entry.index:
            row = entry.loc[t]
            candidates = [tk for tk, v in row.items() if bool(v) and tk not in sim.positions]
            for tk in sorted(candidates)[:free]:
                to_buy.append((tk, "buy", "entry: signal true"))
        if p["fill"] == "same_close":
            for tk, _, reason in to_sell:
                _record(sim, t, tk, "sell", sim.positions[tk].qty, float(closes[tk]) * (1 - slip), reason)
            eq = sim.value(closes)
            for tk, _, reason in to_buy:
                px = float(closes.get(tk, np.nan))
                if math.isnan(px) or len(sim.positions) >= max_pos:
                    continue
                spend = min(_buy_budget(p, eq, cash0), sim.cash)
                qty = _round_qty(spend / (px * (1 + slip)), p["fractional"])
                _record(sim, t, tk, "buy", qty, px * (1 + slip), reason)
        else:
            pending = to_sell + to_buy
        equity[t] = sim.value(closes)
        _mark_contrib(sim, t, closes)
    if p["fill"] == "next_open" or exit_next_open:
        # what the next open will do, as far as the last close knows: the live picture of the next session starts from it
        sim.pending_orders = {"orders": [{"ticker": tk, "side": side, "reason": reason} for tk, side, reason in pending],
                              "params": {k: p.get(k) for k in OPEN_PARAMS}, "initial_cash": cash0}
    _snapshot(sim, {"orders": [list(o) for o in pending]})
    return pd.Series(equity, name="equity"), sim.trades, _mark_open(sim, dates[-1], bars.close.loc[dates[-1]]), sim


# ---------------------------------------------------------------- previews


def _downsample(sr: pd.Series, n: int = PREVIEW_POINTS) -> pd.Series:
    if len(sr) <= n:
        return sr
    idx = np.linspace(0, len(sr) - 1, n, dtype=int)
    return sr.iloc[idx]


def _node_previews(s: Strategy, ev: EvalResult, sim_dates: pd.DatetimeIndex) -> dict[str, Any]:
    from remix_backtest.graph.validate import node_io

    out: dict[str, Any] = {}
    for n in s.nodes:
        val = ev.outputs.get(n.id)
        try:
            _, otype = node_io(n.op, n.params)
        except ValueError:
            continue
        if otype == DataType.ORDERS or val is None:
            continue
        if otype in (DataType.PANEL, DataType.WEIGHTS) and isinstance(val, pd.DataFrame):
            sr = val.reindex(sim_dates).sum(axis=1) if otype == DataType.WEIGHTS else val.reindex(sim_dates).mean(axis=1)
            kind = "sum_weights" if otype == DataType.WEIGHTS else "mean_across_tickers"
        elif otype == DataType.MASK and isinstance(val, pd.DataFrame):
            sr = val.reindex(sim_dates).fillna(False).astype(bool).sum(axis=1).astype(float)
            kind = "count_true"
        elif otype == DataType.SERIES and isinstance(val, pd.Series):
            sr = val.reindex(sim_dates)
            kind = "series"
        elif otype == DataType.SCALAR:
            sr = pd.Series(float(val), index=sim_dates)
            kind = "scalar"
        else:
            continue
        sr = _downsample(sr)
        out[n.id] = {
            "type": otype.value,
            "preview_kind": kind,
            "preview": [{"date": str(d.date()), "value": (None if pd.isna(v) else round(float(v), 6))} for d, v in sr.items()],
        }
    return out

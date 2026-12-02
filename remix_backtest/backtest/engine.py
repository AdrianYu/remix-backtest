"""Daily backtests.

Evaluates the graph once (vectorized, cached per node), then hands the execution node's rule to the simulation
core (remix_backtest.core), which walks the days:

- decision at the close of day t using outputs[t]
- fills at the next day's open (`fill=next_open`) or at the same close
- slippage in basis points, optional whole-share rounding
- three styles (remix_backtest.backtest.rules): rebalance-to-weights on a schedule, entry/exit positions with
  take-profit, stop-loss and max-hold evaluated at the close, and recurring purchases

The output (the receipt) is described in docs/receipt.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from remix_backtest.backtest.benchmarks import benchmark_label
from remix_backtest.backtest.metrics import summarize, twr_index
from remix_backtest.backtest.receipts import RECEIPTS, ReceiptStore
from remix_backtest.backtest.robustness import walk_forward
from remix_backtest.backtest.rules import Accumulate, EntryExit, Rebalance, open_orders
from remix_backtest.core import Account, Broker, Clock, Position, PricePenalty, instrument, run
from remix_backtest.data.provider import Bars, DataProvider

STALE_AFTER_BDAYS = 5  # a held series that ends this many business days before the benchmark has stopped trading
from remix_backtest.graph.compile import EvalResult, NodeCache, evaluate
from remix_backtest.operators import REGISTRY, EvalContext
from remix_backtest.schema import DataType, Strategy

WARMUP_DAYS = 400  # calendar days fetched before `start` so lookbacks are populated
PREVIEW_POINTS = 400


@dataclass
class BacktestParams:
    start: str
    end: str
    initial_cash: float = 10_000.0
    benchmark: str | None = "SPY"


ENGINE_REV = 5
"""Raise this when a change alters the numbers a backtest produces. A published card records the revision that verified
it, and the library verifies it again, on the same period, when the two differ (Library.reverify_stale).
5 (Dec 2, 2026): a buy worth less than half a cent is not made (after a buy that spent all the cash, the arithmetic's
  remainder used to "buy" a vanishing quantity that took a slot); a holding with no price on a day is valued at the last
  price seen for it in its contribution and among the open positions too, as it already was in the account's value, and
  a zero price counts as no price there and when exits are judged; the last price seen includes a day's open; recurring
  purchases at the next open no longer lose a scheduled day's buys when a holding being sold has no close.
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


def dividend_records(provider: DataProvider, tickers: list[str], dates: pd.DatetimeIndex, start: str, end: str) -> tuple[Dividends, str]:
    """The provider's cash dividends placed on the trading calendar, and what a receipt may say about them:
    "paid" (they were asked for and are in the run), "none" (the source keeps no dividend records), or "unavailable"
    (the source was asked and did not answer, so the run paid none and says so). An ex-date that is not a day in
    `dates` (a day the strategy's calendar skips) pays on the next day that is."""
    if not hasattr(provider, "get_dividends"):
        return {}, "none"
    kept = "paid" if getattr(provider, "history", True) is not None else "none"
    if not len(dates):
        return {}, kept
    try:
        found = provider.get_dividends(tickers, start, end)
    except Exception:  # noqa: BLE001 - missing dividend records must never stop a backtest; the receipt says they are missing
        return {}, "unavailable"
    out: Dividends = {}
    for tk, df in (found or {}).items():
        for d, amount in zip(pd.to_datetime(df["date"]), df["amount"].astype(float)):
            i = int(dates.searchsorted(d))
            if i < len(dates) and amount > 0:
                day = out.setdefault(dates[i], {})
                day[tk] = day.get(tk, 0.0) + float(amount)
    return out, ("paid" if out else kept)


def dividend_calendar(provider: DataProvider, tickers: list[str], dates: pd.DatetimeIndex, start: str, end: str) -> Dividends:
    """Trading day -> {ticker: dollars per share} (see `dividend_records`). Empty when the provider has no dividend records."""
    return dividend_records(provider, tickers, dates, start, end)[0]


DIVIDENDS_UNAVAILABLE = ("DIVIDENDS_UNAVAILABLE: the data source did not answer when it was asked for dividends, so none were paid in this run; "
                         "the return of anything that pays dividends is understated.")


def not_tradable_notes(account: Account) -> list[str]:
    """One warning for each ticker a rule tried to buy and could not."""
    return [f"NOT_TRADABLE: {tk} was never bought: {why}." for tk, why in sorted(account.refused.items())]


def stamp(revision: int, tickers: list[str], account: Account) -> dict[str, Any]:
    """What every receipt says about how it was made: the format of the receipt, the engine that computed it (package,
    version, the commit it was installed from when that is known, and the revision of its arithmetic), what each ticker
    is, and each cost the account paid, in dollars."""
    from remix_backtest import build_info

    return {"receipt_version": 2, "engine": {**build_info(), "revision": revision},
            "instruments": {tk: instrument(tk).as_dict() for tk in tickers},
            "costs": {name: round(amount, 2) for name, amount in account.costs.items()}}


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
    dividends, dividends_status = dividend_records(provider, fetch, bars.dates, fetch_start, params.end)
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

    clock = Clock.daily(bars)

    def simulate(dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex | None = None, state: dict[str, Any] | None = None):
        """The record over `dates` (consecutive days of the bars). `calendar`: every day of the record, when `dates` is
        only its latest part; `state`: the account those days start from (a record carried on)."""
        account, carried = Account.restore(state, params.initial_cash)
        broker = Broker(account, PricePenalty(exec_params["slippage_bps"]), exec_params["fractional"])
        record_days = dates if calendar is None else calendar
        if exec_node.op == "execution.rebalance":
            rule = Rebalance(clock, account, broker, exec_inputs["weights"], exec_params, record_days, carried, resumed=bool(state))
        elif exec_node.op == "execution.accumulate":
            rule = Accumulate(clock, account, broker, exec_inputs["weights"], exec_inputs.get("scale"), exec_inputs.get("sell"), exec_params, dates,
                              record_days, carried)
        else:
            rule = EntryExit(clock, account, broker, exec_inputs.get("entry"), exec_inputs.get("exit"), exec_params, params.initial_cash, carried)
        first, last = int(all_dates.get_loc(dates[0])), int(all_dates.get_loc(dates[-1]))
        if last - first + 1 != len(dates):
            raise ValueError("the days to simulate must be consecutive days of the price history")
        equity = run(clock, rule, account, first, last, dividends=dividends)
        account.snapshot(rule.pending())
        return pd.Series(equity, name="equity"), account.trades, account.open_positions(dates[-1], clock.close(last)), account

    if dividends_status == "unavailable":
        extra_warnings.append(DIVIDENDS_UNAVAILABLE)
    if carry is not None:
        out = _carry_on(s, bars, sim_dates, simulate, dividends, params, ev, carry)
        out["warnings"] += [w for w in extra_warnings if w == DIVIDENDS_UNAVAILABLE]
        out["dividends_status"] = dividends_status
        return out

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
                   # "paid": cash dividends were paid on their ex-dates and the benchmark reinvested its own. "none": the data source has no
                   # dividend records. "unavailable": it was asked and did not answer, so none were paid.
                   "dividends": dividends_status},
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
        "attribution": sim.attribution(open_positions),
        "contribution": {tk: [{"date": str(d.date()), "pnl": round(v, 2)} for d, v in sorted(series.items())] for tk, series in sim.contrib.items()},
        "node_outputs": _node_previews(s, ev, sim_dates),
        "robustness": {"walk_forward": wf, "backtest_iterations": iterations},
        "warnings": list(ev.warnings) + extra_warnings + not_tradable_notes(sim),
        "cache": {"hits": cache.hits, "misses": cache.misses} if cache else None,
        **stamp(ENGINE_REV, tickers, sim),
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
        "warnings": out["warnings"] + not_tradable_notes(sim),
        "node_outputs": _node_previews(s, ev, sim_dates),
        # the benchmark's closes on the new days and its dividends, for the record's own benchmark line
        "closes": ({str(d.date()): float(bars.close.at[d, params.benchmark]) for d in new} if params.benchmark and params.benchmark in bars.close.columns else {}),
        "benchmark_dividends": {str(d.date()): float(day[params.benchmark]) for d, day in dividends.items() if params.benchmark and params.benchmark in day and d in new},
    })
    return out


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


def apply_open_orders(cash: float, holdings: list[dict[str, Any]], pending_orders: dict[str, Any], opens: dict[str, float],
                      prev_closes: dict[str, float], day: str) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
    """A paper account at a session's open: `cash` and `holdings` (a receipt's `open_positions`) as they stood at the
    previous close, the receipt's `pending_orders`, and the opening prices. Returns the cash and {ticker: quantity}
    after the open, and the trades made, by the same code the backtest runs. Used for the live picture of a session
    whose record is not written yet."""
    account = Account(cash=float(cash), phase="open")
    for o in holdings:
        account.positions[o["ticker"]] = Position(qty=float(o["qty"]), avg_cost=float(o["avg_cost"]), entry_date=pd.Timestamp(o["entry_date"]),
                                                  peak=float(o["mark_price"]))
        account.last_px[o["ticker"]] = float(o["mark_price"])  # the price the record last valued it at
    p = pending_orders["params"]
    orders = [(o["ticker"], o["side"], o["reason"]) for o in pending_orders.get("orders") or []]
    open_orders(account, Broker(account, PricePenalty(p["slippage_bps"]), p["fractional"]), pd.Timestamp(day), pd.Series(opens, dtype=float),
                pd.Series(prev_closes, dtype=float), orders, p, float(pending_orders["initial_cash"]))
    return account.cash, {tk: pos.qty for tk, pos in account.positions.items()}, account.trades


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

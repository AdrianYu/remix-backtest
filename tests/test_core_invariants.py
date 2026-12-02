"""Properties every record must have, checked from outside the engine.

Each receipt of a sample of made-up cases (tests/matching.py: every execution style, prices with holes in them, cash
dividends) is replayed in a ledger written here: a dict of quantities and a cash number, built only from the
receipt's `trades`, `dividends` and `cash_flows` and the provider's opening and closing prices. The replay keeps its
own "last price seen" for each holding, so a day on which a holding has no close is checked too: every day of every
record is. The engine's own account is never used. Each test then states one property the replay must agree with.

The listed values are rounded (quantities to 6 places, prices to 4, values and dividends to cents), so each check
allows exactly the error those roundings can add up to, and no more.

The default run is a sample; set REMIX_MATCH_CASES to run that many cases of each kind.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from matching import daily_case, intraday_case
from remix_backtest.backtest import run_backtest
from remix_backtest.backtest.intraday import warmup_days
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.operators import REGISTRY

N = int(os.environ.get("REMIX_MATCH_CASES", "0"))
DAILY, FIVE_MINUTE = N or 40, N or 12

QTY = 5e-7     # the most rounding a quantity to 6 places can change it by
PX = 5e-5      # ... a price to 4 places
CENT = 0.005   # ... a dollar value to cents
MIN_BUY = 0.005  # dollars: a buy worth less than half a cent is not made (docs: "When and at what price a trade fills")
WARMUP = 400   # calendar days of daily bars fetched before `start` (docs: "The steps of a daily backtest")


def minutes(text: str) -> int:
    h, m = text.split(":")
    return int(h) * 60 + int(m)


# ---------------------------------------------------------------- the cases, run once each


@lru_cache(maxsize=None)
def case_of(kind: str, seed: int):
    return daily_case(seed) if kind == "daily" else intraday_case(seed)


@lru_cache(maxsize=None)
def receipt_of(kind: str, seed: int) -> dict[str, Any] | None:
    case = case_of(kind, seed)
    try:
        return run_backtest(case.strategy, case.provider, case.params, receipts=ReceiptStore(), iterations=1)
    except Exception:  # noqa: BLE001 - a case the engine refuses (an invalid combination of params) has no record to check
        return None


def exec_params(kind: str, seed: int) -> tuple[str, dict[str, Any]]:
    node = case_of(kind, seed).strategy.node_map()["x"]
    return node.op, REGISTRY.get(node.op).resolve_params(node.params)


def traded_tickers(r: dict[str, Any]) -> list[str]:
    return sorted({t["ticker"] for t in r["trades"]} | {d["ticker"] for d in r["dividends"]})


def priced(x: float) -> bool:
    """A price something can be valued or traded at: not missing, zero or negative."""
    return x == x and x > 0


@lru_cache(maxsize=None)
def bars_of(kind: str, seed: int) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame]:
    """The bars the record was simulated on, and each traded ticker's opens and closes on them, fetched from the case's
    provider over the same window the engine reads (the holes in the made-up prices depend on the window). A daily
    record has one bar per equity point; a five-minute one has every bar of every day but the first, which only starts
    the record. A missing price stays missing."""
    case, r = case_of(kind, seed), receipt_of(kind, seed)
    tickers = traded_tickers(r)
    days = pd.DatetimeIndex([pd.Timestamp(e["date"]) for e in r["equity"]])
    if kind == "daily":
        fetch_start = (pd.Timestamp(case.params.start) - pd.Timedelta(days=WARMUP)).strftime("%Y-%m-%d")
        got = {t: case.provider.get_bars([t], fetch_start, case.params.end) for t in tickers}
        opens = pd.DataFrame({t: b.open[t] for t, b in got.items()}, index=days, dtype=float) if got else pd.DataFrame(index=days)
        closes = pd.DataFrame({t: b.close[t] for t, b in got.items()}, index=days, dtype=float) if got else pd.DataFrame(index=days)
        return days, opens.reindex(days), closes.reindex(days)
    fetch_start = (pd.Timestamp(case.params.start) - pd.Timedelta(days=warmup_days(case.strategy))).strftime("%Y-%m-%d")
    all_tickers = [t for n in case.strategy.nodes if n.op == "universe.static" for t in n.params["tickers"]]
    bars = case.provider.get_intraday_bars(all_tickers, fetch_start, case.params.end)
    keep = bars.dates[bars.dates.normalize().isin(days[1:])]
    return keep, bars.open.loc[keep, tickers], bars.close.loc[keep, tickers]


def day_closes(kind: str, seed: int) -> pd.DataFrame:
    """Each traded ticker's close at the last bar of each simulated day."""
    index, _, closes = bars_of(kind, seed)
    last = closes.groupby(index.normalize()).tail(1)
    last.index = last.index.normalize()
    return last


def bar_of(kind: str, t: dict) -> pd.Timestamp:
    """The bar a listed trade was made in. A five-minute trade's time is the start of its bar, except the sale at the
    end of the day, whose time is the end of its bar (docs: receipt.md, `time`)."""
    if kind == "daily":
        return pd.Timestamp(t["date"])
    m = minutes(t["time"]) - (5 if t["reason"].startswith("exit: end of day") else 0)
    return pd.Timestamp(t["date"]) + pd.Timedelta(minutes=m)


# ---------------------------------------------------------------- the replay


PROPERTIES = ("cash", "holdings", "sells", "values", "dust", "pnl", "dividends", "order", "equity", "contribution", "open_positions")


@lru_cache(maxsize=None)
def replay(kind: str, seed: int) -> dict[str, Any]:
    """Walk the record bar by bar in the order a bar runs (docs: "Each day runs in this order"): dividends to the shares
    held coming into the day, the bar's open seen, the fills at the open, the day's new money, the trades at the close
    (or inside the bar), the bar's close seen. Collect every disagreement, by property, and the ledger's state for the
    checks made after it.

    A holding with no price at a close is valued at the last price seen for it since it was bought (docs: "The
    calendar"): a bar's open, then its close, and to begin with the market price of the buy, which is recovered from
    the listed trade (the listed price less the penalty). The replay keeps that price itself, from the provider's bars."""
    r = receipt_of(kind, seed)
    _, p = exec_params(kind, seed)
    rate = p["slippage_bps"] / 10_000
    index, opens, closes = bars_of(kind, seed)
    bad: dict[str, list[str]] = {p_: [] for p_ in PROPERTIES}

    def flag(prop: str, msg: str) -> None:
        if len(bad[prop]) < 5:
            bad[prop].append(msg)

    cash0 = float(r["params"]["initial_cash"])
    cash, slack = cash0, 0.0                                # `slack`: the most the rounded values can have moved the cash
    qty: dict[str, float] = defaultdict(float)
    qerr: dict[str, float] = defaultdict(float)             # rounding carried by a holding's quantity
    basis: dict[str, float] = defaultdict(float)            # dollars paid for what is held, at average cost
    berr: dict[str, float] = defaultdict(float)
    seen: dict[str, float] = {}                             # the last price seen for each holding since it was bought
    seen_err: dict[str, float] = {}                         # per share: how far that price can be off (only a recovered one)
    sold_pnl: dict[str, float] = defaultdict(float)
    nsold: dict[str, int] = defaultdict(int)
    paid: dict[str, float] = defaultdict(float)
    npaid: dict[str, int] = defaultdict(int)
    bar_set = set(index)
    trades_at: dict[pd.Timestamp, list[dict]] = defaultdict(list)
    for t in r["trades"]:
        b = bar_of(kind, t)
        if b not in bar_set:
            flag("order", f"{t}: made in a bar that was not simulated")
        trades_at[b].append(t)
    divs_by_day: dict[str, list[dict]] = defaultdict(list)
    for d in r["dividends"]:
        divs_by_day[d["date"]].append(d)
    flows = defaultdict(float)
    for f in r["cash_flows"]:
        flows[f["date"]] += f["amount"]
    contrib: dict[str, dict[str, float]] = defaultdict(dict)  # day -> ticker -> listed contribution
    for tk, series in r["contribution"].items():
        for pt in series:
            contrib[pt["date"]][tk] = float(pt["pnl"])
    equity = {e["date"]: float(e["equity"]) for e in r["equity"]}
    held_after_trades: list[tuple[str, dict[str, float]]] = []   # (day, holdings) after each trade
    held_at_close: dict[str, dict[str, float]] = {}
    checked: set[str] = set()
    put_in = cash0
    end_px: dict[str, tuple[float, float]] = {}

    def held() -> dict[str, float]:
        return {k: x for k, x in qty.items() if x > qerr[k] + 1e-9}

    def market(t: dict) -> tuple[float, float]:
        """The market price a listed trade was made at, and how far it can be off: from the listed price, or from the
        value over the quantity when that is the more precise of the two."""
        q, px, v = float(t["qty"]), float(t["price"]), float(t["value"])
        e_price, e_value = PX, (CENT + QTY * px) / q
        est, err = (px, e_price) if e_price <= e_value else (v / q, e_value)
        k = (1 + rate) if t["side"] == "buy" else (1 - rate)
        return est / k, err / k

    def apply(t: dict) -> None:
        nonlocal cash, slack
        tk, q, px, v = t["ticker"], float(t["qty"]), float(t["price"]), float(t["value"])
        if abs(v - q * px) > CENT + PX * q + QTY * px + 1e-9:
            flag("values", f"{t}: value is not qty x price")
        if not q > 0 or q * px < MIN_BUY - (PX * q + QTY * px) - 1e-12:
            flag("dust", f"{t}: a trade of {q} shares worth {q * px:.6f}")
        if t["side"] == "buy":
            if "pnl" in t:
                flag("pnl", f"{t}: a buy carries a pnl")
            qty[tk] += q
            qerr[tk] += QTY
            basis[tk] += v
            berr[tk] += CENT
            cash -= v
            slack += CENT
            if cash < -slack - 1e-9:
                flag("cash", f"{t}: cash {cash:.4f} after the buy")
            seen[tk], seen_err[tk] = market(t)
        else:
            had = qty[tk]
            if had <= qerr[tk] + 1e-9:
                flag("sells", f"{t}: sells {tk}, which is not held")
            elif q > had + qerr[tk] + QTY + 1e-9:
                flag("sells", f"{t}: sells {q}, more than the {had} held")
            if had > qerr[tk] + 1e-9:
                avg = basis[tk] / had
                expected = v - avg * q
                tol = 2 * CENT + berr[tk] * min(q / had, 1.0) + avg * (q * qerr[tk] / had + QTY) + 1e-9
                if "pnl" not in t or abs(float(t["pnl"]) - expected) > tol:
                    flag("pnl", f"{t}: pnl {t.get('pnl')}, replay gives {expected:.4f} (average cost {avg:.4f})")
                basis[tk] -= basis[tk] * min(q / had, 1.0)
            sold_pnl[tk] += float(t.get("pnl", 0.0))
            nsold[tk] += 1
            qty[tk] -= q
            qerr[tk] += QTY
            if abs(qty[tk]) <= qerr[tk] + 1e-9:  # sold in full: nothing about it is remembered for the next time it is held
                qty[tk], qerr[tk], basis[tk], berr[tk] = 0.0, 0.0, 0.0, 0.0
                seen.pop(tk, None)
                seen_err.pop(tk, None)
            else:
                seen[tk], seen_err[tk] = market(t)
            if qty[tk] < -qerr[tk] - 1e-9:
                flag("holdings", f"{t}: leaves {qty[tk]} of {tk}")
            cash += v
            slack += CENT
        held_after_trades.append((t["date"], held()))

    def observe(row: pd.Series) -> None:
        for k in held():
            x = float(row.get(k, math.nan))
            if priced(x):
                seen[k], seen_err[k] = x, 0.0

    def close_the_day(day: str, row: pd.Series) -> None:
        """The day's equity point, its contributions and (on the last day) the open positions, against the replay."""
        nonlocal prev
        h = held()
        held_at_close[day] = h
        value, price_err = cash, 0.0
        for k, x in h.items():
            c = float(row.get(k, math.nan))
            if priced(c):
                px = c
            else:
                px = seen.get(k, basis[k] / x)
                price_err += x * seen_err.get(k, 0.0)
            end_px[k] = (px, seen_err.get(k, 0.0) if not priced(c) else 0.0)
            value += x * px
        qty_err = sum(qerr[k] * end_px[k][0] for k in h)
        tol = slack + qty_err + price_err + CENT + 1e-6
        checked.add(day)
        if abs(equity[day] - value) > tol:
            flag("equity", f"{day}: equity {equity[day]}, replay gives {value:.4f} (cash {cash:.4f}, holdings {h})")
        # The bound above grows with every trade. The day's change is held to a bound of its own day's roundings, so a
        # small error on one day of a long record is not lost in the slack of all the days before it.
        if prev is not None:
            p_eq, p_value, p_px, p_err, p_price_err, p_events = prev
            moved = 0.0
            for k, e in p_err.items():
                now = end_px[k][0] if k in h else math.nan
                moved += e * (abs(now - p_px[k]) if now == now else p_px[k])
            moved += sum((qerr[k] - p_err.get(k, 0.0)) * end_px[k][0] for k in h)
            day_tol = 2 * CENT + CENT * (events - p_events) + moved + price_err + p_price_err + 1e-6
            if abs((equity[day] - p_eq) - (value - p_value)) > day_tol:
                flag("equity", f"{day}: equity moved {equity[day] - p_eq:.4f} from the day before, the replay {value - p_value:.4f}")
        prev = (equity[day], value, {k: end_px[k][0] for k in h}, {k: qerr[k] for k in h}, price_err, events)
        # each ticker's contribution: realised so far + (price - average cost) x shares held + dividends so far
        listed = contrib.get(day, {})
        for k in set(listed) | set(h) | set(nsold) | set(npaid):
            if k not in listed:
                flag("contribution", f"{day}: no contribution listed for {k}")
                continue
            x = h.get(k, 0.0)
            unreal = (end_px[k][0] - basis[k] / x) * x if x else 0.0
            want = sold_pnl.get(k, 0.0) + unreal + paid.get(k, 0.0)
            tol = CENT * (1 + nsold[k] + npaid[k]) + berr[k] + x * end_px.get(k, (0.0, 0.0))[1] + qerr[k] * end_px.get(k, (0.0, 0.0))[0] + 1e-6
            if abs(listed[k] - want) > tol:
                flag("contribution", f"{day}: {k} contributes {listed[k]}, the replay {want:.4f}")
        # they add up to the profit so far: the account's value less the money put in
        if abs(sum(listed.values()) - (equity[day] - put_in)) > CENT * (len(listed) + 1) + 1e-9:
            flag("contribution", f"{day}: contributions sum to {sum(listed.values()):.2f}, the profit is {equity[day] - put_in:.2f}")

    prev: tuple | None = None
    events = 0
    if kind == "5m":  # the first day only starts the record
        first = r["equity"][0]["date"]
        checked.add(first)
        if equity[first] != round(cash0, 2) or contrib.get(first):
            flag("equity", f"{first}: the first day of a five-minute record should be the starting cash and nothing else")
    day_ends = list(index[1:].normalize() != index[:-1].normalize()) + [True]
    last_day = None
    for i, b in enumerate(index):
        day = str(b.date())
        if day != last_day:
            last_day = day
            for d in divs_by_day.get(day, []):
                tk = d["ticker"]
                if abs(float(d["qty"]) - qty[tk]) > qerr[tk] + QTY + 1e-9:
                    flag("dividends", f"{d}: paid on {d['qty']} shares, {qty[tk]} were held coming into the day")
                if abs(float(d["amount"]) - float(d["qty"]) * float(d["per_share"])) > CENT + QTY * float(d["per_share"]) + 5e-7 * float(d["qty"]) + 1e-9:
                    flag("dividends", f"{d}: amount is not qty x per_share")
                cash += float(d["amount"])
                paid[tk] += float(d["amount"])
                npaid[tk] += 1
                slack += CENT
                events += 1
        observe(opens.loc[b])
        here = trades_at.get(b, [])
        events += len(here)
        if kind == "daily":
            phases = [t["at"] for t in here]
            if "open" in phases and any(p_ != "open" for p_ in phases[: max(i_ for i_, p_ in enumerate(phases) if p_ == "open")]):
                flag("order", f"{day}: a fill at the open is listed after a trade at the close: {phases}")
            for t in [t for t in here if t["at"] == "open"]:
                apply(t)
            cash += flows.get(day, 0.0)
            put_in += flows.get(day, 0.0)
            for t in [t for t in here if t["at"] != "open"]:
                apply(t)
        else:
            for t in here:
                apply(t)
        observe(closes.loc[b])
        if day_ends[i]:
            close_the_day(day, closes.loc[b])

    end_held = held()
    ops = {o["ticker"]: o for o in r["open_positions"]}
    if set(ops) != set(end_held):
        flag("open_positions", f"open_positions {sorted(ops)}, the replay holds {sorted(end_held)}")
    for tk, x in end_held.items():
        o = ops.get(tk)
        if o is None:
            continue
        if abs(float(o["qty"]) - x) > qerr[tk] + QTY + 1e-9:
            flag("open_positions", f"{tk}: {o['qty']} listed open, the replay holds {x}")
        avg = basis[tk] / x
        if abs(float(o["avg_cost"]) - avg) > PX + (berr[tk] + avg * qerr[tk]) / x + 1e-9:
            flag("open_positions", f"{tk}: average cost {o['avg_cost']}, the replay gives {avg:.6f}")
        px, err = end_px[tk]
        if abs(float(o["mark_price"]) - px) > PX + err + 1e-9:
            flag("open_positions", f"{tk}: marked at {o['mark_price']}, the replay's last price is {px:.6f}")
        if abs(float(o["pnl"]) - (float(o["mark_price"]) - float(o["avg_cost"])) * float(o["qty"])) > CENT + (PX + PX) * x + QTY * px + 1e-9:
            flag("open_positions", f"{tk}: pnl {o['pnl']} is not (mark - cost) x shares")
    return {"bad": bad, "held_after_trades": held_after_trades, "held_at_close": held_at_close, "sold_pnl": dict(sold_pnl),
            "paid": dict(paid), "checked": checked}


# ---------------------------------------------------------------- the sample

DAILY_SEEDS = [("daily", s) for s in range(DAILY)]
FIVE_MINUTE_SEEDS = [("5m", s) for s in range(FIVE_MINUTE)]
ALL = DAILY_SEEDS + FIVE_MINUTE_SEEDS
ids = [f"{k}-{s}" for k, s in ALL]


def ran(kind: str, seed: int) -> dict[str, Any]:
    r = receipt_of(kind, seed)
    if r is None:
        pytest.skip("the engine refuses this case")
    return r


def no_problems(kind: str, seed: int, prop: str) -> None:
    ran(kind, seed)
    found = replay(kind, seed)["bad"][prop]
    assert not found, f"{case_of(kind, seed)}\n" + "\n".join(found)


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_cash_never_goes_below_zero(kind, seed):
    no_problems(kind, seed, "cash")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_no_holding_goes_negative_and_nothing_is_sold_that_is_not_held(kind, seed):
    no_problems(kind, seed, "holdings")
    no_problems(kind, seed, "sells")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_no_trade_is_worth_less_than_half_a_cent(kind, seed):
    no_problems(kind, seed, "dust")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_what_is_left_at_the_end_is_what_open_positions_lists_at_the_replayed_average_cost(kind, seed):
    no_problems(kind, seed, "open_positions")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_each_trade_is_worth_its_quantity_times_its_price(kind, seed):
    no_problems(kind, seed, "values")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_each_sale_realises_its_price_less_the_replayed_average_cost(kind, seed):
    no_problems(kind, seed, "pnl")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_dividends_are_paid_on_the_shares_held_coming_into_the_day(kind, seed):
    no_problems(kind, seed, "dividends")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_a_days_fills_at_the_open_are_listed_before_its_trades_at_the_close(kind, seed):
    no_problems(kind, seed, "order")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_each_days_equity_is_cash_plus_holdings_at_that_days_close_or_their_last_price_seen(kind, seed):
    no_problems(kind, seed, "equity")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_each_days_contributions_follow_the_replay_and_add_up_to_the_profit_so_far(kind, seed):
    no_problems(kind, seed, "contribution")


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_every_day_of_every_record_is_checked(kind, seed):
    r = ran(kind, seed)
    assert replay(kind, seed)["checked"] == {e["date"] for e in r["equity"]}


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_attribution_agrees_with_the_sales_the_dividends_and_the_open_positions(kind, seed):
    r = ran(kind, seed)
    rp = replay(kind, seed)
    sells = defaultdict(int)
    for t in r["trades"]:
        if t["side"] == "sell":
            sells[t["ticker"]] += 1
    rows = {a["ticker"]: a for a in r["attribution"]}
    assert set(rows) == set(traded_tickers(r)), (sorted(rows), traded_tickers(r))
    unreal = defaultdict(float)
    for o in r["open_positions"]:
        unreal[o["ticker"]] += float(o["pnl"])
    for tk, a in rows.items():
        assert abs(a["realized"] - rp["sold_pnl"].get(tk, 0.0)) <= CENT * (sells[tk] + 1) + 1e-9, (tk, a, rp["sold_pnl"].get(tk))
        assert abs(a["dividends"] - rp["paid"].get(tk, 0.0)) <= CENT * (len(r["dividends"]) + 1) + 1e-9, (tk, a)
        assert abs(a["unrealized"] - unreal[tk]) <= 1e-9, (tk, a)
        assert abs(a["total"] - (a["realized"] + a["unrealized"] + a["dividends"])) <= 3 * CENT + 1e-9, (tk, a)
        assert a["sells"] == sells[tk]
    assert r["attribution"] == sorted(r["attribution"], key=lambda a: (-a["total"], a["ticker"]))  # ties by ticker


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_attribution_totals_add_up_to_the_profit(kind, seed):
    r = ran(kind, seed)
    profit = r["equity"][-1]["equity"] - r["params"]["initial_cash"] - sum(f["amount"] for f in r["cash_flows"])
    total = sum(a["total"] for a in r["attribution"])
    # each total is rounded, and so is the unrealised part inside it: up to a cent a ticker, and half a cent on the equity
    assert abs(total - profit) <= 2 * CENT * len(r["attribution"]) + CENT + 1e-9, (total, profit)


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_each_contribution_series_ends_at_that_tickers_attribution_total(kind, seed):
    r = ran(kind, seed)
    rows = {a["ticker"]: a for a in r["attribution"]}
    assert set(r["contribution"]) == set(rows)
    for tk, series in r["contribution"].items():
        assert series[-1]["date"] == r["equity"][-1]["date"], tk
        assert abs(series[-1]["pnl"] - rows[tk]["total"]) <= 3 * CENT + 1e-9, (tk, series[-1], rows[tk])


# ---------------------------------------------------------------- the summary


def twr(equity: list[float], deposits: list[float]) -> np.ndarray:
    """Growth of 1, each day's return net of that day's deposit (docs: "Returns when money is added")."""
    out, level = [1.0], 1.0
    for i in range(1, len(equity)):
        level *= (equity[i] - deposits[i]) / equity[i - 1] if equity[i - 1] > 0 else 1.0
        out.append(level)
    return np.array(out)


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_the_summary_figures_follow_from_the_equity_the_trades_and_the_dividends(kind, seed):
    r = ran(kind, seed)
    s = r["summary"]
    assert s["n_trades"] == len(r["trades"])
    assert abs(s["dividends_received"] - sum(d["amount"] for d in r["dividends"])) <= CENT + 1e-9
    eq = [float(e["equity"]) for e in r["equity"]]
    deposits = defaultdict(float)
    for f in r["cash_flows"]:
        deposits[f["date"]] += f["amount"]
    dep = [deposits.get(e["date"], 0.0) for e in r["equity"]]
    index = twr(eq, dep)
    # each equity point is rounded to the cent: each day's ratio can be off by about a cent over the day's value
    drift = sum(2 * CENT / v for v in eq if v > 0) * (1 + abs(index[-1])) + 1e-6
    assert abs(s["total_return"] - (index[-1] - 1.0)) <= drift, (s["total_return"], index[-1] - 1.0)
    dd = float((index / np.maximum.accumulate(index) - 1.0).min())
    assert abs(s["max_drawdown"] - dd) <= drift, (s["max_drawdown"], dd)
    if r["cash_flows"]:
        assert abs(s["contributed"] - (r["params"]["initial_cash"] + sum(dep))) <= CENT
        assert abs(s["final_value"] - eq[-1]) <= CENT and abs(s["profit"] - (eq[-1] - s["contributed"])) <= 2 * CENT


# ---------------------------------------------------------------- each style's own rules


@pytest.mark.parametrize("kind,seed", DAILY_SEEDS, ids=[f"daily-{s}" for _, s in DAILY_SEEDS])
def test_an_entry_and_exit_strategy_never_holds_more_than_its_slots_and_a_day_trade_holds_nothing_at_a_close(kind, seed):
    r = ran(kind, seed)
    op, p = exec_params(kind, seed)
    if op != "execution.entry_exit":
        pytest.skip("not an entry and exit strategy")
    rp = replay(kind, seed)
    for day, held in rp["held_after_trades"]:
        assert len(held) <= p["max_positions"], (day, held)
    if p["exit_same_close"]:
        closes = day_closes(kind, seed)
        for day, held in rp["held_at_close"].items():
            # a holding can only survive a close at which it has no price to be sold at
            kept = [k for k in held if float(closes.at[pd.Timestamp(day), k]) > 0]
            assert not kept, (day, held)


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_a_whole_share_strategy_only_trades_whole_shares(kind, seed):
    r = ran(kind, seed)
    _, p = exec_params(kind, seed)
    if p["fractional"]:
        pytest.skip("fractional shares allowed")
    assert all(float(t["qty"]) == round(float(t["qty"])) for t in r["trades"]), [t for t in r["trades"] if float(t["qty"]) != round(float(t["qty"]))][:3]


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_trades_are_made_at_the_open_only_when_the_strategy_fills_or_exits_at_the_next_open(kind, seed):
    r = ran(kind, seed)
    op, p = exec_params(kind, seed)
    ats = {t["at"] for t in r["trades"]}
    if kind == "5m":
        assert ats <= {"bar"}, ats
        return
    assert ats <= {"open", "close"}, ats
    if "open" in ats:
        assert p["fill"] == "next_open" or p.get("exit_next_open"), (p, [t for t in r["trades"] if t["at"] == "open"][:2])
    if p.get("exit_next_open") and p["fill"] == "same_close":
        assert all(t["at"] == "close" for t in r["trades"] if t["side"] == "buy")
        assert all(t["reason"].startswith("exit: next open") for t in r["trades"] if t["at"] == "open")


@pytest.mark.parametrize("kind,seed", FIVE_MINUTE_SEEDS, ids=[f"5m-{s}" for _, s in FIVE_MINUTE_SEEDS])
def test_a_five_minute_stock_strategy_keeps_its_session_its_entry_window_and_its_limits_and_is_flat_every_night(kind, seed):
    r = ran(kind, seed)
    case = case_of(kind, seed)
    if r["params"]["session"] != "exchange":
        pytest.skip("coins have no session")
    _, p = exec_params(kind, seed)
    flat_by = minutes(p["flat_by"]) if p.get("flat_by") else 16 * 60
    not_before = minutes(p["no_entries_before"]) if p.get("no_entries_before") else 0
    not_after = minutes(p["no_entries_after"]) if p.get("no_entries_after") else 15 * 60 + 30
    first_day = r["equity"][0]["date"]
    for t in r["trades"]:
        m = minutes(t["time"])
        assert 9 * 60 + 30 <= m <= 16 * 60 and m <= flat_by, t
        assert t["date"] != first_day, t  # the first day only starts the record
        if t["side"] == "buy":
            assert not_before <= m <= not_after and m + 5 < flat_by, (t, p)
    rp = replay(kind, seed)
    for day, held in rp["held_at_close"].items():
        assert not held, (day, held)
    assert r["open_positions"] == []
    buys = defaultdict(int)
    for t in r["trades"]:
        if t["side"] == "buy":
            buys[(t["date"], t["ticker"])] += 1
    assert all(n <= p["entries_per_day"] for n in buys.values()), (dict(buys), p["entries_per_day"])
    for day, held in rp["held_after_trades"]:
        assert len(held) <= p["max_positions"], (day, held)
    assert case.strategy.bar == "5m"


@pytest.mark.parametrize("kind,seed", ALL, ids=ids)
def test_the_price_penalty_paid_is_what_the_listed_prices_imply(kind, seed):
    r = ran(kind, seed)
    _, p = exec_params(kind, seed)
    rate = p["slippage_bps"] / 10_000
    implied = 0.0
    for t in r["trades"]:
        v = float(t["value"])
        # a buy pays market x (1 + rate), a sell receives market x (1 - rate): the penalty is market x rate x qty
        implied += v * rate / (1 + rate) if t["side"] == "buy" else v * rate / (1 - rate)
    tol = CENT + len(r["trades"]) * CENT * rate / (1 - rate) + 1e-9
    assert abs(r["costs"]["price_penalty"] - implied) <= tol, (r["costs"], implied)
    if kind == "5m":
        assert abs(r["summary"]["price_penalty_paid"] - r["costs"]["price_penalty"]) <= 1e-9


def test_the_sample_reaches_every_execution_style_and_both_markets():
    """The properties above say nothing about a style the sample never runs."""
    styles, markets = set(), set()
    for kind, seed in ALL:
        r = receipt_of(kind, seed)
        if r is None or len(r["trades"]) < 4:
            continue
        styles.add(exec_params(kind, seed)[0])
        if kind == "5m":
            markets.add(r["params"]["session"])
    assert styles >= {"execution.entry_exit", "execution.rebalance", "execution.accumulate", "execution.intraday"}, styles
    if FIVE_MINUTE >= 12:
        assert markets == {"exchange", "around_the_clock"}, markets

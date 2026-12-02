"""The engine against the simulators it replaced (tests/frozen): the same case must give the same record, to the last
digit, whether it is run whole, carried forward a few days at a time from a saved account, or simulated one session
at a time as a live five-minute record is.

Since revision 5 (daily) and 3 (five-minute) the engine differs from the frozen simulators on purpose in four places,
all bugs of theirs, and the comparison steps around exactly those:

- they could make a trade of no money after the cash was spent: a case in which they did is skipped;
- they valued a holding with no price three different ways: when a case's prices have whole bars missing, the trades
  and the account's value are compared, and the three views of a holding (with the two summary figures read off
  the open positions) are not;
- which price they remembered for a holding depended on the simulator and on whether a buy happened to be waiting:
  a case whose prices have an open and no close (or the reverse) is skipped;
- recurring purchases with a sell signal, filled at the next open, lost a day's buys when a holding being sold had no
  close: with missing bars that style is skipped. Its budget is also added up in a fixed order now (the frozen code
  used whatever order a set gave), which can move the last digit of a sum, so its saved accounts are not compared
  digit for digit.

What the frozen simulators got wrong is tested on its own in test_core_by_hand.py and test_core_invariants.py.

The cases are made from seeds (tests/matching.py). The default run is a sample; set REMIX_MATCH_CASES to a larger
number to run that many of each kind, as was done before the frozen simulators were retired.
"""
import json
import os

import pandas as pd
import pytest

from frozen import engine as old_engine
from frozen import intraday as old_intraday
from matching import daily_case, exact, intraday_case, no_money, same_record, same_trading
from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest import intraday as new_intraday
from remix_backtest.backtest.receipts import ReceiptStore

N = int(os.environ.get("REMIX_MATCH_CASES", "0"))
DAILY, CARRIED, FIVE_MINUTE, LIVE = N or 40, N or 14, N or 12, N or 8


def outcome(fn):
    """What a run gave: its result, or the error it raised (both simulators must fail the same way, too)."""
    try:
        return "ok", fn()
    except Exception as e:  # noqa: BLE001 - the comparison is the point
        return "error", f"{type(e).__name__}: {e}"


def both(case, **more):
    new = outcome(lambda: run_backtest(case.strategy, case.provider, case.params, receipts=ReceiptStore(), iterations=1, **more))
    old = outcome(lambda: old_engine.run_backtest(case.strategy, case.provider, case.params, receipts=ReceiptStore(), iterations=1, **more))
    return new, old


def check(case, new, old):
    """The engine's outcome against the frozen simulators', as far as the two are meant to agree (see the top of the file)."""
    assert new[0] == old[0], f"{case}\nnew: {new[1] if new[0] == 'error' else 'ran'}\nold: {old[1] if old[0] == 'error' else 'ran'}"
    if new[0] == "error":
        assert new[1] == old[1], case
        return
    if no_money(old[1]):
        pytest.skip("the frozen simulators made a trade of no money here")
    same = same_record if case.holes == "none" else same_trading
    assert same(new[1], old[1]) is None, f"{case}\n{same(new[1], old[1])}"


def comparable_case(case):
    if case.holes == "half":
        pytest.skip("prices with an open and no close: the frozen simulators remembered a different price")
    if case.holes != "none" and case.sells_before_buying:
        pytest.skip("recurring purchases with a sell signal and missing bars: the frozen simulator lost the day's buys")
    return case


@pytest.mark.parametrize("seed", range(DAILY))
def test_a_daily_backtest_gives_the_record_the_old_simulator_gave(seed):
    case = comparable_case(daily_case(seed))
    check(case, *both(case))


@pytest.mark.parametrize("seed", range(FIVE_MINUTE))
def test_a_five_minute_backtest_gives_the_record_the_old_simulator_gave(seed):
    case = comparable_case(intraday_case(seed))
    check(case, *both(case))


def carried(run, case, cuts, handoff=None):
    """A paper record carried forward to each day in `cuts` in turn. Returns what each step added. `handoff`, when
    given, supplies the account each step starts from (another simulator's), so the two are shown to read each other's
    saved accounts; the account goes through JSON, as it does on disk."""
    steps, state, after = [], None, None
    for n, stop in enumerate(cuts):
        if handoff is not None and n:
            state = handoff[n - 1]["state"]
        add = run(case.strategy, case.provider, case.params, receipts=ReceiptStore(),
                  carry={"state": json.loads(json.dumps(state)) if state else None, "after": after, "stop": stop})
        steps.append(add)
        state, after = add["state"], (add["days"][-1]["date"] if add["days"] else after)
    return steps


@pytest.mark.parametrize("seed", range(CARRIED))
def test_a_record_carried_forward_is_the_same_and_each_simulator_reads_the_others_saved_account(seed):
    case = daily_case(seed * 3 + 1)
    if case.holes != "none":
        pytest.skip("missing prices: a carried record's contributions differ from the frozen simulators' on purpose")
    if case.sells_before_buying:
        pytest.skip("its budget is added up in a fixed order now, which can move the last digit of the saved account")
    whole = outcome(lambda: old_engine.run_backtest(case.strategy, case.provider, case.params, receipts=ReceiptStore(), iterations=1))
    if whole[0] == "error":
        pytest.skip(f"the case does not run: {whole[1]}")
    if no_money(whole[1]):
        pytest.skip("the frozen simulators made a trade of no money here")
    days = [e["date"] for e in whole[1]["equity"]]
    rng = __import__("numpy").random.default_rng(seed)
    cuts = sorted({days[int(i)] for i in rng.integers(0, len(days), size=5)} | {days[-1]})
    old = carried(old_engine.run_backtest, case, cuts)
    new = carried(run_backtest, case, cuts)
    for n, (a, b) in enumerate(zip(new, old)):
        d = __import__("matching").difference(exact(a), exact(b))
        assert d is None, f"{case}\nstep {n} (to {cuts[n]}): {d}"
    # each starts every step from the account the other saved
    crossed = carried(run_backtest, case, cuts, handoff=old)
    back = carried(old_engine.run_backtest, case, cuts, handoff=new)
    for n in range(len(cuts)):
        for name, got in (("the engine from the old simulator's account", crossed[n]), ("the old simulator from the engine's account", back[n])):
            d = __import__("matching").difference(exact(got), exact(old[n]))
            assert d is None, f"{case}\n{name}, step {n} (to {cuts[n]}): {d}"


def sessions(mod, case, cut_last=None):
    """A five-minute record kept as a live one is: one session at a time, each starting from the cash and the holdings
    the one before left. `cut_last`: stop the last session after this many bars, as when it is still in progress."""
    s, provider, p = case.strategy, case.provider, case.params
    fetch_start = (pd.Timestamp(p.start) - pd.Timedelta(days=mod.warmup_days(s))).strftime("%Y-%m-%d")
    bars = provider.get_intraday_bars([t for n in s.nodes if n.op == "universe.static" for t in n.params["tickers"]], fetch_start, p.end)
    days = pd.DatetimeIndex(bars.dates.normalize().unique())
    days = days[days >= pd.Timestamp(p.start)]
    if cut_last is not None:
        keep = bars.dates[: int(bars.dates.searchsorted(days[-1])) + cut_last]
        bars = type(bars)(**{f: getattr(bars, f).loc[keep] for f in ("open", "high", "low", "close", "volume")})
    prep = mod.Prepared(s, bars, provider, None, fetch_start, p.end)
    cash, holdings, out = float(p.initial_cash), [], []
    for d in days:
        first, last = prep.day_range(d, d)
        if last < first:
            continue
        marks: list = []
        open_ended = cut_last is not None and d == days[-1]
        eq, trades, opens, sim = prep.simulate(first, last, p.initial_cash, start_cash=cash, open_ended=open_ended, marks=marks, start_positions=holdings)
        out.append({"day": str(d.date()), "equity": {str(k): float(v) for k, v in eq.items()}, "trades": trades, "open": opens, "cash": sim.cash,
                    "penalty": sim.penalty,
                    "carry": [{k: v for k, v in h.items() if k != "price"} for h in sim.carry],  # the last price seen: the engine carries it, the frozen code did not
                    "marks": [[int(i), float(v)] for i, v in marks]})
        cash, holdings = sim.cash, sim.carry
    return out


@pytest.mark.parametrize("seed", range(LIVE))
@pytest.mark.parametrize("cut_last", [None, 7, 31])
def test_a_five_minute_record_kept_session_by_session_is_the_same(seed, cut_last):
    case = intraday_case(seed * 2 + 1)
    if case.holes != "none":
        pytest.skip("missing prices: the frozen simulator valued and remembered them differently")
    new = outcome(lambda: sessions(new_intraday, case, cut_last))
    old = outcome(lambda: sessions(old_intraday, case, cut_last))
    if old[0] == "ok" and any(no_money(day) for day in old[1]):
        pytest.skip("the frozen simulator made a trade of no money here")
    assert new[0] == old[0], f"{case}\nnew: {new[1] if new[0] == 'error' else 'ran'}\nold: {old[1] if old[0] == 'error' else 'ran'}"
    if new[0] == "error":
        assert new[1] == old[1], case
        return
    assert len(new[1]) == len(old[1])
    for a, b in zip(new[1], old[1]):
        d = __import__("matching").difference(exact(a), exact(b))
        assert d is None, f"{case}\nsession {b['day']}: {d}"


def test_the_sample_of_cases_exercises_every_execution_style_and_actually_trades():
    """A comparison of records with no trades in them would prove nothing."""
    styles: dict[str, int] = {}
    for seed in range(DAILY):
        case = daily_case(seed)
        r = outcome(lambda: old_engine.run_backtest(case.strategy, case.provider, case.params, receipts=ReceiptStore(), iterations=1))
        op = case.strategy.node_map()["x"].op
        if r[0] == "ok" and len(r[1]["trades"]) >= 4:
            styles[op] = styles.get(op, 0) + 1
    assert set(styles) == {"execution.entry_exit", "execution.rebalance", "execution.accumulate"}, styles
    assert sum(styles.values()) >= DAILY * 0.7, styles
    traded = 0
    for seed in range(FIVE_MINUTE):
        case = intraday_case(seed)
        r = outcome(lambda: old_engine.run_backtest(case.strategy, case.provider, case.params, receipts=ReceiptStore(), iterations=1))
        traded += r[0] == "ok" and len(r[1]["trades"]) >= 4
    assert traded >= FIVE_MINUTE * 0.6, traded

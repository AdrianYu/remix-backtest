"""The clock (which bars there are, which day each belongs to, which ends its session) and the loop that walks it,
giving an execution rule its turns in a fixed order."""
import numpy as np
import pandas as pd
import pytest

from remix_backtest.core import Account, Clock, Position, Quotes, Rule, run
from remix_backtest.data.intraday import early_closes
from remix_backtest.data.provider import Bars

NAN = float("nan")


# ------------------------------------------------------------------ quotes

def test_quotes_read_a_bar_by_ticker_and_a_missing_ticker_gives_the_default_or_raises():
    q = Quotes(np.array([10.0, NAN, 30.0]), {"AAA": 0, "BBB": 1, "CCC": 2})
    assert q.get("AAA") == 10.0 and q["CCC"] == 30.0
    assert np.isnan(q.get("BBB")) and np.isnan(q["BBB"])
    assert np.isnan(q.get("ZZZ")) and q.get("ZZZ", -1.0) == -1.0
    assert isinstance(q.get("AAA"), float)
    with pytest.raises(KeyError):
        q["ZZZ"]


# ------------------------------------------------------------------ daily

def daily_bars():
    idx = pd.DatetimeIndex(["2025-03-03", "2025-03-04", "2025-03-05"])
    frame = lambda a, b: pd.DataFrame({"AAA": a, "BBB": b}, index=idx)  # noqa: E731
    return Bars(open=frame([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]), high=frame([1.5, 2.5, 3.5], [15.0, 25.0, 35.0]),
                low=frame([0.5, 1.5, 2.5], [5.0, 15.0, 25.0]), close=frame([1.1, 2.1, 3.1], [11.0, 21.0, 31.0]),
                volume=frame([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]))


def test_a_daily_clock_makes_every_bar_a_whole_session_with_an_open_and_a_close():
    c = Clock.daily(daily_bars())
    assert c.tickers == ["AAA", "BBB"] and list(c.index) == list(c.day)
    assert c.ends == [True, True, True]
    assert c.phases == ("open", "close")
    assert c.open(1)["BBB"] == 20.0 and c.close(2).get("AAA") == 3.1
    assert c.H[0, 1] == 15.0 and c.L[2, 0] == 2.5
    assert len(set(c.day_code)) == 3  # each bar its own day


def test_a_daily_clock_reads_the_fields_in_the_order_of_the_close_columns():
    b = daily_bars()
    b = Bars(open=b.open[["BBB", "AAA"]], high=b.high, low=b.low, close=b.close, volume=b.volume)  # opens listed in another order
    c = Clock.daily(b)
    assert c.open(0)["AAA"] == 1.0 and c.open(0)["BBB"] == 10.0


# ------------------------------------------------------------------ inside the day

def five_minute(stamps, tickers=("AAA",), market="stocks", open_ended=False):
    idx = pd.DatetimeIndex(stamps)
    f = {k: np.full((len(idx), len(tickers)), 100.0) for k in ("open", "high", "low", "close")}
    return Clock.inside_the_day(idx, list(tickers), f, market, open_ended)


def test_a_stock_session_ends_with_the_bar_that_closes_at_four():
    c = five_minute(["2025-03-03 15:45", "2025-03-03 15:50", "2025-03-03 15:55", "2025-03-04 09:30", "2025-03-04 09:35"])
    # 15:55 + 5 minutes = 16:00, the close; the last bar given is the end of the record, and so of its day
    assert c.ends == [False, False, True, False, True]
    assert c.minute == [945, 950, 955, 570, 575] and c.session_end == [960] * 5
    assert c.phases == ("bar", "bar") and c.market == "stocks"
    assert list(c.day) == [pd.Timestamp("2025-03-03")] * 3 + [pd.Timestamp("2025-03-04")] * 2


def test_a_stock_session_ends_at_one_on_a_half_day():
    day = "2025-11-28"  # the Friday after Thanksgiving (the fourth Thursday of November 2025 is the 27th)
    assert list(early_closes(pd.DatetimeIndex([day]))) == [pd.Timestamp(day)]
    c = five_minute([f"{day} 12:45", f"{day} 12:50", f"{day} 12:55", f"{day} 13:00", "2025-12-01 09:30"], open_ended=True)
    # 12:55 + 5 minutes = 13:00, the half day's close; 13:00 is past it and ends too
    assert c.ends == [False, False, True, True, False]
    assert c.session_end == [780, 780, 780, 780, 960]


def test_a_change_of_day_ends_a_session_whose_bars_stopped_early():
    c = five_minute(["2025-03-03 11:00", "2025-03-03 11:05", "2025-03-04 09:30"])
    assert c.ends == [False, True, True]


def test_an_open_ended_record_leaves_its_last_bar_open_unless_the_clock_says_the_session_ended():
    stamps = ["2025-03-03 10:00", "2025-03-03 10:05"]
    assert five_minute(stamps, open_ended=True).ends == [False, False]
    assert five_minute(stamps, open_ended=False).ends == [False, True]
    closing = ["2025-03-03 15:50", "2025-03-03 15:55"]
    assert five_minute(closing, open_ended=True).ends == [False, True]


def test_a_coin_day_runs_from_midnight_to_midnight():
    c = five_minute(["2025-03-03 15:55", "2025-03-03 23:50", "2025-03-03 23:55", "2025-03-04 00:00", "2025-03-04 00:05"],
                    tickers=("crypto:BTC",), market="coins", open_ended=True)
    # 15:55 is the middle of a coin's day; 23:55 + 5 minutes = 24:00 ends it; the open-ended record's last bar stays open
    assert c.ends == [False, False, True, False, False]
    assert c.session_end == [1440] * 5 and c.market == "coins"


def test_an_empty_clock_has_no_bars():
    c = five_minute([])
    assert c.ends == [] and c.minute == []


# ------------------------------------------------------------------ the loop

class Watched(Account):
    """An account that writes down each time it is shown prices, into the log it is given."""

    log: list | None = None

    def observe(self, prices):
        if self.log is not None:
            self.log.append(("observe", prices.get("AAA")))
        super().observe(prices)


class Recorder(Rule):
    """Writes down each turn it is given, with the account's phase and cash at that moment."""

    def __init__(self, account, skip=()):
        self.account, self.skip, self.log = account, set(skip), []

    def session_starts(self, i):
        self.log.append(("start", i, self.account.cash))

    def idle(self, i):
        self.log.append(("idle", i))
        return i in self.skip

    def at_open(self, i):
        self.log.append(("open", i, self.account.phase))

    def inside(self, i):
        self.log.append(("inside", i, self.account.phase))

    def at_close(self, i, ends):
        self.log.append(("close", i, ends, self.account.phase))

    def finish(self, last):
        self.log.append(("finish", last))


DAY1, DAY2 = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-04")


def two_days(phases=("open", "close")):
    """Five bars: three on the first day, two on the second; AAA opens at 9.5, 9.5, 10.5, 11.5, 11.5 and closes at
    10, 10, 11, 12, 12."""
    idx = pd.DatetimeIndex(["2025-03-03 15:45", "2025-03-03 15:50", "2025-03-03 15:55", "2025-03-04 09:30", "2025-03-04 09:35"])
    close = np.array([[10.0], [10.0], [11.0], [12.0], [12.0]])
    f = {"open": close - 0.5, "high": close, "low": close - 0.5, "close": close}
    return Clock(idx, ["AAA"], f, idx.normalize(), np.array([False, False, True, False, True]), phases)


def holding(cash=1_000.0):
    a = Account(cash=cash)
    a.positions["AAA"] = Position(qty=2.0, avg_cost=10.0, entry_date=DAY1, peak=10.0)
    return a


def test_the_loop_gives_each_bar_its_turns_in_order_and_sets_the_phase_for_each():
    a = holding()
    rule = Recorder(a)
    run(two_days(), rule, a, 0, 4)
    assert rule.log == [
        ("start", 0, 1000.0), ("idle", 0), ("open", 0, "open"), ("inside", 0, "open"), ("close", 0, False, "close"),
        ("idle", 1), ("open", 1, "open"), ("inside", 1, "open"), ("close", 1, False, "close"),
        ("open", 2, "open"), ("inside", 2, "open"), ("close", 2, True, "close"),   # a session's last bar: idle is not even asked
        ("start", 3, 1000.0), ("idle", 3), ("open", 3, "open"), ("inside", 3, "open"), ("close", 3, False, "close"),
        ("open", 4, "open"), ("inside", 4, "open"), ("close", 4, True, "close"),
        ("finish", 4),
    ]


def test_the_loop_shows_the_account_each_bar_s_opens_before_at_open_and_its_closes_after_at_close():
    a = Watched(cash=1_000.0)
    a.positions["AAA"] = Position(qty=2.0, avg_cost=10.0, entry_date=DAY1, peak=10.0)
    rule = Recorder(a, skip={1})
    a.log = rule.log
    run(two_days(), rule, a, 0, 2)
    assert rule.log == [
        ("start", 0, 1000.0), ("idle", 0), ("observe", 9.5), ("open", 0, "open"), ("inside", 0, "open"), ("close", 0, False, "close"), ("observe", 10.0),
        ("idle", 1),                                                          # a skipped bar is not shown its prices
        ("observe", 10.5), ("open", 2, "open"), ("inside", 2, "open"), ("close", 2, True, "close"), ("observe", 11.0),
        ("finish", 2),
    ]
    assert a.last_px == {"AAA": 11.0}


def test_a_bar_with_an_open_and_no_close_leaves_the_holding_valued_at_that_open():
    clock = two_days()
    clock.C[2, 0] = NAN                                                       # bar 2 opens at 10.5 and has no close
    a = holding()
    marks = []
    equity = run(clock, Rule(), a, 0, 2, marks=marks)
    # 1000 + 2 x 10.5 = 1021 at bar 2; contribution (10.5 - 10) x 2 = 1
    assert marks[-1] == (2, 1021.0) and equity == {DAY1: 1021.0}
    assert a.contrib == {"AAA": {DAY1: 1.0}} and a.last_px == {"AAA": 10.5}


def test_inside_the_day_both_phases_are_bar():
    a = holding()
    rule = Recorder(a)
    run(two_days(("bar", "bar")), rule, a, 0, 2)
    assert {e[-1] for e in rule.log if e[0] in ("open", "inside", "close")} == {"bar"}


def test_dividends_are_paid_before_the_session_starts_and_once_a_day():
    a = holding()
    rule = Recorder(a)
    run(two_days(), rule, a, 0, 4, dividends={DAY2: {"AAA": 1.0}})
    # 2 shares x 1.00 = 2.00, paid before the second day's start: the rule already sees 1002
    assert ("start", 3, 1002.0) in rule.log and ("start", 0, 1000.0) in rule.log
    assert a.cash == pytest.approx(1002.0) and len(a.payouts) == 1


def test_a_run_that_starts_inside_a_session_pays_that_day_s_dividend_at_its_first_bar():
    a = holding()
    rule = Recorder(a)
    run(two_days(), rule, a, 4, 4, dividends={DAY2: {"AAA": 1.0}})
    assert rule.log[0] == ("start", 4, 1002.0) and len(a.payouts) == 1


def test_a_share_bought_at_the_open_of_the_ex_date_is_not_paid():
    class BuyAtOpen(Recorder):
        def at_open(self, i):
            if i == 3:
                self.account.record(DAY2, "BBB", "buy", 5.0, 10.0, "entry")

    a = holding()
    run(two_days(), BuyAtOpen(a), a, 0, 4, dividends={DAY2: {"AAA": 1.0, "BBB": 1.0}})
    # AAA: 2 x 1.00 = 2.00 paid; BBB bought after the payment: nothing
    assert a.income == {"AAA": pytest.approx(2.0)}


def test_idle_bars_are_skipped_and_marked_at_cash_but_a_session_s_last_bar_never_is():
    a = Account(cash=500.0)
    rule = Recorder(a, skip={0, 1, 2, 3, 4})
    marks = []
    equity = run(two_days(), rule, a, 0, 4, marks=marks)
    assert [e for e in rule.log if e[0] in ("open", "close")] == [("open", 2, "open"), ("close", 2, True, "close"),
                                                                 ("open", 4, "open"), ("close", 4, True, "close")]
    assert marks == [(0, 500.0), (1, 500.0), (2, 500.0), (3, 500.0), (4, 500.0)]
    assert equity == {DAY1: 500.0, DAY2: 500.0}


def test_equity_is_recorded_only_at_session_ends_and_marks_at_every_bar():
    a = holding()
    marks = []
    equity = run(two_days(), Recorder(a), a, 0, 4, marks=marks)
    # 1000 + 2 x close: 1020, 1020, 1022, 1024, 1024
    assert marks == [(0, 1020.0), (1, 1020.0), (2, 1022.0), (3, 1024.0), (4, 1024.0)]
    assert equity == {DAY1: 1022.0, DAY2: 1024.0}
    # contributions are marked at the same session ends: (11 - 10) x 2 = 2, then (12 - 10) x 2 = 4
    assert a.contrib == {"AAA": {DAY1: 2.0, DAY2: 4.0}}
    assert a.last_px == {"AAA": 12.0}


def test_finish_is_called_once_with_the_last_bar_even_for_one_bar():
    a = holding()
    rule = Recorder(a)
    equity = run(two_days(), rule, a, 1, 1)
    assert [e for e in rule.log if e[0] == "finish"] == [("finish", 1)]
    assert rule.log[0] == ("start", 1, 1000.0)  # the first bar run starts a session
    assert equity == {}  # bar 1 does not end its session


def test_the_base_rule_does_nothing_and_has_nothing_pending():
    a = holding()
    r = Rule()
    assert r.idle(0) is False and r.pending() == {}
    equity = run(two_days(), r, a, 0, 4)
    assert equity == {DAY1: 1022.0, DAY2: 1024.0} and a.trades == []

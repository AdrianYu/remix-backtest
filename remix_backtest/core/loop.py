"""The one clock every backtest runs on.

`run` walks the bars in order. At each bar the execution rule gets its turn at three moments, and only there:

1. the open: orders decided on an earlier bar are filled at this bar's opening prices;
2. inside the bar: exits that rest in the market (a stop, a target) are checked against the bar's low and high;
3. the close: the rule reads what the strategy's graph says for this bar and decides, and fills at this close whatever
   it trades at the close.

Before the first bar of a session (and before the first bar simulated, wherever in its session that is), dividends
due that day are paid. Every holding remembers the last price seen for it, a bar's open and then its close, and is
valued at that when a later bar has no price for it. After each bar the account is valued at its closing
prices; at the last bar of a session that value becomes the day's point on the equity line. A rule that has nothing to
do on a bar (`idle`) lets the loop pass it by.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from remix_backtest.core.account import Account
from remix_backtest.core.clock import Clock


class Rule:
    """An execution style: what it does at each moment of a bar. It reads the account and places orders with the
    broker; it never changes cash or holdings itself."""

    def session_starts(self, i: int) -> None:
        """Before anything else on the first bar of a session."""

    def idle(self, i: int) -> bool:
        """Nothing is held, nothing is waiting to be bought, and nothing can be decided on bar `i`: skip it."""
        return False

    def at_open(self, i: int) -> None:
        """Bar `i` opens: fill what an earlier bar decided."""

    def inside(self, i: int) -> None:
        """Between bar `i`'s open and close: exits that rest in the market."""

    def at_close(self, i: int, ends: bool) -> None:
        """Bar `i` closes (`ends`: and with it the session): decide, and fill what trades at the close."""

    def finish(self, last: int) -> None:
        """After the last bar simulated: leave on the account what the next run needs."""

    def pending(self) -> dict[str, Any]:
        """What was decided and not yet traded, for the saved account."""
        return {}


def run(clock: Clock, rule: Rule, account: Account, first: int, last: int, dividends: dict[pd.Timestamp, dict[str, float]] | None = None,
        marks: list[tuple[int, float]] | None = None) -> dict[pd.Timestamp, float]:
    """Simulate bars `first`..`last` (inclusive) of `clock`. Returns the account's value at each session's close.
    `marks` collects (bar, account value at that bar's close) for every bar."""
    equity: dict[pd.Timestamp, float] = {}
    code, ends, days = clock.day_code, clock.ends, clock.day
    at_open, at_close = clock.phases
    for i in range(first, last + 1):
        if i == first or code[i] != code[i - 1]:
            if dividends:
                account.pay_dividends(days[i], dividends)
            rule.session_starts(i)
        if not ends[i] and rule.idle(i):
            if marks is not None:
                marks.append((i, account.cash))
            continue
        account.observe(clock.open(i))
        account.phase = at_open
        rule.at_open(i)
        rule.inside(i)
        account.phase = at_close
        rule.at_close(i, ends[i])
        closes = clock.close(i)
        account.observe(closes)
        value = account.value(closes)
        if marks is not None:
            marks.append((i, value))
        if ends[i]:
            equity[days[i]] = value
            account.mark_contribution(days[i], closes)
    rule.finish(last)
    return equity

# How a backtest is computed

A backtest is a simulation of a strategy's rules on past prices. This page states the rules that decide every number in a receipt, in the order a reader tends to ask about them: what a rule may know and when, when a trade fills and at what price, what it costs, how cash and dividends are handled, what the strategy is compared with, and how the five-minute simulator differs. The receipt's fields are described in [receipt.md](receipt.md) and the strategy document in [strategy-format.md](strategy-format.md).

The code that moves money is in `remix_backtest/core/` (the account, the broker, the clock) and `remix_backtest/backtest/rules/` (one file per execution style). `remix_backtest/backtest/engine.py` and `intraday.py` run a daily and a five-minute backtest and assemble the receipt; `remix_backtest/backtest/metrics.py` computes the summary figures.

## The steps of a daily backtest

1. Collect the tickers: those named by `universe.static` nodes, the fund `portfolio.park_cash` parks idle cash in, and, for a strategy that copies an investor, every ticker in that investor's filings over the period. The benchmark is added to the list fetched.
2. Fetch daily bars from 400 calendar days before `start` to `end`. The extra days fill the lookback windows (a 126-day momentum needs 126 earlier days).
3. Evaluate the whole graph once, over every fetched day, in dependency order. Each node's output is a table with one row per day.
4. Simulate the account day by day, from the first trading day on or after `start` to `end`. Only these days appear in the receipt.
5. Compute the benchmark, the summary figures and the "second half alone" check, and store the receipt.

## The simulation core

Every backtest, daily or five-minute, in every execution style, moves money through the same three pieces of code (`remix_backtest/core/`). An execution style only decides what to buy and sell; it never changes cash or a holding itself.

- **The instrument** (`instruments.py`) says what a ticker is: a share (a stock or an exchange-traded fund), a coin, a commodity, a currency, a mutual fund, an index or a bond yield, read from the ticker's prefix (`crypto:BTC`, `index:SPX`; no prefix is a share). Everything that can be traded is traded the same way today: in units, paid for in full, in US dollars. An index and a bond yield are numbers, not things one can own: an order to buy one is refused, and the receipt says so in a `NOT_TRADABLE` warning. They can still be read as signals.
- **The broker** (`broker.py`) turns an order into a trade. An order fills in full, at the price of the moment the rule trades at (an open, a close, a level inside a bar), with the price penalty applied. A missing, zero or negative price fills nothing. A buy is never larger than the cash on hand, and a buy worth less than half a cent is not made: what floating-point arithmetic leaves over after a buy that spent all the cash is not money.
- **The account** (`account.py`) holds the cash and the holdings at average cost, and writes down every trade, dividend and deposit, each ticker's realised profit, and the dollars each cost has taken.

One loop (`loop.py`) walks the bars in order and gives the execution style its turn at three moments of each bar, and only there: the open (orders decided on an earlier bar are filled), inside the bar (a stop or a target that rests in the market, five-minute strategies only), and the close (the rule reads what the graph says for this bar, decides, and fills what it trades at the close). Before the first bar of a day, dividends due that day are paid. After each bar the account is valued at its closing prices.

**A holding with no price.** Histories have holes. A holding that has no price on a bar (missing, zero or negative) is valued at the last price seen for it since it was bought: a bar's open counts as seen, then its close, and the market price it was bought at is the first. The account's value, the holding's line in `contribution` and its entry in `open_positions` all use that one price, so a hole never reads as a loss and a recovery, and the three always agree. Nothing about a holding is judged on a bar where it has no close: no stop, no target, no time limit. When a holding is sold out, the price remembered for it is forgotten.

How this code is tested is at the end of this page.

## What a rule may know, and when

The central rule: a decision made at the close of day t may use only data that was visible by the close of day t.

### Prices and the public operators

An operator's output on row t is computed from rows up to and including t. The public operators are written to be causal by construction: they use only backward-looking operations (rolling windows, shifts, percent changes, cumulative sums). The simulator reads row t at the close of day t, and trades either at that close or at the next day's open (see "When and at what price a trade fills").

A day's bar is final only once its session has ended. `AlpacaProvider` serves a stock-market day only from 16:30 New York time; before then, its latest day is the weekday before. For coins, its latest day is yesterday on UTC time. Five-minute bars of a session still trading are never included.

### The look-ahead check on user code

A `user.python` node runs code the engine cannot inspect, and one shifted index is enough to read tomorrow's price. So each time such a node is computed, `causal_check` (in `operators/user_code.py`) tests it:

1. Pick 5 dates spread evenly from the middle of the date range to its end.
2. For each date t, cut every table input off at t, run the code again, and compare its output on t with the output on t from the full run.
3. If they differ, the receipt gets `LOOKAHEAD_SUSPECTED: output at <date> changes when future data is removed (node '<id>')`. The check stops at the first mismatch.

It cannot run, and the receipt gets `CUSTOM_NODE_NOT_CAUSALLY_VERIFIED`, when the output is not a table or series, when there are fewer than 10 dates, or when the re-run fails. A node with no table inputs passes without a check. A check on five dates can miss look-ahead that only shows on other dates. Custom operators (`custom.*`) go through the same check once, before they are registered, not at each backtest.

The code runs in a restricted namespace: only `pd`, `np` and a short list of built-in functions, and no imports. The code says it plainly: this is not a security boundary. Run only code you trust.

### Data published on a schedule

`remix_backtest/data/align.py` states the rule for every dated record: a value is visible from the day it was published, never from the day it describes. Each source applies it as follows.

| Source | Visible from |
|---|---|
| `source.macro` | The reading's release date when the provider knows it. Otherwise the reference date (the period the reading describes) plus a publication lag. The lag is the indicator's `lag_days` in `MACRO_CATALOG`, unless the node sets its own `lag_days`. Before the first visible reading the value is missing. |
| `source.event_window` | Marks trading days around each event: earnings release dates, dividend ex-dates, split effective dates. An event on a non-trading day counts from the next trading day. The window may include days before the event; the code's reasoning is that these dates are scheduled and known in advance. |
| `source.earnings_surprise` | The first close by which the number was public, taken from the provider's `known` column when it has one: a report released after the market closes counts from the next trading day. Without that column, the event date. The value is carried forward until the next report. |
| `source.fundamental` | The quarter's period end plus `lag_days` (default 45), because company filings arrive weeks after the quarter ends. |
| `source.expert_holdings` | See "Investors' 13F filings" below. |
| `source.daily` (five-minute strategies) | Always the figure as it stood at the previous day's close, held all of today. A rule cannot see today's close during the day. |

Some catalog lags, in days: `inflation` 15, `unemployment` 7, `nonfarm_payrolls` 7, `gdp_growth` 30, `fed_funds_rate` 0, `trade_balance` 40, `current_account` 80, and 1 for the daily market series such as `treasury_10y`. The full list is `MACRO_CATALOG` in `remix_backtest/data/provider.py`.

When two readings become visible on the same day, the later one in the data wins.

Series from FRED (the St. Louis Fed), through `AlpacaProvider`:

- With `FRED_API_KEY` set, series whose catalog lag is more than one day come from FRED's vintage data: each reading is the value as first published, with its real release date. Later revisions do not leak backwards.
- Without a key, for the daily series, and when the vintage data has no answer, they come from FRED's public CSV: the latest revised values with no release dates, so the catalog lag applies.
- A monthly or quarterly reading without a release date is stamped with the first day of its period in the CSV. The code moves the stamp to the period's last day before adding the lag, because a reading for October is not known in mid-October.
- A year-over-year rate computed from an index level keeps the release date of the later reading.

### Investors' 13F filings

A 13F is a quarterly report in which a large US investment manager lists its long positions in US-listed securities. It is filed up to 45 days after the quarter ends. `remix_backtest/data/sec13f.py` reads the filings from the SEC, which publishes the moment each was accepted. That moment is when the filing became public:

- A filing accepted before 16:00 New York time can be acted on at that day's close; one accepted later, at the next day's close.
- Its weights start on the first trading day on or after that day. The copy decides at that close and trades at its execution node's fill (pair it with `execution.rebalance` on `on_change`).
- The filing in force at the start of the period is included, as well as every filing that became public after it.
- An amendment that restates a quarter replaces it; one that adds new holdings adds to it. Both count from their own acceptance. An amendment to an older quarter does not change what the newest report says.
- Holdings are listed by CUSIP (a security identifier). OpenFIGI's mapping turns those into tickers. Options and bonds are left out: a copy holds shares only. A position with no US ticker is left out, and the share of the filing's value that went unmapped is reported (`EXPERT_UNMAPPED`, when it reaches 0.5%).
- The copy's bars are fetched one ticker at a time on the benchmark's calendar. A ticker with no price history is left out (`EXPERT_NO_PRICES`). A ticker that stops trading keeps its last price until a later filing drops it (`EXPERT_ENDED`).

Because of the filing delay, a copy is always a few months behind the investor.

## The calendar

Which days exist is decided by the data provider, before the engine sees the bars.

- `AlpacaProvider` keeps only the days on which every requested series traded, the benchmark included. A seven-day coin series next to stocks loses its weekends. No bar is invented for a day a ticker did not trade.
- `AlpacaProvider` refuses a series that ends more than 5 business days before the others ("stale series"), rather than letting it shorten the period.
- `SyntheticProvider` uses business days with no holidays.
- An investor copy uses the benchmark's calendar, as described above.

On a day the account holds a ticker with no price, the holding is valued at the last price seen for it (see "A holding with no price" above), so a gap in the data does not read as a loss followed by a recovery.

Yearly figures use 252 bars a year, or 365 when the dates include weekends.

If the first simulated day is more than 7 days after `start`, because prices for something the strategy needs begin later, the receipt says so in `warnings`.

## When and at what price a trade fills

Every daily execution operator has a `fill` param:

- `same_close` (the default): the trade is made at the closing price of the day the rule fires. The code's description: what a market-on-close order gets.
- `next_open`: the trade is made at the next trading day's opening price.

Each day runs in this order: dividends are paid; orders decided at the previous close fill at today's open; then, at today's close, exits and entries are decided and, with `same_close`, made.

Every order fills in full at that price plus the price penalty below.

### Rebalance (`execution.rebalance`)

The strategy holds target weights, and on a rebalance day the account is traded back to them.

- Rebalance days: `daily` is every day; `weekly` the first trading day of each calendar week; `monthly` the first trading day of each month. The first simulated day is always the first of its week or month, so it is a rebalance day.
- `on_change` trades on days the weights differ from the weights last traded to (only positive weights count). A new account has traded to nothing, so it trades on its first day with weights. The comparison is with the last traded weights, not with yesterday's, so weights that arrive a day late are still traded.
- Weights that are missing or not positive mean "do not hold". Weights summing to less than 1 leave the rest in cash. There is no short selling.
- Each target is `portfolio value × weight` in shares, valued at the fill prices.
- Sells come first, to free cash: holdings no longer in the targets are sold entirely, then holdings above their target are cut. Then buys, largest weight first, each capped by the cash on hand.
- A trade worth less than 0.1% of the portfolio is skipped as drift (a full sale of a holding that left the targets is never skipped).
- With `same_close`, a buy is sized so that the shares plus the price penalty fit within the slice. With `next_open`, the target shares are sized at the open price and the buy is then capped by cash.

### Entry and exit (`execution.entry_exit`)

The strategy holds up to `max_positions` positions, each opened by the `entry` mask.

At each close, for each held position, the first of these that applies sells it:

1. `exit` is true for the ticker.
2. Take-profit: the close is at least `take_profit` above the average cost.
3. Stop-loss: the close is at least `stop_loss` below the average cost.
4. Trailing stop: the close is at least `trailing_stop` below the highest close since the buy. The highest close starts at the fill price and includes today's close.
5. Maximum hold: the position has been held `max_hold_days` trading days or more.

Only the size of `take_profit` and `stop_loss` counts: `0.02` and `-0.02` mean the same. The average cost includes the buy's price penalty.

Stops and targets are checked against closing prices only. A position that fell through its stop during the day, or opened far below it, is sold at that close (or at the next open with `next_open`), not at the stop level.

Then entries: the free slots are `max_positions` minus the positions held after today's sells. Tickers whose `entry` is true and that are not already held are taken in alphabetical order until the slots are full.

What one buy spends (`sizing`), before the cash on hand caps it:

| `sizing` | Each buy spends |
|---|---|
| `equal_slice` (default) | The current portfolio value × `gross` ÷ `max_positions`. Gains are reinvested. |
| `fixed_cash` | `cash_per_trade` dollars, or the starting cash × `gross` ÷ `max_positions` when it is not set. |
| `initial_slice` | The starting cash × `gross` ÷ `max_positions`. Gains stay in cash. |

The portfolio value is taken at the close after the day's sells (`same_close`), or at the open (`next_open`).

With `next_open`, the morning's open fills the previous close's orders: sells first, then buys, skipping a buy when the slots are full or the ticker is already held. Orders still waiting when the period ends are in the receipt's `pending_orders`.

Three options change the timing:

- `exit_next_open`: at each open, every position bought before that day is sold, before any other fill. The strategy only holds overnight.
- `exit_same_close` (a day trade, needs `next_open`): at each close, before anything else is decided, every position is sold. The rule fires at one close, buys at the next open and sells at that day's close, so nothing is held overnight.
- `gap_below` / `gap_above` (need `next_open`): a buy is made only when the open is at least that fraction below (or above) the previous close. Otherwise the order is dropped. With no previous close there is no trade.

### Recurring purchases (`execution.accumulate`)

- On the first day of the record, the starting cash is invested by that day's weights.
- On each scheduled day after it, `amount` dollars of new money arrive and all idle cash is spent by the weights. The schedule: `weekly` is the first trading day of each calendar week; `every_2_weeks` the first trading day of every second week, counted from the first week of the period; `monthly` the first trading day of each month.
- The weights are rescaled to sum to 1 among the tickers with a positive weight, a price that day and no `sell` signal, so all idle cash is spent. When no weight is positive, the money waits as cash.
- `scale` (optional series) multiplies each scheduled amount. A missing value counts as 1, and the result is held between 0 and `max_scale`. The deposit is rounded to cents.
- `sell` (optional mask): while it is on for a ticker, that ticker is sold and not bought. The cash waits for the next scheduled buy.
- Nothing is sold to rebalance.
- With `next_open`, the sells and the dollar amounts are decided at the close and filled at the next open, each buy capped by the cash on hand.

## Costs: slippage and share rounding

Every fill pays a price penalty, `slippage_bps`, standing in for real-world trading costs. It is in basis points: hundredths of a percent, so 5 (the default) is 0.05%. The range is 0 to 200.

- A buy pays `price × (1 + slippage_bps / 10000)`.
- A sell receives `price × (1 − slippage_bps / 10000)`.

The trade record's `price` is the price after the penalty. The dollars the penalty took over the whole run are in the receipt's `costs.price_penalty`.

With `fractional: true` (the default), any number of shares can be bought. With `fractional: false`, share counts are rounded down to whole shares.

There is no other cost: no commission, no order book, no partial fill, no market impact.

## Cash and dividends

Cash earns nothing while it waits. A strategy that wants idle cash invested uses `portfolio.park_cash`, which gives the idle share of the weights to a fund (`BIL` by default).

Prices from `AlpacaProvider` are adjusted for splits and spin-offs, not for dividends. A dividend is therefore paid as cash:

- The provider's dividends (`get_dividends`, dollars per share on the same basis as the prices) are placed on the strategy's calendar. An ex-dividend date that is not one of its days pays on the next day that is.
- The ex-dividend date is the first day a newly bought share is no longer entitled to the coming dividend. On that day, before anything trades, every share held coming into the day is paid its dividend in cash. A share bought on the ex-date is not paid.
- The cash stays in the account until the strategy's own rules spend it.
- Each payment is listed in the receipt's `dividends`, and each ticker's dividends are part of its `attribution` and `contribution`.

If the provider has no `get_dividends`, nothing is paid and the receipt's `params.dividends` is `"none"`. If asking for dividends fails, the backtest goes on without them and says so: `params.dividends` is `"unavailable"` and the receipt carries a `DIVIDENDS_UNAVAILABLE` warning. A record being carried forward returns the same status, so the application keeping it can wait and try again instead of keeping a day without its dividends.

## The benchmark

The benchmark is the simple alternative a strategy is measured against: by default `SPY`, a fund that tracks the S&P 500.

- The starting cash buys the benchmark at the first day's close, with no price penalty.
- With recurring purchases, each deposit also buys the benchmark at that day's close, so the benchmark gets the same money on the same days.
- The benchmark reinvests its own dividends: on each ex-dividend day, the units held coming into the day are paid, and the payment buys more units at that day's close.
- Its closing prices are aligned to the strategy's days, and a missing day takes the previous close.

For a five-minute strategy the benchmark is the same, built from the benchmark's daily closes on the strategy's days.

## Returns when money is added

With recurring purchases, a rise in the account's value can come from the market or from a deposit. The summary's returns use a time-weighted index, in which each day's return excludes that day's deposit:

```
r_t = (equity_t − deposit_t) / equity_{t−1} − 1
index_t = (1 + r_1) × (1 + r_2) × ... × (1 + r_t)
```

A deposit arrives before the close it is valued at, so it is subtracted from that close. `total_return`, `cagr`, `max_drawdown`, `volatility`, `sharpe`, the benchmark's return and the "second half alone" figures all use this index. The dollar figures (`contributed`, `final_value`, `profit`) are reported beside them. See [receipt.md](receipt.md#extra-figures-for-recurring-purchases).

## Summary figures

The definitions of `total_return`, `cagr`, `max_drawdown`, `volatility`, `sharpe`, `win_rate` and the others are in [receipt.md](receipt.md#summary). Two rules matter for reading them:

- Returns are measured from the first point of the equity series, the account's value at the close of the first simulated day.
- `cagr`, `volatility` and `sharpe` are not reported for fewer than 63 daily steps (about three months).

## The "second half alone" check

The simulated days are split at the middle, and the same rules are run on the second half alone, from the starting cash, using the node outputs already computed. The receipt reports that half's return and largest drop. It needs at least 40 simulated days.

This is not out-of-sample evidence. The code's own explanation: whoever wrote the rules could see the whole period, so the check only says whether the two halves agree. A parameter-sensitivity check is listed in the code as not yet built.

## Five-minute strategies

A strategy with `"bar": "5m"` reads and trades on five-minute bars. The graph is evaluated once on those bars, exactly as a daily graph is on daily bars (transform windows then count bars). The execution rule `execution.intraday` is then simulated bar by bar.

### Sessions and bars

- Stocks and funds trade in a session from 09:30 to 16:00 New York time: 78 five-minute bars. Each bar is stamped with the time it starts, in New York wall-clock time, so "10:00" means the same in summer and winter.
- Half days end at 13:00 New York time: the Friday after Thanksgiving, Christmas Eve, and July 3, each when it is a trading day (July 3 is one from Monday to Thursday). Bars after 13:00 on those days are dropped, including the longer trading of some funds.
- A ticker with no trade in a bar that others have gets a flat bar at its last price of that day, with no volume. Before its first trade of a day it has no value. Nothing is carried from one day into the next.
- Coins (`crypto:` tickers) trade around the clock on UTC time: 288 bars a day, and the day runs from midnight to midnight UTC. Stocks and coins cannot be mixed in one strategy.
- At most 10 tickers.
- Bars are fetched from at least 45 calendar days before `start`, more when `source.daily` looks further back.

### The rules of the simulator

- The first day of the period only starts the record at the starting cash. Trading begins on the second day.
- A rule decides on a finished bar and trades at the next bar's open.
- A buy is placed only if the next bar's open is within `no_entries_before` and `no_entries_after` (default: no buys after 15:30), at least one bar before the time everything must be sold, and not on the day's last bar. Each ticker can be bought at most `entries_per_day` times a day (default 1). Up to `max_positions` (default 1) are held at once, sized as in `execution.entry_exit`, using the account's value at the open.
- Inside each bar, starting with the bar the position was bought in, the bar's low and high are checked in this order:
  1. Stop-loss: if the low reaches the average cost × (1 − `stop_loss`), sell.
  2. Trailing stop: if the low reaches the highest price of the earlier bars since the buy × (1 − `trailing_stop`), sell. The highest price starts at the fill price.
  3. Take-profit: if the high reaches the average cost × (1 + `take_profit`), sell.
- When a bar's range holds both a stop and a target, the stop is taken. The code's reason: the order in which the two were touched is not known, and the loss is the cautious reading.
- A stop sells at the stop level, or at the bar's open if the price opened beyond it. A target sells at its level, or at the open if the price opened beyond it.
- An `exit` signal, or reaching `max_hold_bars` (counting the bar it was bought in), sells at the next bar's open.
- Everything still held is sold at the close of the `flat_by` bar (default 16:00, the closing bell) or of the day's last bar, whichever comes first, so short days end early and a stock is never held overnight. The day's last bar is read from the data, not from the clock.
- Orders decided on a day's last bar are dropped, not carried into the next day.
- Coins have no close. Unless `flat_by` or `no_entries_after` is set on the node, neither applies: nothing forces a sale, and a position is held, across days if need be, until one of its exits.
- Every fill pays the same price penalty as a daily strategy's. The receipt adds the total in dollars (`price_penalty_paid`).
- No dividends are paid: a stock is never held overnight, and coins pay none.

The receipt has the same shape as a daily one, with one equity point a day (the value at the day's last bar close). Trades carry the time they were made.

## Carrying a record forward

A record can be extended one day at a time instead of re-run from its start: `run_backtest(..., carry={"state", "after", "stop"})` simulates only the days after `after`, starting from `state`, and returns the new days and the account's new `state` (see [receipt.md](receipt.md#carrying-a-record-forward)). Each day is then simulated once and kept.

A record carried forward this way makes exactly the trades and values of one unbroken run over the same period. The code arranges that as follows:

- The graph is evaluated over the whole period every time, as in an unbroken run; only the simulation starts late.
- The state keeps numbers exactly, not rounded: cash, each holding's shares, average cost, entry date and highest close, the last price seen for each holding, each ticker's realised profit and dividends so far, and the orders decided for the next open.
- Holdings are kept in the order they were bought, because the execution styles go through holdings in that order, and it decides which is sold first.
- Schedules are taken from the record's whole calendar, not from the days being added: rebalance days, purchase days and the record's "first day" are the record's.
- For `on_change`, the weights last traded to are part of the state.

The package tests this (`tests/test_carry.py`) for each execution style, carrying a record a few days and then one day at a time and comparing every trade, equity value, dividend, deposit and contribution with an unbroken run. The test uses a provider whose past bars do not change when fetched later (`remix_backtest.testing.Steady`). With a provider whose past data does change, the two can differ.

One case is handled explicitly. If a holding's recorded price and the provider's history for the last recorded day differ by more than 20%, the history has been restated for a share split. The holding's share count, cost and highest close are restated by the same factor, its value is unchanged, and a warning says so.

Five-minute strategies cannot be carried this way; `run_backtest` refuses.

## Engine revisions

`ENGINE_REV` (daily, in `backtest/engine.py`) and `INTRADAY_REV` (five-minute, in `backtest/intraday.py`) are raised when a change alters the numbers a backtest produces. An application that stores results records the revision with each one and computes the result again when it differs. What each revision changed, as the docstrings record it:

`ENGINE_REV`, currently 5:

| Revision | Date | Change |
|---|---|---|
| 5 | Dec 2, 2026 | A buy worth less than half a cent is not made (before, the remainder left by a buy that spent all the cash could "buy" a vanishing quantity that took a slot). A holding with no price is valued at the last price seen for it in its contribution and among the open positions too, as it already was in the account's value; a zero price counts as no price there and when exits are judged; the last price seen includes a day's open. Recurring purchases at the next open no longer lose a scheduled day's buys when a holding being sold has no close. |
| 4 | Nov 17, 2026 | The standard period is the last five years, on prices that reach back to 2016. |
| 3 | Nov 17, 2026 | Cash dividends are paid into the account on the ex-dividend date and the benchmark reinvests its own, so every return is a total return. |
| 2 | Nov 16, 2026 | Next-open rotation sells before it buys; rebalance buys are capped by cash; a missing price carries the last one; earnings released after the close count from the next day; yearly figures need three months. |

A later change added `exit_same_close` (day trades) without raising the revision, because no stored strategy used that option.

`WINDOW_REV` is 4: the revision at which the standard verification period last changed, from one year to five. A result verified before it is verified again on the current period, not on its old one.

`INTRADAY_REV`, currently 3:

| Revision | Date | Change |
|---|---|---|
| 3 | Dec 2, 2026 | A buy worth less than half a cent is not made. A holding with no close in a bar is valued at the last price seen for it everywhere, and that includes the bar's own open, so a forced sale at the day's end with no close uses it. |
| 2 | Nov 17, 2026 | On a half day, nothing is bought in the day's last bar only to be sold at its close. |
| 1 | Nov 17, 2026 | The first simulator. |

A later change added coins without raising the revision, because no stored strategy traded coins on five-minute bars.

The simulation core (December 2026) replaced two separate simulators. It first reproduced their records to the last digit; revisions 5 and 3 then fixed what the comparison and the new tests had found wrong in the old code. Three more things changed that are not numbers of an existing record: an order to buy an index or a bond yield is refused; a zero or negative price is treated as missing wherever a trade would be made (before, a few paths would have traded at it); and tickers whose contributions are exactly equal are listed in alphabetical order (before, in no fixed order).

## How the simulation is tested

- **Against the code it replaced.** The two simulators as they stood before the core are kept whole in `tests/frozen/`. `tests/test_core_matches_frozen.py` builds strategies, price histories with holes in them, dividends and periods from seeds, runs each through both, and requires the same record to the last digit: whole, carried forward a few days at a time (each side also starting from the account the other saved), and one five-minute session at a time as a live record is kept. Where revisions 5 and 3 differ from the old code on purpose, the comparison steps around exactly that and says so at the top of the file: cases in which the old code traded with no money are skipped, and with missing prices only the trades and the account's value are compared. Set `REMIX_MATCH_CASES` to run more cases than the default sample.
- **By hand.** `tests/test_core_by_hand.py` holds small scenarios whose every trade and value is worked out in comments; `tests/test_core_account.py`, `test_core_broker.py`, `test_core_instrument.py` and `test_core_clock_and_loop.py` do the same for each piece of the core.
- **By what must always be true.** `tests/test_core_invariants.py` replays each record's trades in a separate ledger and checks, among other things, that cash never goes below zero, that nothing is sold that is not held, that each day's value is cash plus holdings at that day's prices, and that the tickers' contributions add up to the profit.
- **Against formulas.** `tests/test_core_against_formulas.py` compares three strategies simple enough to have a closed form with that form.
- **Against a second engine.** `tests/test_crosscheck_second_engine.py` runs six simple strategies through backtrader, in a separate process, and requires the same trades on the same days and the same daily value to the cent, with the price penalty off and on. backtrader is not a dependency of this package (its licence is GPL-3.0); the test is skipped when it is not installed.

## Known limits

These are stated in the code:

- The restricted namespace for `user.python` and custom operators is not a security boundary. Run only code you trust.
- The look-ahead check samples 5 dates; it suggests look-ahead, it does not prove its absence. Public operators are not checked; they are written to be causal.
- The "second half alone" check is not out-of-sample evidence. There is no parameter-sensitivity check yet.
- Daily stops and targets are checked on closing prices only.
- In a five-minute bar that holds both a stop and a target, the stop is assumed to come first.
- There is no dependable five-minute volume for coins, so volume-based rules are refused for them.
- A copy of an investor's filings is always a few months behind, and holds only the US-listed shares it can map.
- The node cache is held in memory, per process.
- When no `iterations` count is passed, the backtest count is kept per strategy id and version within the process, which is only as fine-grained as the id.
- `AlpacaProvider` cannot serve indices, commodities, currencies, earnings dates, company fundamentals, or the macro series the catalog names without a public source (`source: external`). Two price sources on the same adjustment can still differ by a few hundredths of a percent on a day, so the same strategy run on another source is not guaranteed to match to the cent.

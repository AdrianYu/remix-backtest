# Receipt

`run_backtest` returns a receipt: a plain dict that holds every number a backtest produced. An application built on the engine should read every figure it shows from a receipt.

This page lists what goes in (the request) and every key that comes out. The rules that produce the numbers are in [how-a-backtest-is-computed.md](how-a-backtest-is-computed.md).

## The request

```python
from remix_backtest import BacktestParams, run_backtest

receipt = run_backtest(strategy, provider, BacktestParams(start="2024-01-01", end="2025-06-30", initial_cash=10_000, benchmark="SPY"))
```

`BacktestParams`:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `start` | `"YYYY-MM-DD"` | required | First day to simulate. |
| `end` | `"YYYY-MM-DD"` | required | Last day to simulate, included. |
| `initial_cash` | float | `10000.0` | Starting cash, in dollars. |
| `benchmark` | string or `None` | `"SPY"` | The ticker the strategy is compared with. `None` for no benchmark. |

`run_backtest` also takes:

| Argument | Meaning |
|---|---|
| `strategy` | A `Strategy` (see [strategy-format.md](strategy-format.md)). |
| `provider` | A data provider (`remix_backtest.data.provider.DataProvider`). |
| `cache` | An optional `NodeCache`. Pass the same one to several runs to reuse node outputs; the receipt then reports its hit and miss counts. |
| `receipts` | Where the receipt is stored. Defaults to the process-wide `RECEIPTS` store. |
| `iterations` | The number of backtests this draft has been through, if the caller keeps that count itself. |
| `carry` | Carry an existing record forward instead of running a backtest. Returns a different dict; see "Carrying a record forward" below. |

A provider's `default_window()` gives the period it can serve. `run_backtest` does not call it: `start` and `end` are always given.

Errors are raised, not returned: a `GraphError` when the strategy is invalid or an operator fails, and a `ValueError` for problems such as a strategy with no `universe.static` node or a period with fewer than two trading days.

## Top-level keys

Every receipt, daily or five-minute, has these keys:

| Key | Type | Meaning |
|---|---|---|
| `receipt_id` | string | `bt_` followed by the time in milliseconds (hexadecimal) and six random hexadecimal characters. |
| `strategy_id` | string | The strategy's `id`. |
| `strategy_version` | integer | The strategy's `version`. |
| `params` | object | The request as run. See below. |
| `summary` | object | The headline figures. See below. |
| `equity` | list | The account's value at each day's close. |
| `cash_flows` | list | New money added on each day (recurring purchases only; otherwise empty). |
| `dividends` | list | Every cash dividend paid into the account. |
| `trades` | list | Every trade, in order. |
| `open_positions` | list | What is still held at the end, valued at the last close. |
| `pending_orders` | object or null | Orders decided at the last close for the next morning's open. |
| `attribution` | list | Each ticker's share of the profit or loss. |
| `contribution` | object | The same, per ticker, as a daily series. |
| `node_outputs` | object | A short preview of each node's output, for drawing next to the graph. |
| `robustness` | object | The "second half alone" check and the backtest count. |
| `warnings` | list of strings | Anything the reader of the numbers should know. |
| `cache` | object or null | Node cache hits and misses, when a cache was passed in. Diagnostic only. |
| `receipt_version` | integer | The format of the receipt: 2. (A receipt without this key is from before the simulation core and has none of the three keys below.) |
| `engine` | object | The code that computed the receipt. See below. |
| `instruments` | object | What each of the strategy's tickers is. See below. |
| `costs` | object | The dollars each kind of trading cost took over the run. See below. |

The store keeps the receipt in memory. If the store was given a folder, or the `REMIX_RECEIPTS_DIR` environment variable is set, it also writes `<receipt_id>.json` there.

## `params`

| Key | Meaning |
|---|---|
| `start`, `end`, `initial_cash`, `benchmark` | As requested. |
| `benchmark_label` | The benchmark in words, from `backtest/benchmarks.py`, such as `"SPY, a fund that tracks the S&P 500, the broad US stock market"`. An unknown ticker is returned as itself. `null` with no benchmark. |
| `dividends` | `"paid"`: cash dividends were paid into the account on their ex-dividend dates and the benchmark reinvested its own. `"none"`: the data provider has no dividend records. `"unavailable"`: the provider was asked and did not answer, so none were paid in this run; a `DIVIDENDS_UNAVAILABLE` warning says so. In the code, `"paid"` needs a provider with a `get_dividends` method whose `history` attribute is absent or not `None`; dividends actually found also give `"paid"`. |
| `bar` | Five-minute strategies only: `"5m"`. |
| `session` | Five-minute strategies only: `"exchange"` for stocks and funds, `"around_the_clock"` for coins (every day, UTC time, no close). |

## `summary`

A return is a fraction: `0.05` means +5%. Dollar amounts are rounded to cents.

| Key | Definition |
|---|---|
| `total_return` | Last equity point divided by the first, minus 1. The first point is the account's value at the close of the first simulated day, so with `fill: same_close` it already reflects the price penalty on the first day's trades. |
| `cagr` | Compound annual growth rate: the yearly rate that, compounded, gives `total_return` over the period. `(1 + total_return) ** (1 / years) - 1`, where `years` is the number of daily steps divided by the bars in a year. `-1` if everything was lost. |
| `max_drawdown` | The largest fall from a previous high, as a negative fraction (`-0.12` is a 12% drop). A drawdown is how far the value is below the highest value reached so far; this is the worst one. `0` if it never fell. |
| `volatility` | How much the daily returns swing, scaled to a year: the standard deviation of daily returns (population, `ddof=0`) times the square root of the bars in a year. |
| `sharpe` | Return for the risk taken: the mean daily return divided by its standard deviation, times the square root of the bars in a year. No risk-free rate is subtracted. `0` if the returns never vary. |
| `n_trades` | The number of trade records, buys and sells both. |
| `trades_per_month` | `n_trades` divided by the number of months in the period (daily steps divided by bars in a year, times 12). |
| `win_rate` | The share of outcomes with a positive profit. Each sell trade is one outcome, and so is each position still open at the end (valued at the last close), so a losing holding cannot hide behind a list of winning sells. `null` when there are no outcomes. |
| `n_open` | Positions still open at the end. |
| `unrealized_pnl` | Their profit or loss at the last close, in dollars. |
| `benchmark_total_return` | The benchmark's last value divided by its first, minus 1, its own dividends reinvested. `null` with no benchmark. |
| `dividends_received` | The sum of the `dividends` list, in dollars. It is already part of `total_return`. |

Bars in a year: 252, or 365 when the dates include a Saturday or Sunday (a coin-only strategy trades every day).

`cagr`, `volatility` and `sharpe` are `null` when the period has fewer than 63 daily steps after the first day (about three months). The code's reason: stretching a few days to a year turns +1% into thousands of percent.

A period with fewer than two equity points returns `total_return: 0`, `max_drawdown: 0`, `trades_per_month: 0`, `null` for `cagr`, `sharpe`, `volatility`, `win_rate` and `benchmark_total_return`, and the counts as they are.

### Extra figures for recurring purchases

When the strategy uses `execution.accumulate` and new money was added, a dollar gain could come from the market or simply from the deposit. So `total_return`, `cagr`, `max_drawdown`, `volatility`, `sharpe` and `benchmark_total_return` are all computed on a time-weighted series, in which each day's return is the change in value net of that day's deposit. New money never counts as gain, and these figures compare with any other receipt. The summary adds:

| Key | Definition |
|---|---|
| `contributed` | All money put in: the starting cash plus every deposit. |
| `final_value` | The account's value at the last close. |
| `profit` | `final_value - contributed`. |
| `profit_on_contributed` | `profit / contributed`. |
| `benchmark_final_value` | What the same money, put into the benchmark on the same days, is worth at the end. |
| `benchmark_profit` | `benchmark_final_value - contributed`. |

Receipts without new money have none of these six keys.

### Extra figures for five-minute strategies

| Key | Definition |
|---|---|
| `trading_days` | Days simulated, not counting the first day, which only starts the record. |
| `days_traded` | Days with at least one trade. |
| `buys_per_day` | Buys divided by `trading_days`. |
| `price_penalty_paid` | The dollars the per-trade price penalty took over the whole period. On a strategy that trades every day it is often most of the result. |
| `dividends_received` | Always `0.0`: a stock position is never held overnight, so it is never entitled to a dividend, and coins pay none. |

## `equity`

One point per simulated day (five-minute strategies too):

```json
{ "date": "2024-01-02", "equity": 9961.55, "benchmark": 9899.32 }
```

| Key | Meaning |
|---|---|
| `date` | The trading day. |
| `equity` | Cash plus every holding at that day's close, in dollars. |
| `benchmark` | What `initial_cash` put into the benchmark on the first day is worth, its dividends reinvested. Present when there is a benchmark. |
| `contributed` | The money put in so far, starting cash included. Present only when there are cash flows. |

With recurring purchases, `equity` and `benchmark` are dollar values that include the deposits. The summary's returns are time-weighted; these points are not.

## `cash_flows`

New money added by `execution.accumulate`, one entry per scheduled day: `{ "date", "amount" }`. The starting cash is not a flow. Empty for every other strategy.

## `dividends`

Every cash dividend paid into the account, in order:

| Key | Meaning |
|---|---|
| `date` | The day it was paid: the ex-dividend date, or the next day the strategy's calendar has when the ex-date is not one of its days. |
| `ticker` | Which holding paid it. |
| `per_share` | Dollars per share. |
| `qty` | Shares held coming into that day. |
| `amount` | `qty × per_share`, in dollars. |

The ex-dividend date is the first day a newly bought share no longer earns the next dividend. Whoever holds the share coming into that day is paid.

## `trades`

| Key | Meaning |
|---|---|
| `date` | The day the trade was made. |
| `ticker` | What was traded. |
| `side` | `"buy"` or `"sell"`. |
| `qty` | Shares, to six decimals. A whole number when `fractional` is false. |
| `price` | The price paid or received per share, including the price penalty: above the market price on a buy, below it on a sell. |
| `value` | `qty × price`, in dollars. |
| `reason` | Why it was made, in words: for example `"entry: signal true"`, `"exit: take profit +4.1%"`, `"exit: stop loss -2.0%"`, `"exit: trailing stop ..."`, `"exit: held 10 days"`, `"exit: next open ..."`, `"exit: same-day close ..."`, `"rebalance to 33.3%"`, `"rebalance: removed"`, `"scheduled buy"`, `"exit: sell signal"`, `"exit: end of day ..."`. |
| `at` | `"open"` (filled at the day's opening price), `"close"` (at the day's closing price) or `"bar"` (inside the day, five-minute strategies). |
| `pnl` | Sells only: `(price - average cost) × qty`, the profit or loss realised by the sale. |
| `time` | Five-minute strategies only: `"HH:MM"`, New York time for stocks and UTC for coins. The start of the bar the trade was made in; for the end-of-day sale, the end of that bar. |

Holdings use average-cost accounting: buying more of a ticker you already hold moves its cost to the weighted average of the two prices.

## `open_positions`

Holdings at the end of the period:

| Key | Meaning |
|---|---|
| `ticker` | The holding. |
| `qty` | Shares. |
| `avg_cost` | Average cost per share, penalty included. |
| `entry_date` | When it was first bought. |
| `mark_date`, `mark_price` | The last day and its closing price. If the holding has no price that day, the last price seen for it since it was bought: the price the account's value uses. |
| `pnl` | `(mark_price - avg_cost) × qty`. |

## `pending_orders`

For `execution.entry_exit` with `fill: next_open` or with `exit_next_open`, this is what the next morning's open will do, as far as the last close knows:

```json
{
  "orders": [{ "ticker": "XLK", "side": "buy", "reason": "entry: signal true" }],
  "params": { "fill": "next_open", "slippage_bps": 5, "max_positions": 5, "...": "..." },
  "initial_cash": 10000.0
}
```

`params` holds the execution params the open needs (`fill`, `slippage_bps`, `max_positions`, `gross`, `sizing`, `cash_per_trade`, `fractional`, `exit_next_open`, `exit_same_close`, `gap_below`, `gap_above`). `remix_backtest.backtest.engine.apply_open_orders` plays such an open with the same code the backtest uses. `null` for every other strategy, including all five-minute strategies.

## `attribution`

One row per ticker, largest `total` first:

| Key | Meaning |
|---|---|
| `ticker` | The ticker. |
| `realized` | Profit or loss from its sells. |
| `unrealized` | Profit or loss on what is still held, at the last close. |
| `dividends` | Cash dividends it paid. |
| `total` | `realized + unrealized + dividends`. |
| `sells` | Number of sell trades. |
| `wins` | Sells with a positive `pnl`. |
| `win_rate` | `wins / sells`, or `null` with no sells. |

The rows describe one shared pot of money, not a separate run per ticker. With average-cost accounting the totals add up to the account's profit: price gains plus the dividends paid in.

## `contribution`

The same breakdown as a daily series per ticker: `{ "AAPL": [{ "date", "pnl" }, ...] }`. Each `pnl` is that ticker's realised profit so far, plus the unrealised profit on what it holds at that close, plus its dividends so far. A ticker appears from the first day it was traded.

## `node_outputs`

For every node except the execution node, a preview of its output over the simulated days, for drawing a small chart on the node:

```json
{ "type": "mask", "preview_kind": "count_true", "preview": [{ "date": "2024-01-02", "value": 3 }] }
```

| `preview_kind` | Used for | Each point is |
|---|---|---|
| `mean_across_tickers` | `panel` | The average across tickers. |
| `count_true` | `mask` | How many tickers are true. |
| `sum_weights` | `weights` | The sum of the weights. |
| `series` | `series` | The value. |
| `scalar` | `scalar` | The number, repeated. |

A preview has at most 400 points, taken evenly across the period. A missing value is `null`. For a five-minute strategy there is one point per day: a panel is read at the day's last bar, a mask is the number of bars it was true that day summed over tickers, and only panels and masks are previewed.

## `robustness`

```json
{
  "walk_forward": [{ "train_end": "2024-09-27", "oos_start": "2024-09-30", "oos_return": 0.15237, "oos_max_drawdown": -0.047323 }],
  "backtest_iterations": 1
}
```

### The "second half alone" check

`walk_forward` holds one entry. The simulated days are split in two at the middle. The same rules are run again on the second half alone, starting fresh with the starting cash, using the node outputs already computed. The entry reports:

| Key | Meaning |
|---|---|
| `train_end` | The last day of the first half. |
| `oos_start` | The first day of the second half. |
| `oos_return` | The second half's return on its own. |
| `oos_max_drawdown` | The second half's largest drop on its own. |

For recurring purchases these figures are time-weighted, so deposits never count. The list is empty when the period has fewer than 40 simulated days.

This check is not out-of-sample evidence. Out-of-sample means data the rules were not designed on. Whoever wrote the rules could see the whole period, including the second half, so the check only says whether the two halves agree. The keys keep the names `walk_forward`, `oos_return` and `oos_max_drawdown` because existing receipts use them; they should be read as "second half alone".

### `backtest_iterations`

How many backtests this draft went through, this one included: a disclosed count. When the caller passes `iterations`, that number is used. Otherwise the store counts runs per strategy id and version within the process, which is only as fine-grained as the id.

## `warnings`

Plain-text lines. The ones the engine writes:

| Starts with | Meaning |
|---|---|
| `LOOKAHEAD_SUSPECTED` | A `user.python` node's output on a date changed when later data was removed: the code probably looks ahead. Names the date and the node. |
| `CUSTOM_NODE_NOT_CAUSALLY_VERIFIED` | The look-ahead check could not run on a `user.python` node: its output is not a table or series, there are fewer than 10 dates, or the re-run failed. |
| `EXPERT_UNMAPPED` | Part of an investor's filing (by value) has no US ticker and is not copied. |
| `EXPERT_OPTIONS` | The filings list option positions; a copy holds shares only. |
| `EXPERT_NO_PRICES` | Some of an investor's holdings have no price history; the rest is copied in the same proportions. |
| `EXPERT_ENDED` | A holding stopped trading during the period; it is held at its last price until a later filing drops it. |
| `NOT_TRADABLE` | The strategy tried to buy something that cannot be bought (an index, a bond yield). Names the ticker and the reason. Nothing of it was bought. |
| `DIVIDENDS_UNAVAILABLE` | The data provider did not answer when asked for dividends, so the run paid none. Returns of anything that pays dividends are understated. |
| `The test starts on ...` | The first simulated day is more than 7 days after `start`, because prices for something the strategy needs begin later. The figures cover the shorter period. |

When a record is carried forward and a holding's price history has been restated by a share split, a warning says the holding's share count and cost were restated and its value is unchanged.

## `engine`, `instruments`, `costs`

`engine` says which code computed the receipt:

| Key | Meaning |
|---|---|
| `package`, `version` | `"remix-backtest"` and its version. |
| `commit` | The commit of this repository the package was installed from, when it was installed from a pinned commit; otherwise `null`. See `remix_backtest.build_info()`. |
| `revision` | `ENGINE_REV` for a daily receipt, `INTRADAY_REV` for a five-minute one: the revision of the arithmetic (see "Revision numbers"). |

`instruments` has one entry for each ticker the strategy names (not the benchmark):

| Key | Meaning |
|---|---|
| `kind` | `share` (a stock or an exchange-traded fund), `coin`, `commodity`, `currency`, `mutual_fund`, `index` or `yield`, read from the ticker's prefix. |
| `currency` | What its price is in: `"USD"`. |
| `session` | `"exchange"` or `"around_the_clock"` (coins). |
| `tradable` | `false` for an index and a bond yield, with `why_not` giving the reason. |

`costs` has one entry for each kind of cost. Today there is one: `price_penalty`, the dollars the price penalty took over the whole run (for each trade, quantity × market price × the penalty rate).

## `cache`

`{ "hits": 3, "misses": 2 }` from the `NodeCache` passed to `run_backtest`, or `null` when none was passed. It helps find out why a run was slow and has no bearing on any number.

## Revision numbers

The receipt carries the revision that computed it in `engine.revision`. The package defines three constants for callers that store results:

| Constant | Where | Current value | Meaning |
|---|---|---|---|
| `ENGINE_REV` | `backtest/engine.py` | 5 | Raised when a change alters the numbers a daily backtest produces. |
| `INTRADAY_REV` | `backtest/intraday.py` | 3 | The same for five-minute backtests, so they can be re-run without touching daily results. |
| `WINDOW_REV` | `backtest/engine.py` | 4 | The revision at which the standard verification period last changed (from one year to five). |

The code's docstrings describe how an application that stores results uses them: a published result records the revision that produced it, and is computed again, on the same period, when the revision differs. A result produced before `WINDOW_REV` is computed again on the current standard period instead. What each revision changed is listed in [how-a-backtest-is-computed.md](how-a-backtest-is-computed.md#engine-revisions).

## Carrying a record forward

`run_backtest(..., carry={"state": ..., "after": ..., "stop": ...})` does not return a receipt and stores nothing. It simulates only the days after `after`, starting from `state`, and returns what those days add:

| Key | Meaning |
|---|---|
| `days` | `[{ "date", "equity" }]` for each new day. Values are not rounded. |
| `trades`, `dividends`, `cash_flows` | What the new days added, in the receipt's shapes. |
| `contribution` | Each ticker's running contribution on the new days (not rounded). |
| `state` | How the simulated account stands at the end, to pass in next time. |
| `open_positions`, `pending_orders` | As in a receipt, at the last new day. |
| `node_outputs` | As in a receipt, over the whole period. |
| `closes` | The benchmark's closing price on each new day. |
| `benchmark_dividends` | The benchmark's dividends per share on the new days. |
| `warnings` | Look-ahead warnings, any share-split restatement, `NOT_TRADABLE` and `DIVIDENDS_UNAVAILABLE`. |
| `dividends_status` | `"paid"`, `"none"` or `"unavailable"`, as `params.dividends` in a receipt. On `"unavailable"` the new days were simulated without dividends: an application that keeps each day once should not keep these, and should ask again later. |

When there is no new day, `days`, `trades` and the other lists are empty, `open_positions` and `pending_orders` are `null`, `state` is returned unchanged, and `node_outputs` and `benchmark_dividends` are absent (`dividends_status` is present).

`state` holds the cash; the holdings in the order they were bought, each with its share count, average cost, entry date and highest close since buying; the last price seen for each holding; each ticker's realised profit and dividends so far; and the orders already decided for the next open. `state: None` and `after: None` start a new record. `stop` ends the run at the first day on or after it. Five-minute strategies cannot be carried this way; `run_backtest` raises `ValueError`.

Why a record carried forward one day at a time equals one unbroken run is explained in [how-a-backtest-is-computed.md](how-a-backtest-is-computed.md#carrying-a-record-forward).

# Strategy format

A strategy is a JSON document that describes a graph. Each node in the graph is one operator: a small typed function such as "take these tickers", "read the closing prices" or "true after three down days". Each edge carries the output of one node into a named input of another. One node, the execution node, says how to trade on what the graph computes.

The document is parsed by the Pydantic model `remix_backtest.schema.Strategy`. Graph rules are checked by `remix_backtest.graph.validate`.

## A complete example

This is `examples/strategies/dip_buyer_etfs_only.json`. It buys any of four technology funds after three straight down days and sells at a 4% gain or a 1.5% loss.

```json
{
  "schema_version": "0.1",
  "id": "dip_buyer_etfs_only",
  "name": "Dip Buyer, ETFs only",
  "version": 1,
  "author": "demo",
  "lineage": { "parent_id": "tech_dip_buyer", "parent_version": 1 },
  "description": "Remix of Tech Dip Buyer: swaps single stocks for tech ETFs and tightens the stop to -1.5%.",
  "nodes": [
    { "id": "universe", "op": "universe.static", "label": "Tech ETFs",
      "params": { "tickers": ["QQQ", "XLK", "VGT", "SMH"] } },
    { "id": "close", "op": "source.prices", "label": "Close", "params": { "field": "close" } },
    { "id": "dips", "op": "signal.consecutive_down", "label": "3 down days", "params": { "days": 3 } },
    { "id": "exec", "op": "execution.entry_exit", "label": "Trade rules",
      "params": { "max_positions": 5, "take_profit": 0.04, "stop_loss": -0.015, "fill": "same_close", "slippage_bps": 5, "fractional": true } }
  ],
  "edges": [
    { "source": "universe", "target": "close", "input": "universe" },
    { "source": "close", "target": "dips", "input": "x" },
    { "source": "dips", "target": "exec", "input": "entry" }
  ]
}
```

Read it left to right: `universe` outputs a mask (which tickers are eligible on each date). `close` takes that mask on its `universe` input and outputs a panel of closing prices. `dips` takes the panel on its `x` input and outputs a mask that is true after three falls in a row. `exec` takes that mask on its `entry` input and trades. Its `exit` input is optional and left unconnected here, so positions close only on the take-profit or the stop-loss.

To load and run it:

```python
import json
from remix_backtest import BacktestParams, Strategy, run_backtest, validate
from remix_backtest.data.synthetic import SyntheticProvider

s = Strategy.model_validate(json.load(open("examples/strategies/dip_buyer_etfs_only.json")))
assert validate(s) == []
receipt = run_backtest(s, SyntheticProvider(), BacktestParams(start="2024-01-01", end="2025-06-30"))
```

## Top-level fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `schema_version` | string | `"0.1"` | Version of this format. |
| `id` | string | required | The strategy's identifier. |
| `name` | string | required | Display name. |
| `version` | integer | `1` | The strategy's version number. |
| `author` | string or null | `null` | Who wrote it. |
| `lineage` | object | both fields null | `parent_id` and `parent_version` of the strategy this one was derived from, or null for an original. |
| `description` | string or null | `null` | Free text. The engine does not read it. |
| `bar` | `"1d"` or `"5m"` | `"1d"` | The size of the bars the rules read and trade on. `"1d"` is one bar a day. `"5m"` is five-minute bars inside the trading day, for strategies that buy and sell during the session. |
| `nodes` | list of nodes | required | The operators. |
| `edges` | list of edges | `[]` | The connections. |

When a strategy is written back out (`model_dump`), `bar` is left out if it is `"1d"`. A daily strategy therefore looks exactly as it did before bar sizes existed.

Fields the model does not know are ignored when the document is parsed; they are not kept.

### Node

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Unique within the strategy. Must not be empty or blank. |
| `op` | string | The name of a registered operator, such as `source.prices`. |
| `label` | string or null | Optional display text. |
| `params` | object | The operator's parameters. Missing ones take their defaults. |
| `position` | `{ "x", "y" }` or null | Layout for a graph editor. The engine does not use it. |

### Edge

| Field | Type | Meaning |
|---|---|---|
| `source` | string | The id of the node whose output flows along the edge. |
| `target` | string | The id of the node that receives it. |
| `input` | string | The name of the input port on the target node. |

Every node has exactly one output, so an edge names only the target's port.

## Edge data types

Every input and every output has one of six types (`remix_backtest.schema.DataType`). In a daily strategy the rows are trading days. In a five-minute strategy they are five-minute bars.

| Type | What it holds |
|---|---|
| `panel` | A table of numbers: one row per date, one column per ticker. Prices, returns, moving averages. |
| `mask` | A table of true/false values with the same shape. Which tickers are eligible, or where a signal fires. |
| `weights` | A table of target portfolio weights (the share of the portfolio each ticker should be). Each row sums to at most 1; whatever is left over stays in cash. |
| `series` | One number per date, with no tickers. A macro reading, for example. |
| `scalar` | A single number. |
| `orders` | The output of an execution node. Nothing consumes it. |

Types must match exactly. A `panel` cannot be wired into a `weights` input, even though both are tables of numbers; the portfolio operators turn one into the other.

## Operators

An operator is registered with the `@operator` decorator in `remix_backtest/operators/base.py`. Its spec (`OperatorSpec`) declares:

| Part | Meaning |
|---|---|
| `name` | The registry name, `category.name`, used in a node's `op`. |
| `category` | One of `source`, `universe`, `transform`, `signal`, `portfolio`, `execution`, `session`, `user`, `custom`. Categories group the library; they are not stages, and a graph may mix them freely. |
| `title`, `doc` | Display name and description. |
| `inputs` | Port name to data type. |
| `output` | One data type. |
| `params` | Parameter name to `ParamSpec`. |
| `public` | `false` for `user.python` and for every `custom.*` operator. |

`REGISTRY.to_json()` lists every operator in this shape, for example:

```json
{
  "name": "transform.pct_change",
  "category": "transform",
  "title": "Percent change over window",
  "doc": "Percent change versus `window` days ago. A momentum measure.",
  "inputs": { "x": "panel" },
  "output": "panel",
  "params": { "window": { "type": "int", "default": 20, "min": 1, "max": 1000, "doc": "Lookback in trading days" } },
  "public": true
}
```

An operator is evaluated once over the whole date range (vectorized), as a pure function of its inputs and its params. The public operators are meant to be causal by construction: they use only backward-looking operations (rolling windows, shifts, percent changes, cumulative sums). See [how-a-backtest-is-computed.md](how-a-backtest-is-computed.md) for what that means and for the check applied to user code.

### Parameters

A `ParamSpec` has a `type`, a `default`, and optionally `min`, `max`, `choices`, `doc` and `required`.

| Type | Accepted values |
|---|---|
| `int` | A whole number. `20.0` is accepted as `20`. `true`/`false` are refused. |
| `float` | A finite number. |
| `bool` | `true` or `false`. |
| `string` | Text. |
| `enum` | One of `choices`. |
| `list[string]` | A list of strings, such as `["AAPL", "MSFT"]`. A bare string is refused. |
| `code` | Text holding Python source (`user.python`). |
| `mapping` | An object (`user.python` uses it to declare input ports). |

How a node's params are resolved (`OperatorSpec.resolve_params`):

- A missing param takes its default. The default may be `null`, which for many params means "off" (for example `take_profit` on `execution.entry_exit`).
- An explicit `null` also means "use the default".
- A param marked `required` must be present.
- Numbers outside `min` and `max` are refused. An `enum` value outside `choices` is refused.
- A param the operator does not declare is refused ("unknown params").

### The operators in this package

| Category | Operators |
|---|---|
| `universe` | `universe.static`, `universe.liquidity_filter` |
| `source` | `source.prices`, `source.volume`, `source.macro`, `source.event_window`, `source.earnings_surprise`, `source.fundamental`, `source.expert_holdings`, `source.daily` |
| `transform` | `transform.broadcast`, `transform.combine`, `transform.drawdown`, `transform.ewm`, `transform.lag`, `transform.mean_across`, `transform.pct_change`, `transform.rank`, `transform.returns`, `transform.rolling_max`, `transform.rolling_mean`, `transform.rolling_min`, `transform.rolling_std`, `transform.rsi`, `transform.tiers`, `transform.true_range`, `transform.where`, `transform.zscore` |
| `signal` | `signal.and`, `signal.or`, `signal.not`, `signal.consecutive_down`, `signal.consecutive_up`, `signal.cross_above`, `signal.greater_than`, `signal.less_than`, `signal.latch`, `signal.series_above`, `signal.series_below` |
| `portfolio` | `portfolio.top_n`, `portfolio.equal_weight`, `portfolio.score_weight`, `portfolio.cap_weight`, `portfolio.park_cash` |
| `session` | `session.time_between`, `session.opening_range`, `session.vwap`, `session.day_open`, `session.high_low` |
| `execution` | `execution.rebalance`, `execution.entry_exit`, `execution.accumulate`, `execution.intraday` |
| `user` | `user.python` |

Each operator's `doc` and params are in its source file under `remix_backtest/operators/`, and in `REGISTRY.to_json()`.

### Execution operators

The execution node does no computation. It passes its inputs and params through, and the simulator reads them.

| Operator | Inputs | What it does |
|---|---|---|
| `execution.rebalance` | `weights` (weights) | Trades the portfolio to the target weights on a schedule: `daily`, `weekly`, `monthly`, or `on_change` (only on days the weights themselves change). |
| `execution.entry_exit` | `entry` (mask), `exit` (mask, optional) | Opens a position when `entry` is true and a slot is free. Closes it on `exit`, a take-profit, a stop-loss, a trailing stop or a maximum holding time. |
| `execution.accumulate` | `weights` (weights), `scale` (series, optional), `sell` (mask, optional) | Recurring purchases: invests the starting cash on the first day, then adds `amount` dollars of new money on a schedule and buys with it, split by the weights. Nothing is sold to rebalance. |
| `execution.intraday` | `entry` (mask), `exit` (mask, optional) | Five-minute strategies only. Buys at the open of the bar after `entry` fires and sells by a set time of day. |

The first three share three params: `fill` (`same_close`, the default, or `next_open`), `slippage_bps` (default 5) and `fractional` (default true). `execution.intraday` shares `slippage_bps` and `fractional`. Their exact behaviour is in [how-a-backtest-is-computed.md](how-a-backtest-is-computed.md).

### `user.python`

A `user.python` node carries its own code and declares its own ports in its params:

```json
{
  "id": "custom",
  "op": "user.python",
  "label": "My operator",
  "params": {
    "code": "def run(x):\n    return x.rolling(5).mean()",
    "inputs": { "x": "panel" },
    "output": "panel"
  }
}
```

- `code` must define `run`, which is called with one keyword argument per declared input.
- `inputs` maps port names to data types. `output` is any type except `orders`.
- In the registry listing, `user.python` shows `inputs` as `{}` and `output` as `panel`. A tool that draws the graph must read the node's params for its real ports.
- The code runs with `pd` (pandas) and `np` (NumPy) and a short list of built-in functions. Imports are refused. This restricted namespace guards against mistakes. It is not a security boundary: run only code you trust.
- Each `user.python` node is checked for look-ahead each time it is computed (see [how-a-backtest-is-computed.md](how-a-backtest-is-computed.md)). An output served from a shared node cache is not computed, so it is not checked again and its warning is not repeated.

### `custom.*` operators

`remix_backtest/operators/custom.py` turns a typed request (inputs, output, params, purpose, examples, a statement of which past rows the output may depend on) plus code and tests into an operator named `custom.<name>`, category `custom`, `public: false`. `check_operator` runs its gates in order: the code compiles in the same restricted namespace (with more banned tokens, such as `import`, `__`, `open(`, `exec(` and `eval(`), it runs on synthetic inputs, its output has the right shape, two runs give the same result, it passes the look-ahead check, and the supplied tests pass. `register_operator` adds it to the registry. A custom operator is not re-checked for look-ahead at each backtest; `user.python` is.

## What validation enforces

`validate(strategy)` returns a list of `ValidationError` objects, each with a `message` and, where it applies, a `node_id` or an `edge`. An empty list means the strategy is valid. Evaluation and backtesting run the same check first and raise `GraphError` if anything is wrong.

### Nodes and params

- Node ids are unique.
- Every `op` names a registered operator.
- Every node's params resolve (see "Parameters" above).
- `user.python` declares valid data types for its `inputs` and `output`.
- `execution.entry_exit`:
  - `gap_below` or `gap_above` needs `fill: next_open`, because they compare the morning's open with the previous close. The two cannot both be set.
  - `exit_same_close` (a day trade) needs `fill: next_open`, and cannot be combined with `exit_next_open`.
- If the application has set `graph.validate.TICKER_CHECKER` (a function from a list of tickers to problems), every `universe.static` ticker is checked with it, and a problem becomes an error on that node. If the checker itself fails, no error is reported.

### Edges

- `source` and `target` are existing nodes.
- An input port has at most one edge.
- The target operator has an input with that name.
- The source's output type equals the input's type exactly.
- Every input port is connected, except the optional ones:

| Operator | Optional inputs |
|---|---|
| `execution.entry_exit` | `exit` |
| `execution.accumulate` | `scale`, `sell` |
| `execution.intraday` | `exit` |
| `source.prices`, `source.volume`, `source.daily` | `universe` |
| `session.time_between`, `session.opening_range`, `session.vwap`, `session.day_open`, `session.high_low` | `universe` |

A `source.prices` or `source.volume` with no universe wired in reads the strategy's own tickers (those named by its `universe.static` nodes), never the benchmark that was fetched beside them.

### The graph as a whole

- Exactly one node has an `execution.*` operator, and no edge leaves it.
- The graph has no cycle.

### Rules that depend on `bar`

In a daily strategy (`"1d"`), the operators that exist only for five-minute strategies are refused: every `session.*` operator, `source.daily` and `execution.intraday`.

In a five-minute strategy (`"5m"`):

- Only these are allowed: the `transform`, `signal` and `session` categories, and `universe.static`, `source.prices`, `source.volume`, `source.daily`, `portfolio.top_n` and `execution.intraday`. Daily information enters only through `source.daily`, which gives each figure as of the previous close. Transform and signal windows count bars, not days.
- The tickers are either all US stocks and funds or all coins (`crypto:` tickers). A mix is refused, and so is any other prefixed ticker (indices, gold and currencies have no five-minute history).
- At most 10 tickers.
- Clock params (`start`, `end`, `no_entries_before`, `no_entries_after`, `flat_by`) must be times like `10:30` inside the trading day: 09:30 to 16:00 New York time for stocks, 00:00 to 24:00 UTC for coins.
- `session.opening_range` `minutes` is a multiple of 5.
- For coins, `session.vwap`, `source.volume` and `source.daily` with `field: volume` are refused: there is no dependable five-minute volume for coins.
- `execution.intraday`:
  - `flat_by` is 09:40 or later (00:10 for coins), so at least one bar can trade.
  - `no_entries_before` is not later than `no_entries_after`.
  - `no_entries_before` leaves at least one bar before `flat_by`.
  - A coin strategy must have some way to sell, because coins have no close: an exit signal, a stop, a target, `max_hold_bars` or `flat_by`.

## Editing a strategy: graph operations

`remix_backtest.graph.ops.apply_ops(strategy, ops)` applies a list of small edits and returns a new `Strategy`. It never changes the one passed in. Each op is a dict:

| Op | Fields | Effect |
|---|---|---|
| `add_node` | `node` | Adds a node. Refused if the id exists. |
| `remove_node` | `id` | Removes the node and every edge into or out of it. |
| `set_param` | `id`, `param`, `value` | Sets one param. |
| `set_label` | `id`, `label` | Sets the label. |
| `connect` | `source`, `target`, `input` | Adds an edge, replacing any edge already on that input port. |
| `disconnect` | `target`, `input` | Removes the edge on that port. Refused if there is none. |
| `replace_op` | `id`, `new_op`, `params` | Swaps the operator, keeping the id and the edges; params are replaced by `params` (or emptied). |
| `set_bar` | `bar` | Sets the bar size: `"1d"` or `"5m"`. |

A missing field, an unknown node id or an unknown op kind raises `OpError`, naming the op's position in the list. `apply_ops` checks only the document's shape; run `validate` on the result to check the graph.

```python
from remix_backtest.graph.ops import apply_ops

remixed = apply_ops(original, [
    {"op": "set_param", "id": "universe", "param": "tickers", "value": ["QQQ", "XLK", "VGT", "SMH"]},
    {"op": "set_param", "id": "exec", "param": "stop_loss", "value": -0.015},
])
```

## Comparing two versions: graph diff

`remix_backtest.graph.diff.diff(a, b)` reports what changed from `a` to `b`:

```json
{
  "added_nodes": ["etf_filter"],
  "removed_nodes": [],
  "changed_nodes": [
    { "id": "exec", "changes": [{ "param": "stop_loss", "from": -0.02, "to": -0.015 }] }
  ],
  "added_edges": [{ "source": "etf_filter", "target": "close", "input": "universe" }],
  "removed_edges": [{ "source": "universe", "target": "close", "input": "universe" }]
}
```

- Nodes are matched by id. A node in both versions counts as changed when its `op`, any param, or its `label` differs. An operator swap on the same id appears as a change with `"param": "op"`; a label change as `"param": "label"`.
- A param is compared as written in the node, so a param left out in one version and set to its default in the other counts as a change.
- An edge is identified by its source, target and input. Moving an edge shows up as one removed and one added.
- When the bar size changed, the result also has `"bar": { "from": "1d", "to": "5m" }`. The key is absent otherwise.
- Changes to `position`, and to top-level fields such as `name` or `description`, are not reported.
- Lists are sorted (node ids, and edges by source, target, input), so the same two versions always give the same diff.

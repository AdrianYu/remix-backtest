# remix-backtest

A backtest engine for trading strategies, built so that every number it reports can be traced to a record and to code
you can read.

A strategy is a small graph of building blocks ("take these tickers, measure six-month momentum, hold the top three,
rebalance monthly"). The engine checks the graph, evaluates it on a data provider's prices, simulates the account day by
day (or five-minute bar by bar), and returns a receipt: the return, the biggest drop, every trade with its date, price
and reason, and the warnings a reader of those numbers should see.

A backtest is a simulation of rules on past prices. It is not a forecast, and nothing here is investment advice.

## What is here

| Part | What it does |
|---|---|
| `remix_backtest/schema.py` | The strategy document: nodes, edges, the data types that flow along edges |
| `remix_backtest/operators/` | The building blocks: universes, price and macro sources, transforms, signals, portfolio weights, and the execution rules |
| `remix_backtest/graph/` | Validation, evaluation in dependency order with a per-node cache, the check that a rule cannot see the future, edits and diffs |
| `remix_backtest/core/` | The simulation core, shared by every backtest: what an instrument is, the broker that turns an order into a trade and its costs, the account, and the one clock that walks the bars |
| `remix_backtest/backtest/` | The execution styles (`rules/`), the daily and five-minute runners, the metrics, and the receipt |
| `remix_backtest/explain/` | A plain-English description of what a strategy does, generated from its graph |
| `remix_backtest/data/` | The data provider interface; a synthetic provider; clients for Alpaca, FRED and SEC 13F filings; a provider built on those three |

There is no user interface and no order routing: the engine simulates, it does not trade.

## Install

Python 3.12 or newer.

```bash
pip install "remix-backtest @ git+https://github.com/AdrianYu/remix-backtest"
```

or, to work on it:

```bash
git clone https://github.com/AdrianYu/remix-backtest && cd remix-backtest
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

## Run a backtest

```python
import json
from remix_backtest import BacktestParams, Strategy, describe, run_backtest
from remix_backtest.data import SyntheticProvider

strategy = Strategy.model_validate(json.load(open("examples/strategies/steady_dividend_etf_rotation.json")))
print(describe(strategy))                      # what the rules do, in plain English

receipt = run_backtest(strategy, SyntheticProvider(), BacktestParams("2024-01-01", "2025-10-31", initial_cash=10_000, benchmark="SPY"))
print(receipt["summary"])                      # return, biggest drop, benchmark, and the rest
print(receipt["trades"][:3])                   # every trade, with its date, price and reason
```

`SyntheticProvider` makes up prices from a fixed seed. It needs no network and no account, and the tests run on it. Its
numbers mean nothing about any real market.

`python examples/run_backtest.py` does the same from the command line.

## Run it on real prices

`AlpacaProvider` reads from sources anyone can reach:

- **Alpaca Market Data** (a free account): daily bars for US stocks and funds from 2016 and for the main coins from
  2021, five-minute bars, and cash dividends. Set `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY`.
- **FRED**, the St. Louis Fed: Treasury yields, inflation measures and other macro series. No key needed;
  `FRED_API_KEY` adds first-published values with their real release dates.
- **The SEC** and OpenFIGI: investors' quarterly 13F filings. No key; set `SEC_CONTACT` to your own contact, as the
  SEC's fair-access policy asks.

```bash
export ALPACA_API_KEY_ID=... ALPACA_API_SECRET_KEY=...
REMIX_DATA_PROVIDER=alpaca python examples/run_backtest.py
```

It says so when asked for something those sources do not have: indices, commodities and currencies; earnings dates;
company fundamentals; the macro series the catalog names without a public source.

Prices are adjusted for splits and spin-offs and not for dividends; dividends are paid into the account as cash. A
different price source, even on the same adjustment, can differ by a few hundredths of a percent on a given day, and a
strategy that trades on a small price difference can then come out differently.

## Which code produced a number

`remix_backtest.build_info()` returns the package version and the commit of this repository the package was cut from.
An application that shows numbers computed by this engine can pin a commit and show it beside them, so a reader can
open the exact code that produced them. Every receipt carries the same facts in its `engine` key, with the revision
of the arithmetic.

The commit travels inside the package: a copy that comes out of a commit's archive (the `archive/<commit>.zip`
download, or a wheel built from it) has the commit written into `remix_backtest/_commit.py` by git itself. So an
application can ship the engine as a file inside its own release and still say which commit it runs. From a plain
checkout or an editable install the commit is not known and is reported as `None`.

## How the numbers are computed

- [`docs/how-a-backtest-is-computed.md`](docs/how-a-backtest-is-computed.md): what a rule may know and when, when and at what price a trade fills, costs, dividends, the benchmark, the five-minute rules, and the engine's revision history.
- [`docs/strategy-format.md`](docs/strategy-format.md): the strategy document.
- [`docs/receipt.md`](docs/receipt.md): everything in a receipt and how each metric is defined.

## Limits worth knowing

- A backtest's author can see the whole period while writing the rules. The receipt's "second half alone" figures only
  say whether the two halves of the period agree; they are not out-of-sample evidence.
- Trades fill at a bar's open or close plus a fixed slippage in basis points (hundredths of a percent). There is no
  order book, no partial fill and no market impact.
- Prices are not adjusted for dividends. Dividends are paid into the account as cash on the ex-dividend date when the
  provider has dividend records, and the receipt says whether it did.
- `user.python` nodes and custom operators run in a restricted namespace. That is a guard against mistakes, not a
  security boundary: run only strategies you trust.

## Use another data source

```python
from remix_backtest.data import register_provider

register_provider("my-feed", lambda: MyProvider())   # then REMIX_DATA_PROVIDER=my-feed
```

A provider implements `get_bars`, `default_window` and, for the operators that need them, `get_intraday_bars`,
`get_dividends`, `get_macro`, `get_events`, `get_fundamentals` and `expert_holdings`. See `remix_backtest/data/provider.py`.

## Reporting a wrong number

If you find a case where the engine computes something wrongly, open an issue with the strategy JSON, the period and
the provider. A number that is wrong is the most important kind of bug here.

## License

Apache-2.0. See [LICENSE](LICENSE).

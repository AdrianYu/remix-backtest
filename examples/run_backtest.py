"""Run one of the example strategies and print what the receipt says.

    python examples/run_backtest.py                              # made-up prices, no network
    REMIX_DATA_PROVIDER=alpaca python examples/run_backtest.py   # real prices (needs ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY)
    python examples/run_backtest.py examples/strategies/tech_dip_buyer.json
"""
import json
import sys
from pathlib import Path

from remix_backtest import BacktestParams, Strategy, build_info, describe, run_backtest
from remix_backtest.data import get_provider

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "strategies" / "steady_dividend_etf_rotation.json"
strategy = Strategy.model_validate(json.loads(path.read_text()))
provider = get_provider()
start, end = provider.default_window()

print(strategy.name)
print(describe(strategy))
receipt = run_backtest(strategy, provider, BacktestParams(start, end, initial_cash=10_000, benchmark="SPY"))
s = receipt["summary"]
print(f"\nprices: {provider.name}, {start} to {end}")
print(f"return {s['total_return']:+.1%}   benchmark (SPY) {s['benchmark_total_return']:+.1%}   biggest drop {s['max_drawdown']:.1%}   trades {len(receipt['trades'])}")
print(f"receipt {receipt['receipt_id']}, computed by {build_info()}")

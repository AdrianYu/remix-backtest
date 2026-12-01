import pytest

from remix_backtest.backtest import BacktestParams, run_backtest
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.graph import apply_ops, validate
from remix_backtest.graph.compile import GraphError
from remix_backtest.operators.user_code import UserCodeError, compile_user_fn

P = BacktestParams(start="2024-01-01", end="2024-12-31", initial_cash=10_000, benchmark=None)


def _with_user_node(strategy, code: str):
    """Insert a user.python node between `close` and `dips` in Tech Dip Buyer."""
    return apply_ops(strategy, [
        {"op": "add_node", "node": {"id": "custom", "op": "user.python", "params": {
            "code": code, "inputs": {"x": "panel"}, "output": "panel"}}},
        {"op": "connect", "source": "close", "target": "custom", "input": "x"},
        {"op": "connect", "source": "custom", "target": "dips", "input": "x"},
    ])


def test_causal_user_code_passes(tech_dip, provider):
    s = _with_user_node(tech_dip, "def run(x):\n    return x.rolling(5).mean()")
    assert validate(s) == []
    res = run_backtest(s, provider, P, receipts=ReceiptStore())
    assert not any("LOOKAHEAD" in w for w in res["warnings"]), res["warnings"]


def test_lookahead_is_flagged(tech_dip, provider):
    s = _with_user_node(tech_dip, "def run(x):\n    return x.shift(-1)")
    res = run_backtest(s, provider, P, receipts=ReceiptStore())
    assert any("LOOKAHEAD_SUSPECTED" in w for w in res["warnings"]), res["warnings"]


def test_imports_rejected():
    with pytest.raises(UserCodeError):
        compile_user_fn("import os\ndef run(x):\n    return x")


def test_missing_run_rejected():
    with pytest.raises(UserCodeError):
        compile_user_fn("def go(x):\n    return x")


def test_user_runtime_error_surfaces_as_graph_error(tech_dip, provider):
    s = _with_user_node(tech_dip, "def run(x):\n    return x / 0 + undefined_name")
    with pytest.raises(GraphError) as ei:
        run_backtest(s, provider, P, receipts=ReceiptStore())
    assert ei.value.errors[0].node_id == "custom"

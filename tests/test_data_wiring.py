"""Ticker checks at validation time: a provider's answer becomes a validation error, and an outage does not."""
import importlib

from remix_backtest.graph.validate import validate
from remix_backtest.schema import Strategy


validate_mod = importlib.import_module("remix_backtest.graph.validate")


def _uni(tickers):
    return Strategy.model_validate({"id": "u", "name": "u", "version": 1, "author": "demo", "lineage": {}, "description": None,
        "nodes": [{"id": "u", "op": "universe.static", "params": {"tickers": tickers}}, {"id": "px", "op": "source.prices", "params": {}},
                  {"id": "sig", "op": "signal.consecutive_down", "params": {"days": 3}}, {"id": "exec", "op": "execution.entry_exit", "params": {}}],
        "edges": [{"source": "u", "target": "px", "input": "universe"}, {"source": "px", "target": "sig", "input": "x"}, {"source": "sig", "target": "exec", "input": "entry"}]})


def test_ticker_checker_turns_provider_problems_into_validation_errors(monkeypatch):
    monkeypatch.setattr(validate_mod, "TICKER_CHECKER", lambda tickers: {t: "found as stock" for t in tickers if t.startswith("index:AAPL")})
    assert validate(_uni(["AAPL", "XLU"])) == []
    errs = validate(_uni(["index:AAPL", "XLU"]))
    assert [e.message for e in errs] == ["ticker 'index:AAPL': found as stock"] and errs[0].node_id == "u"
    monkeypatch.setattr(validate_mod, "TICKER_CHECKER", lambda tickers: (_ for _ in ()).throw(RuntimeError("provider down")))
    assert validate(_uni(["AAPL"])) == []  # an outage is not a validation error

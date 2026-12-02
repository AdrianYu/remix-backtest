"""remix-backtest: a backtest engine for trading strategies written as graphs of typed operators.

A strategy is a graph of typed operators (`schema`, `operators`, `graph`). `run_backtest` evaluates the graph over a
data provider's prices and simulates the account day by day (or five-minute bar by bar), and returns a receipt: the
record every number about the run is read from.
"""
from remix_backtest.backtest import RECEIPTS, BacktestParams, run_backtest
from remix_backtest.explain import describe
from remix_backtest.graph import ValidationError, validate
from remix_backtest.schema import Strategy

__version__ = "0.3.0"


def build_info() -> dict[str, str | None]:
    """Which engine this is: the package version and, when it was installed from the public repository at a pinned
    commit (`pip install "remix-backtest @ https://github.com/<owner>/remix-backtest/archive/<commit>.zip"` or a
    `git+https` URL), that commit. A site that shows numbers computed by this engine can show this beside them, so
    anyone can read the exact code that produced them. `commit` is None for an editable or local install."""
    import json
    import re
    from importlib import metadata

    commit = None
    try:
        raw = metadata.distribution("remix-backtest").read_text("direct_url.json")
        info = json.loads(raw) if raw else {}
        commit = (info.get("vcs_info") or {}).get("commit_id")
        if not commit:
            m = re.search(r"/archive/([0-9a-f]{40})\.(?:zip|tar\.gz)$", str(info.get("url") or ""))
            commit = m.group(1) if m else None
    except (metadata.PackageNotFoundError, ValueError):
        pass
    return {"package": "remix-backtest", "version": __version__, "commit": commit}


__all__ = ["BacktestParams", "RECEIPTS", "Strategy", "ValidationError", "build_info", "describe", "run_backtest", "validate", "__version__"]

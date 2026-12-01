"""Importing this package registers every built-in operator."""
from remix_backtest.operators import alt_sources, execution, portfolio, session, signals, sources, transforms, universe, user_code  # noqa: F401
from remix_backtest.operators.base import REGISTRY, EvalContext, OperatorSpec, ParamSpec, operator

__all__ = ["REGISTRY", "EvalContext", "OperatorSpec", "ParamSpec", "operator"]

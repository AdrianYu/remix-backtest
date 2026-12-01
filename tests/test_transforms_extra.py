"""Rolling high/low, combine and RSI: the operators the community strategies needed."""
import numpy as np
import pandas as pd

from remix_backtest.operators import REGISTRY
from remix_backtest.operators.base import EvalContext


def _ctx() -> EvalContext:
    dates = pd.bdate_range("2024-01-01", periods=40)
    return EvalContext(bars={}, dates=dates)


def _panel(values: list[float], name: str = "A") -> pd.DataFrame:
    return pd.DataFrame({name: values}, index=pd.bdate_range("2024-01-01", periods=len(values)))


def _run(name: str, inputs: dict, params: dict) -> pd.DataFrame:
    spec = REGISTRY.get(name)
    return spec.run(inputs, spec.resolve_params(params), _ctx())


def test_rolling_max_and_min_include_today():
    x = _panel([1.0, 3.0, 2.0, 5.0, 4.0])
    hi = _run("transform.rolling_max", {"x": x}, {"window": 3})["A"].tolist()
    lo = _run("transform.rolling_min", {"x": x}, {"window": 3})["A"].tolist()
    assert np.isnan(hi[0]) and np.isnan(hi[1]) and hi[2:] == [3.0, 5.0, 5.0]
    assert lo[2:] == [1.0, 2.0, 2.0]


def test_combine_arithmetic_scale_and_division_by_zero():
    a = _panel([10.0, 20.0, 30.0])
    b = _panel([2.0, 0.0, 5.0])
    assert _run("transform.combine", {"a": a, "b": b}, {"op": "subtract", "scale_b": 2.0})["A"].tolist() == [6.0, 20.0, 20.0]
    assert _run("transform.combine", {"a": a, "b": b}, {"op": "add"})["A"].tolist() == [12.0, 20.0, 35.0]
    assert _run("transform.combine", {"a": a, "b": b}, {"op": "multiply"})["A"].tolist() == [20.0, 0.0, 150.0]
    d = _run("transform.combine", {"a": a, "b": b}, {"op": "divide"})["A"].tolist()
    assert d[0] == 5.0 and np.isnan(d[1]) and d[2] == 6.0


def test_combine_keeps_only_shared_tickers():
    a = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=pd.bdate_range("2024-01-01", periods=2))
    b = pd.DataFrame({"B": [1.0, 1.0], "C": [9.0, 9.0]}, index=a.index)
    out = _run("transform.combine", {"a": a, "b": b}, {})
    assert list(out.columns) == ["B"] and out["B"].tolist() == [2.0, 3.0]


def test_rsi_bounds_and_direction():
    rising = _panel([float(i) for i in range(1, 31)])
    falling = _panel([float(30 - i) for i in range(30)])
    r_up = _run("transform.rsi", {"x": rising}, {"window": 4})["A"]
    r_down = _run("transform.rsi", {"x": falling}, {"window": 4})["A"]
    assert np.isnan(r_up.iloc[3]) and r_up.iloc[4:].eq(100.0).all()  # no down days: pinned at 100
    assert r_down.iloc[4:].eq(0.0).all()
    rng = np.random.default_rng(1)
    noisy = _panel(list(100 + np.cumsum(rng.normal(0, 1, 200))))
    r = _run("transform.rsi", {"x": noisy}, {"window": 14})["A"].dropna()
    assert len(r) == 200 - 14 and r.between(0.0, 100.0).all()
    assert 30 < r.mean() < 70


def test_rsi_matches_wilder_reference():
    # 15 closes from the textbook RSI(14) worked example: the first RSI value is 70.46 (Wilder, 1978; widely reproduced)
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28]
    r = _run("transform.rsi", {"x": _panel(closes)}, {"window": 14})["A"]
    assert abs(r.iloc[14] - 70.46) < 0.05


def test_catalog_lists_the_new_operators_publicly():
    names = {o.name for o in REGISTRY.all() if o.public}
    assert {"transform.rolling_max", "transform.rolling_min", "transform.combine", "transform.rsi"} <= names

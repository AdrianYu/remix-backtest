"""Transform operators: panel -> panel (or series). All backward-looking."""
from __future__ import annotations

from typing import Any

import pandas as pd

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType

_WINDOW = {"window": ParamSpec("int", default=20, min=1, max=1000, doc="Lookback in trading days")}


@operator(
    "transform.returns",
    category="transform",
    title="Daily returns",
    doc="Simple one-day percent change.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    describe=lambda p: "computes daily returns",
)
def returns(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].pct_change()


@operator(
    "transform.pct_change",
    category="transform",
    title="Percent change over window",
    doc="Percent change versus `window` days ago. A momentum measure.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params=_WINDOW,
    describe=lambda p: f"measures {p.get('window', 20)}-day momentum",
)
def pct_change(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].pct_change(params["window"])


@operator(
    "transform.rolling_mean",
    category="transform",
    title="Rolling mean",
    doc="Simple moving average over `window` days.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params=_WINDOW,
    describe=lambda p: f"smooths with a {p.get('window', 20)}-day moving average",
)
def rolling_mean(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].rolling(params["window"]).mean()


@operator(
    "transform.rolling_std",
    category="transform",
    title="Rolling volatility",
    doc="Standard deviation over `window` days.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params=_WINDOW,
    describe=lambda p: f"measures {p.get('window', 20)}-day volatility",
)
def rolling_std(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].rolling(params["window"]).std()


@operator(
    "transform.zscore",
    category="transform",
    title="Rolling z-score",
    doc="(x - rolling mean) / rolling std over `window` days.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params=_WINDOW,
    describe=lambda p: f"normalizes against the last {p.get('window', 20)} days",
)
def zscore(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x = inputs["x"]
    r = x.rolling(params["window"])
    return (x - r.mean()) / r.std()


@operator(
    "transform.lag",
    category="transform",
    title="Lag",
    doc="Today sees the value from `days` ago.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params={"days": ParamSpec("int", default=1, min=1, max=500)},
    describe=lambda p: f"looks back {p.get('days', 1)} day(s)",
)
def lag(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].shift(params["days"])


@operator(
    "transform.rank",
    category="transform",
    title="Cross-sectional rank",
    doc="Rank each day across tickers, 0 = lowest, 1 = highest.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    describe=lambda p: "ranks tickers against each other each day",
)
def rank(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].rank(axis=1, pct=True)


@operator(
    "transform.ewm",
    category="transform",
    title="Exponential moving average",
    doc="Exponentially weighted mean with the given span.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params={"span": ParamSpec("int", default=20, min=1, max=1000)},
    describe=lambda p: f"smooths with a {p.get('span', 20)}-day exponential average",
)
def ewm(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].ewm(span=params["span"], adjust=False).mean()


@operator(
    "transform.drawdown",
    category="transform",
    title="Drawdown from running high",
    doc="Fraction below the running maximum (0 at a new high).",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    describe=lambda p: "measures distance below the running high",
)
def drawdown(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x = inputs["x"]
    return x / x.cummax() - 1.0


@operator(
    "transform.where",
    category="transform",
    title="Keep where mask",
    doc="Keeps x where mask is true, NaN elsewhere.",
    inputs={"x": DataType.PANEL, "mask": DataType.MASK},
    output=DataType.PANEL,
    describe=lambda p: "keeps values only where the condition holds",
)
def where(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x, m = inputs["x"], inputs["mask"]
    cols = [c for c in x.columns if c in m.columns]
    return x[cols].where(m[cols].reindex(x.index).fillna(False).astype(bool))


@operator(
    "transform.mean_across",
    category="transform",
    title="Mean across tickers",
    doc="Collapses a panel to one series per day: the cross-sectional mean.",
    inputs={"x": DataType.PANEL},
    output=DataType.SERIES,
    describe=lambda p: "averages across tickers",
)
def mean_across(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.Series:
    return inputs["x"].mean(axis=1)


@operator(
    "transform.rolling_max",
    category="transform",
    title="Rolling high",
    doc="The highest value over the last `window` days, today included. Feed it the high field for a breakout line, or the close for the highest close.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params=_WINDOW,
    describe=lambda p: f"tracks the {p.get('window', 20)}-day high",
)
def rolling_max(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].rolling(params["window"]).max()


@operator(
    "transform.rolling_min",
    category="transform",
    title="Rolling low",
    doc="The lowest value over the last `window` days, today included.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params=_WINDOW,
    describe=lambda p: f"tracks the {p.get('window', 20)}-day low",
)
def rolling_min(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    return inputs["x"].rolling(params["window"]).min()


_COMBINE_WORDS = {"add": "adds", "subtract": "subtracts", "multiply": "multiplies by", "divide": "divides by"}


def _describe_combine(p: dict[str, Any]) -> str:
    op, k = p.get("op", "subtract"), float(p.get("scale_b", 1.0))
    b = "the second series" if k == 1.0 else f"{k:g} times the second series"
    return f"{_COMBINE_WORDS.get(op, op)} {b}"


@operator(
    "transform.combine",
    category="transform",
    title="Combine two series",
    doc="Arithmetic between two panels, ticker by ticker and day by day: a + b, a - b, a × b or a ÷ b, with `b` first multiplied by `scale_b`. "
        "Use it for distances (close minus a moving average), ratios (close divided by a moving average, then compare with 0.98) and bands "
        "(a 10-day high minus 2.5 times the average daily range). Division by zero gives no value.",
    inputs={"a": DataType.PANEL, "b": DataType.PANEL},
    output=DataType.PANEL,
    params={
        "op": ParamSpec("enum", default="subtract", choices=["add", "subtract", "multiply", "divide"], doc="Which arithmetic to apply, a <op> b"),
        "scale_b": ParamSpec("float", default=1.0, doc="Multiply b by this before combining (2.5 for 'minus 2.5 times the range')"),
    },
    describe=_describe_combine,
)
def combine(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    a: pd.DataFrame = inputs["a"]
    b: pd.DataFrame = inputs["b"]
    cols = [c for c in a.columns if c in b.columns]
    a2 = a[cols]
    b2 = b[cols].reindex(a.index) * float(params["scale_b"])
    op = params["op"]
    if op == "add":
        out = a2 + b2
    elif op == "subtract":
        out = a2 - b2
    elif op == "multiply":
        out = a2 * b2
    else:
        out = a2 / b2.replace(0.0, float("nan"))
    return out.replace([float("inf"), float("-inf")], float("nan"))


@operator(
    "transform.rsi",
    category="transform",
    title="Relative strength index (RSI)",
    doc="A 0 to 100 score of how one-sided recent price moves have been, over `window` days (Wilder's smoothing, the usual definition). "
        "Near 0 means almost every recent day fell, near 100 means almost every recent day rose; many posted rules buy under 30 and sell over 70.",
    inputs={"x": DataType.PANEL},
    output=DataType.PANEL,
    params={"window": ParamSpec("int", default=14, min=2, max=500, doc="Lookback in trading days; 14 is the common default, 2 to 4 for short-term pullback rules")},
    describe=lambda p: f"scores the last {p.get('window', 14)} days' moves from 0 (all down) to 100 (all up)",
)
def rsi(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    x: pd.DataFrame = inputs["x"]
    n = int(params["window"])
    delta = x.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)

    def _wilder(s: pd.DataFrame) -> pd.DataFrame:
        # Wilder's method: the first average is a plain mean of the first `n` changes, then each day blends
        # 1/n of the new change into the previous average. Seeding the recursion with that mean (and nothing before it)
        # reproduces the textbook values; a plain exponential average would start from the first change alone.
        seed = s.rolling(n).mean().shift(0)
        seeded = s.copy()
        seeded.iloc[: n + 1] = float("nan")
        if len(seeded) > n:
            seeded.iloc[n] = seed.iloc[n]
        return seeded.ewm(alpha=1.0 / n, adjust=False, ignore_na=True).mean()

    avg_up, avg_down = _wilder(up), _wilder(down)
    out = 100.0 - 100.0 / (1.0 + avg_up / avg_down.replace(0.0, float("nan")))
    return out.where(avg_down != 0.0, 100.0).where(~(avg_up.isna() | avg_down.isna()))


@operator(
    "transform.true_range",
    category="transform",
    title="True range",
    doc="Each day's full price range including any overnight gap: the largest of high minus low, high minus yesterday's close, and yesterday's close minus low. "
        "Average it with a rolling mean over 14 days for the ATR that many posted rules size their stops and bands with.",
    inputs={"high": DataType.PANEL, "low": DataType.PANEL, "close": DataType.PANEL},
    output=DataType.PANEL,
    describe=lambda p: "measures each day's full range, gaps included",
)
def true_range(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.DataFrame:
    high, low, close = inputs["high"], inputs["low"], inputs["close"]
    cols = [c for c in high.columns if c in low.columns and c in close.columns]
    h, lo = high[cols], low[cols].reindex(high.index)
    prev = close[cols].reindex(high.index).shift(1)
    a = h - lo
    b = (h - prev).abs()
    c = (lo - prev).abs()
    out = pd.concat([a, b, c], axis=1, keys=["a", "b", "c"]).T.groupby(level=1).max().T
    return out.reindex(index=high.index, columns=cols)



@operator(
    "transform.tiers",
    category="transform",
    title="Three-level dial",
    doc="Turns one series into one of three numbers: `above` when the series is above `high`, `below` when it is under `low`, "
        "`middle` otherwise (and before the series has a value). Use it to scale recurring purchases: for example the energy "
        "stocks' one-month return above 2% gives 2.0 (buy twice as much), under 0.5% gives 0.5 (buy half), otherwise 1.0.",
    inputs={"x": DataType.SERIES},
    output=DataType.SERIES,
    params={
        "low": ParamSpec("float", default=0.0, doc="Below this, the output is `below`"),
        "high": ParamSpec("float", default=0.0, doc="Above this, the output is `above`"),
        "below": ParamSpec("float", default=0.5, doc="Output when the series is under `low`"),
        "middle": ParamSpec("float", default=1.0, doc="Output in between, and before the series has a value"),
        "above": ParamSpec("float", default=2.0, doc="Output when the series is above `high`"),
    },
    describe=lambda p: f"gives {p.get('above', 2.0):g} above {p.get('high', 0.0):g}, {p.get('below', 0.5):g} under {p.get('low', 0.0):g}, otherwise {p.get('middle', 1.0):g}",
)
def tiers(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> pd.Series:
    if float(params["low"]) > float(params["high"]):
        raise ValueError("transform.tiers needs low <= high")
    x: pd.Series = inputs["x"]
    out = pd.Series(float(params["middle"]), index=x.index, dtype=float)
    out[x > float(params["high"])] = float(params["above"])
    out[x < float(params["low"])] = float(params["below"])
    return out

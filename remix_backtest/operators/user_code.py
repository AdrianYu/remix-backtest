"""User-defined Python operator node.

`user.python` declares its own input/output types in params and carries a code
string defining `def run(**inputs)`. Execution is in a restricted namespace
(no imports beyond pandas/numpy aliases, limited builtins). This is NOT a
security boundary: run only code you trust. The causal check in
`causal_check` is the first line of defense against look-ahead.
"""
from __future__ import annotations

import builtins
from typing import Any, Callable

import numpy as np
import pandas as pd

from remix_backtest.operators.base import EvalContext, ParamSpec, operator
from remix_backtest.schema import DataType

_SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list",
        "map", "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        "isinstance", "True", "False", "None",
    )
    if hasattr(builtins, k)
}


class UserCodeError(ValueError):
    pass


def compile_user_fn(code: str) -> Callable[..., Any]:
    if "import" in code.split("#")[0] and ("import " in code or "__import__" in code):
        raise UserCodeError("imports are not allowed in user operators; use the provided `pd` and `np`")
    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "pd": pd, "np": np}
    try:
        exec(compile(code, "<user.python>", "exec"), ns)  # noqa: S102 - sandboxing is a known v1 gap
    except SyntaxError as e:
        raise UserCodeError(f"syntax error in user code: {e.msg} (line {e.lineno})") from e
    fn = ns.get("run")
    if not callable(fn):
        raise UserCodeError("user code must define `def run(**inputs)`")
    return fn


def _coerce(out: Any, output_type: str) -> Any:
    if output_type == DataType.MASK.value:
        if isinstance(out, pd.DataFrame):
            return out.fillna(False).astype(bool)
        raise UserCodeError("mask output must be a DataFrame")
    if output_type in (DataType.PANEL.value, DataType.WEIGHTS.value):
        if isinstance(out, pd.DataFrame):
            return out.astype(float)
        raise UserCodeError(f"{output_type} output must be a DataFrame")
    if output_type == DataType.SERIES.value:
        if isinstance(out, pd.Series):
            return out.astype(float)
        raise UserCodeError("series output must be a Series")
    if output_type == DataType.SCALAR.value:
        return float(out)
    raise UserCodeError(f"unsupported output type {output_type!r}")


@operator(
    "user.python",
    category="user",
    title="Python operator",
    doc="Your own operator. Define `def run(**inputs)` using `pd` and `np`. Inputs and output types are declared in params.",
    inputs={},  # declared per node in params["inputs"]
    output=DataType.PANEL,  # overridden per node by params["output"]
    params={
        "code": ParamSpec("code", default="def run(x):\n    return x", doc="Python source defining run(**inputs)"),
        "inputs": ParamSpec("mapping", default={"x": "panel"}, doc="Input port name -> type"),
        "output": ParamSpec("enum", default="panel", choices=[t.value for t in DataType if t != DataType.ORDERS]),
    },
    describe=lambda p: "applies a custom operator",
    public=False,
)
def python(inputs: dict[str, Any], params: dict[str, Any], ctx: EvalContext) -> Any:
    fn = compile_user_fn(params["code"])
    try:
        out = fn(**inputs)
    except Exception as e:  # noqa: BLE001 - surface any user error as a node error
        raise UserCodeError(f"user code raised {type(e).__name__}: {e}") from e
    return _coerce(out, params["output"])


def causal_check(params: dict[str, Any], inputs: dict[str, Any], full_output: Any, n_samples: int = 5) -> list[str]:
    """user.python wrapper around `causal_check_fn`."""
    return causal_check_fn(compile_user_fn(params["code"]), inputs, {}, full_output, params["output"], n_samples)


def causal_check_fn(fn: Callable[..., Any], inputs: dict[str, Any], params: dict[str, Any], full_output: Any,
                    output_type: str, n_samples: int = 5) -> list[str]:
    """Re-run `fn(**inputs, **params)` on inputs truncated to <= t for sampled dates and compare the last row
    with the vectorized result. A mismatch suggests the code looks ahead. Returns warning strings (empty = passed)."""
    if not isinstance(full_output, (pd.DataFrame, pd.Series)):
        return ["CUSTOM_NODE_NOT_CAUSALLY_VERIFIED: non-frame output"]
    frames = {k: v for k, v in inputs.items() if isinstance(v, (pd.DataFrame, pd.Series))}
    if not frames:
        return []
    idx = full_output.index
    if len(idx) < 10:
        return ["CUSTOM_NODE_NOT_CAUSALLY_VERIFIED: too few dates"]
    positions = np.linspace(len(idx) // 2, len(idx) - 1, n_samples, dtype=int)
    warnings: list[str] = []
    for pos in positions:
        t = idx[pos]
        truncated = {k: (v.loc[:t] if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in inputs.items()}
        try:
            part = _coerce(fn(**truncated, **params), output_type)
        except Exception as e:  # noqa: BLE001
            return [f"CUSTOM_NODE_NOT_CAUSALLY_VERIFIED: re-run failed ({type(e).__name__})"]
        a = part.loc[t] if isinstance(part, (pd.DataFrame, pd.Series)) else part
        b = full_output.loc[t]
        if isinstance(a, pd.Series):
            a = a.reindex(b.index) if isinstance(b, pd.Series) else a
            same = np.allclose(a.fillna(0).to_numpy(dtype=float), pd.Series(b).fillna(0).to_numpy(dtype=float), equal_nan=True) and (a.isna() == pd.Series(b).isna()).all()
        else:
            same = (pd.isna(a) and pd.isna(b)) or np.isclose(float(a), float(b))
        if not same:
            warnings.append(f"LOOKAHEAD_SUSPECTED: output at {t.date()} changes when future data is removed")
            break
    return warnings

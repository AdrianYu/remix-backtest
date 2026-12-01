"""Custom operators: written to a typed request and admitted only through the gates here.

Whoever wants a new operator (a person, or an assistant that composes strategies) does not hand over code to be
trusted. They submit an `OperatorRequest` (typed I/O, params, semantics, examples, causality); a builder writes `operator.py` (a `run(**inputs, **params)` function) and
`tests.py` (a `test(run, pd, np)` function); `check_operator` runs the gates. Only an
operator that passes every gate is registered, as `custom.<name>`.
"""
from __future__ import annotations

import re
from typing import Any, Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from remix_backtest.operators.base import REGISTRY, EvalContext, OperatorSpec, ParamSpec
from remix_backtest.operators.user_code import UserCodeError, _coerce, causal_check_fn, compile_user_fn
from remix_backtest.schema import DataType

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
PORT_RE = re.compile(r"^[a-z][a-z0-9_]{0,20}$")
IO_TYPES = tuple(t.value for t in DataType if t != DataType.ORDERS)
PARAM_TYPES = ("int", "float", "bool", "string", "enum")
BANNED = ("import", "__", "open(", "exec(", "eval(", "compile(", "globals(", "locals(", "getattr(", "setattr(")


class ParamRequest(BaseModel):
    type: str
    default: Any = None
    doc: str = ""
    choices: list[str] | None = None

    @field_validator("type")
    @classmethod
    def _type(cls, v: str) -> str:
        if v not in PARAM_TYPES:
            raise ValueError(f"param type must be one of {PARAM_TYPES}")
        return v


class OperatorRequest(BaseModel):
    """What the assistant submits. Validated before anything is built; the spec is the contract the builder implements."""

    name: str = Field(description="slug, becomes custom.<name>")
    purpose: str = Field(min_length=10, max_length=400)
    inputs: dict[str, str] = Field(min_length=1, max_length=4)
    output: str
    params: dict[str, ParamRequest] = Field(default_factory=dict, max_length=6)
    semantics: str = Field(min_length=20, max_length=2000, description="exactly what the output is, row by row")
    examples: list[str] = Field(min_length=1, max_length=5, description="worked examples the builder turns into tests")
    causality: str = Field(min_length=10, max_length=600, description="which past rows the output at t may depend on")

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("name must be a slug: lowercase letters, digits, underscores, 3 to 41 chars")
        return v

    @field_validator("inputs")
    @classmethod
    def _inputs(cls, v: dict[str, str]) -> dict[str, str]:
        for port, t in v.items():
            if not PORT_RE.match(port):
                raise ValueError(f"input port '{port}' must be a slug")
            if t not in IO_TYPES:
                raise ValueError(f"input '{port}' type must be one of {IO_TYPES}")
        return v

    @field_validator("output")
    @classmethod
    def _output(cls, v: str) -> str:
        if v not in IO_TYPES:
            raise ValueError(f"output type must be one of {IO_TYPES}")
        return v

    @property
    def operator_name(self) -> str:
        return f"custom.{self.name}"


# ---------------------------------------------------------------- compile + run

def compile_operator(code: str) -> Callable[..., Any]:
    """Same restricted namespace as user.python; must define run(**inputs, **params)."""
    low = code
    for token in BANNED:
        if token in low:
            raise UserCodeError(f"'{token.strip('(')}' is not allowed in an operator")
    return compile_user_fn(code)


def make_spec(req: OperatorRequest, fn: Callable[..., Any], author: str = "") -> OperatorSpec:
    params = {k: ParamSpec(p.type, default=p.default, doc=p.doc, choices=p.choices) for k, p in req.params.items()}
    output = DataType(req.output)

    def run(inputs: dict[str, Any], params_: dict[str, Any], ctx: EvalContext) -> Any:
        try:
            out = fn(**inputs, **params_)
        except Exception as e:  # noqa: BLE001
            raise UserCodeError(f"{req.operator_name} raised {type(e).__name__}: {e}") from e
        return _coerce(out, req.output)

    doc = req.purpose if not author else f"{req.purpose} (built for @{author})"
    return OperatorSpec(name=req.operator_name, category="custom", title=req.name.replace("_", " "), doc=doc,
                        inputs={k: DataType(v) for k, v in req.inputs.items()}, output=output, params=params,
                        run=run, describe=lambda p: req.purpose[0].lower() + req.purpose[1:].rstrip("."), public=False)


# ---------------------------------------------------------------- the gates

def synthetic_inputs(req: OperatorRequest, n_dates: int = 120, tickers: tuple[str, ...] = ("AAA", "BBB", "CCC", "DDD"), seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    out: dict[str, Any] = {}
    for port, t in req.inputs.items():
        if t == "panel":
            out[port] = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_dates, len(tickers))), axis=0)), index=dates, columns=list(tickers))
        elif t == "mask":
            out[port] = pd.DataFrame(rng.random((n_dates, len(tickers))) > 0.5, index=dates, columns=list(tickers))
        elif t == "weights":
            out[port] = pd.DataFrame(1.0 / len(tickers), index=dates, columns=list(tickers))
        elif t == "series":
            out[port] = pd.Series(np.cumsum(rng.normal(0, 1, n_dates)), index=dates)
        else:
            out[port] = 1.0
    return out


def _default_params(req: OperatorRequest) -> dict[str, Any]:
    return {k: p.default for k, p in req.params.items()}


def _shape_ok(out: Any, output_type: str, inputs: dict[str, Any]) -> str | None:
    frames = [v for v in inputs.values() if isinstance(v, (pd.DataFrame, pd.Series))]
    dates = frames[0].index if frames else None
    cols = next((v.columns for v in frames if isinstance(v, pd.DataFrame)), None)
    if output_type in ("panel", "mask", "weights"):
        if dates is not None and not out.index.equals(dates):
            return "output index must equal the input dates"
        if cols is not None and list(out.columns) != list(cols):
            return "output columns must equal the input tickers"
        if output_type == "mask" and out.dtypes.ne(bool).any():
            return "mask output must be boolean"
    elif output_type == "series" and dates is not None and not out.index.equals(dates):
        return "series output index must equal the input dates"
    return None


def check_operator(req: OperatorRequest, code: str, tests: str) -> dict[str, Any]:
    """The gates, in order. Returns {passed, checks: [{name, ok, detail}]}. Stops at the first gate
    that cannot be passed through (no compile, no run); later gates still report when earlier ones are soft."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"name": name, "ok": ok, "detail": detail})
        return ok

    try:
        fn = compile_operator(code)
        add("compiles", True, "defines run() in the restricted namespace")
    except UserCodeError as e:
        add("compiles", False, str(e))
        return {"passed": False, "checks": checks}

    inputs = synthetic_inputs(req)
    params = _default_params(req)
    try:
        out = _coerce(fn(**inputs, **params), req.output)
        add("runs_on_synthetic_data", True, f"output type {req.output}")
    except Exception as e:  # noqa: BLE001
        add("runs_on_synthetic_data", False, f"{type(e).__name__}: {e}")
        return {"passed": False, "checks": checks}

    shape = _shape_ok(out, req.output, inputs)
    add("output_shape", shape is None, shape or "index and columns match the inputs")

    try:
        again = _coerce(fn(**inputs, **params), req.output)
        same = (out.equals(again) if isinstance(out, (pd.DataFrame, pd.Series)) else out == again)
        add("deterministic", bool(same), "" if same else "two runs on the same inputs differ")
    except Exception as e:  # noqa: BLE001
        add("deterministic", False, f"{type(e).__name__}: {e}")

    ws = causal_check_fn(fn, inputs, params, out, req.output)
    add("causal", not ws, "; ".join(ws) if ws else "output at t does not change when later rows are removed")

    try:
        for token in BANNED:
            if token in tests:
                raise UserCodeError(f"'{token.strip('(')}' is not allowed in tests")
        tns: dict[str, Any] = {"__builtins__": compile_user_fn.__globals__["_SAFE_BUILTINS"] | {"AssertionError": AssertionError, "Exception": Exception}, "pd": pd, "np": np}
        exec(compile(tests, "<tests>", "exec"), tns)  # noqa: S102
        test_fn = tns.get("test")
        if not callable(test_fn):
            raise UserCodeError("tests must define `def test(run, pd, np)`")
        test_fn(fn, pd, np)
        add("spec_tests", True, "the builder's tests from the spec examples pass")
    except AssertionError as e:
        add("spec_tests", False, f"assertion failed: {e}" if str(e) else "an assertion failed")
    except Exception as e:  # noqa: BLE001
        add("spec_tests", False, f"{type(e).__name__}: {e}")

    return {"passed": all(c["ok"] for c in checks), "checks": checks}


# ---------------------------------------------------------------- registry

def register_operator(req: OperatorRequest, code: str, author: str = "") -> OperatorSpec:
    if REGISTRY.has(req.operator_name):
        raise ValueError(f"operator '{req.operator_name}' already exists")
    spec = make_spec(req, compile_operator(code), author)
    REGISTRY.register(spec)
    return spec


def unregister_operator(name: str) -> None:
    REGISTRY.unregister(name)

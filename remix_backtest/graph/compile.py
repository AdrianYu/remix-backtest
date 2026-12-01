"""Topological ordering and vectorized evaluation of a strategy graph.

Every node's output is memoized by a content hash of (op, params, input hashes),
so re-running after a one-parameter edit recomputes only the affected subgraph.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from remix_backtest.graph.validate import ValidationError, validate
from remix_backtest.operators import REGISTRY, EvalContext
from remix_backtest.operators.user_code import causal_check
from remix_backtest.schema import Strategy


class GraphError(ValueError):
    def __init__(self, errors: list[ValidationError]):
        self.errors = errors
        super().__init__("; ".join(e.message for e in errors))


def topological_order(s: Strategy) -> list[str]:
    indeg = {n.id: 0 for n in s.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in s.nodes}
    for e in s.edges:
        adj[e.source].append(e.target)
        indeg[e.target] += 1
    order: list[str] = []
    ready = sorted(n for n, d in indeg.items() if d == 0)
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
        ready.sort()
    if len(order) != len(s.nodes):
        raise GraphError([ValidationError("graph has a cycle")])
    return order


def _hash_frame(x: Any) -> str:
    if isinstance(x, (pd.DataFrame, pd.Series)):
        h = pd.util.hash_pandas_object(x if isinstance(x, pd.Series) else x.stack(future_stack=True), index=True)
        return hashlib.sha1(h.to_numpy().tobytes()).hexdigest()[:16]
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


class NodeCache:
    """Process-local memo: content hash -> output. Swap for disk/redis later."""

    def __init__(self) -> None:
        self._d: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        v = self._d.get(key)
        if v is not None:
            self.hits += 1
        else:
            self.misses += 1
        return v

    def put(self, key: str, value: Any) -> None:
        self._d[key] = value


@dataclass
class EvalResult:
    outputs: dict[str, Any]
    order: list[str]
    execution_node: str
    warnings: list[str] = field(default_factory=list)
    node_hashes: dict[str, str] = field(default_factory=dict)


def evaluate(s: Strategy, ctx: EvalContext, cache: NodeCache | None = None, check_causal: bool = True) -> EvalResult:
    errors = validate(s)
    if errors:
        raise GraphError(errors)
    cache = cache or NodeCache()
    nodes = s.node_map()
    order = topological_order(s)
    data_hash = _hash_frame(ctx.field("close"))
    outputs: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    warnings: list[str] = []
    exec_id = next(n.id for n in s.nodes if n.op.startswith("execution."))

    for nid in order:
        node = nodes[nid]
        spec = REGISTRY.get(node.op)
        params = spec.resolve_params(node.params)
        inputs = {port: outputs[src] for port, src in s.inputs_of(nid).items()}
        key = hashlib.sha1(json.dumps({
            "op": node.op, "params": params, "data": data_hash,
            "inputs": {p: hashes[src] for p, src in s.inputs_of(nid).items()},
        }, sort_keys=True, default=str).encode()).hexdigest()
        hashes[nid] = key
        cached = cache.get(key)
        if cached is not None:
            outputs[nid] = cached
            continue
        try:
            out = spec.run(inputs, params, ctx)  # type: ignore[misc]
        except Exception as e:  # noqa: BLE001
            raise GraphError([ValidationError(f"{node.op} failed: {e}", node_id=nid)]) from e
        if node.op == "user.python":
            if check_causal:
                ws = causal_check(params, inputs, out)
                warnings.extend(f"{w} (node '{nid}')" for w in ws)
            else:
                warnings.append(f"CUSTOM_NODE_NOT_CAUSALLY_VERIFIED: node '{nid}'")
        outputs[nid] = out
        cache.put(key, out)

    return EvalResult(outputs=outputs, order=order, execution_node=exec_id, warnings=warnings, node_hashes=hashes)

"""Edit operations on a strategy graph.

The assistant never regenerates a strategy; it applies these ops to the working
draft. Each op is a small dict. `apply_ops` returns a new Strategy and never
mutates the input.

Ops:
  {"op": "add_node", "node": {...Node...}}
  {"op": "remove_node", "id": "..."}               # also removes its edges
  {"op": "set_param", "id": "...", "param": "...", "value": ...}
  {"op": "set_label", "id": "...", "label": "..."}
  {"op": "connect", "source": "...", "target": "...", "input": "..."}   # replaces any edge on that port
  {"op": "disconnect", "target": "...", "input": "..."}
  {"op": "replace_op", "id": "...", "new_op": "...", "params": {...}}  # keeps id and edges
  {"op": "set_bar", "bar": "5m"}                    # the strategy's bar size: "1d" (daily) or "5m"
"""
from __future__ import annotations

from typing import Any

from remix_backtest.schema import Edge, Node, Strategy


class OpError(ValueError):
    pass


def apply_ops(s: Strategy, ops: list[dict[str, Any]]) -> Strategy:
    doc = s.model_dump()
    for i, op in enumerate(ops):
        kind = op.get("op")
        try:
            _apply_one(doc, op)
        except KeyError as e:
            raise OpError(f"op #{i} ({kind}): missing field {e}") from e
    return Strategy.model_validate(doc)


def _node_idx(doc: dict[str, Any], nid: str) -> int:
    for i, n in enumerate(doc["nodes"]):
        if n["id"] == nid:
            return i
    raise OpError(f"no node '{nid}'")


def _apply_one(doc: dict[str, Any], op: dict[str, Any]) -> None:
    kind = op["op"]
    if kind == "add_node":
        node = Node.model_validate(op["node"])
        if any(n["id"] == node.id for n in doc["nodes"]):
            raise OpError(f"node '{node.id}' already exists")
        doc["nodes"].append(node.model_dump())
    elif kind == "remove_node":
        i = _node_idx(doc, op["id"])
        doc["nodes"].pop(i)
        doc["edges"] = [e for e in doc["edges"] if e["source"] != op["id"] and e["target"] != op["id"]]
    elif kind == "set_param":
        i = _node_idx(doc, op["id"])
        doc["nodes"][i]["params"][op["param"]] = op["value"]
    elif kind == "set_label":
        i = _node_idx(doc, op["id"])
        doc["nodes"][i]["label"] = op["label"]
    elif kind == "connect":
        _node_idx(doc, op["source"])
        _node_idx(doc, op["target"])
        doc["edges"] = [e for e in doc["edges"] if not (e["target"] == op["target"] and e["input"] == op["input"])]
        doc["edges"].append(Edge(source=op["source"], target=op["target"], input=op["input"]).model_dump())
    elif kind == "disconnect":
        before = len(doc["edges"])
        doc["edges"] = [e for e in doc["edges"] if not (e["target"] == op["target"] and e["input"] == op["input"])]
        if len(doc["edges"]) == before:
            raise OpError(f"no edge into '{op['target']}.{op['input']}'")
    elif kind == "replace_op":
        i = _node_idx(doc, op["id"])
        doc["nodes"][i]["op"] = op["new_op"]
        doc["nodes"][i]["params"] = dict(op.get("params") or {})
    elif kind == "set_bar":
        if op["bar"] not in ("1d", "5m"):
            raise OpError(f"bar must be '1d' (daily) or '5m' (five-minute bars), got {op['bar']!r}")
        doc["bar"] = op["bar"]
    else:
        raise OpError(f"unknown op kind '{kind}'")

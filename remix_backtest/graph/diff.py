"""Graph diff between two strategy versions."""
from __future__ import annotations

from typing import Any

from remix_backtest.schema import Strategy


def diff(a: Strategy, b: Strategy) -> dict[str, Any]:
    an, bn = a.node_map(), b.node_map()
    added = sorted(set(bn) - set(an))
    removed = sorted(set(an) - set(bn))
    changed: list[dict[str, Any]] = []
    for nid in sorted(set(an) & set(bn)):
        x, y = an[nid], bn[nid]
        changes: list[dict[str, Any]] = []
        if x.op != y.op:
            changes.append({"param": "op", "from": x.op, "to": y.op})
        for k in sorted(set(x.params) | set(y.params)):
            if x.params.get(k) != y.params.get(k):
                changes.append({"param": k, "from": x.params.get(k), "to": y.params.get(k)})
        if (x.label or None) != (y.label or None):
            changes.append({"param": "label", "from": x.label, "to": y.label})
        if changes:
            changed.append({"id": nid, "changes": changes})

    def ekey(e: Any) -> tuple[str, str, str]:
        return (e.source, e.target, e.input)

    ae = {ekey(e): e for e in a.edges}
    be = {ekey(e): e for e in b.edges}
    added_edges = [{"source": k[0], "target": k[1], "input": k[2]} for k in sorted(set(be) - set(ae))]
    removed_edges = [{"source": k[0], "target": k[1], "input": k[2]} for k in sorted(set(ae) - set(be))]
    bar = {"bar": {"from": a.bar, "to": b.bar}} if a.bar != b.bar else {}  # present only when the bar size changed
    return {
        **bar,
        "added_nodes": added,
        "removed_nodes": removed,
        "changed_nodes": changed,
        "added_edges": added_edges,
        "removed_edges": removed_edges,
    }

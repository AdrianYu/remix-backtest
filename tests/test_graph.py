from remix_backtest.graph import apply_ops, diff, topological_order, validate
from remix_backtest.schema import Edge, Node, Strategy


def test_mockup_strategies_validate(tech_dip, etf_rotation, etf_remix):
    for s in (tech_dip, etf_rotation, etf_remix):
        assert validate(s) == [], [e.message for e in validate(s)]


def test_topological_order_ends_at_execution(etf_rotation):
    assert topological_order(etf_rotation)[-1] == "exec"


def test_missing_input_is_reported(tech_dip):
    broken = apply_ops(tech_dip, [{"op": "disconnect", "target": "dips", "input": "x"}])
    msgs = [e.message for e in validate(broken)]
    assert any("not connected" in m for m in msgs)


def test_type_mismatch_is_reported(tech_dip):
    # wire the mask output of `dips` into a panel input
    broken = apply_ops(tech_dip, [
        {"op": "add_node", "node": {"id": "sma", "op": "transform.rolling_mean", "params": {"window": 5}}},
        {"op": "connect", "source": "dips", "target": "sma", "input": "x"},
    ])
    msgs = [e.message for e in validate(broken)]
    assert any("type mismatch" in m for m in msgs)


def test_cycle_is_reported():
    s = Strategy(id="c", name="c", nodes=[
        Node(id="u", op="universe.static", params={"tickers": ["A"]}),
        Node(id="p", op="source.prices"),
        Node(id="a", op="transform.returns"),
        Node(id="b", op="transform.rolling_mean", params={"window": 3}),
        Node(id="x", op="execution.entry_exit"),
        Node(id="m", op="signal.greater_than"),
    ], edges=[
        Edge(source="u", target="p", input="universe"),
        Edge(source="a", target="b", input="x"),
        Edge(source="b", target="a", input="x"),
        Edge(source="p", target="m", input="x"),
        Edge(source="m", target="x", input="entry"),
    ])
    assert any("cycle" in e.message for e in validate(s))


def test_exactly_one_execution_node(tech_dip):
    broken = apply_ops(tech_dip, [{"op": "remove_node", "id": "exec"}])
    assert any("exactly one execution" in e.message for e in validate(broken))


def test_ops_set_param_and_diff(tech_dip, etf_remix):
    edited = apply_ops(tech_dip, [{"op": "set_param", "id": "exec", "param": "stop_loss", "value": -0.015}])
    d = diff(tech_dip, edited)
    assert d["added_nodes"] == [] and d["removed_nodes"] == []
    assert d["changed_nodes"] == [{"id": "exec", "changes": [{"param": "stop_loss", "from": -0.02, "to": -0.015}]}]
    # the shipped remix differs from its parent in universe and stop loss only
    d2 = diff(tech_dip, etf_remix)
    changed = {c["id"]: {ch["param"] for ch in c["changes"]} for c in d2["changed_nodes"]}
    assert changed == {"universe": {"tickers", "label"}, "exec": {"stop_loss"}}
    assert d2["added_edges"] == [] and d2["removed_edges"] == []


def test_ops_do_not_mutate_input(tech_dip):
    before = tech_dip.model_dump()
    apply_ops(tech_dip, [{"op": "set_param", "id": "exec", "param": "max_positions", "value": 2}])
    assert tech_dip.model_dump() == before

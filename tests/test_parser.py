"""Tests for the OPTL parser."""

from optl.parser import parse
from optl.ast_nodes import (
    NumberNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, ConstraintNode,
    SubjectToNode, SolveNode,
)


def test_problem_statement():
    nodes = parse("PROBLEM myModel")
    assert nodes == [ProblemNode(name="myModel")]


def test_param_number():
    nodes = parse("PARAM n = 5")
    assert nodes == [ParamNode(name="n", value=5)]


def test_param_float():
    nodes = parse("PARAM rate = 3.14")
    assert nodes == [ParamNode(name="rate", value=3.14)]


def test_param_string():
    nodes = parse('PARAM label = "hello"')
    assert nodes == [ParamNode(name="label", value="hello")]


def test_param_list():
    nodes = parse("PARAM weights = [10, 20, 30]")
    assert nodes == [ParamNode(name="weights", value=[10, 20, 30])]


def test_var_binary():
    nodes = parse("VAR x BINARY")
    assert nodes == [VarNode(name="x", size=None, vartype="BINARY", lb=None, ub=None)]


def test_var_array_with_bounds():
    nodes = parse("VAR x[n] INTEGER >= 0 <= 100")
    node = nodes[0]
    assert isinstance(node, VarNode)
    assert node.name == "x"
    assert isinstance(node.size, IdentNode)
    assert node.size.name == "n"
    assert node.vartype == "INTEGER"
    assert node.lb == NumberNode(value=0)
    assert node.ub == NumberNode(value=100)


def test_var_default_continuous():
    nodes = parse("VAR y")
    assert nodes == [VarNode(name="y", size=None, vartype="CONTINUOUS", lb=None, ub=None)]


def test_maximize():
    nodes = parse("MAXIMIZE x + y")
    assert len(nodes) == 1
    obj = nodes[0]
    assert isinstance(obj, ObjectiveNode)
    assert obj.sense == "MAXIMIZE"
    assert isinstance(obj.expr, BinOpNode)
    assert obj.expr.op == "+"


def test_minimize():
    nodes = parse("MINIMIZE x - y")
    obj = nodes[0]
    assert isinstance(obj, ObjectiveNode)
    assert obj.sense == "MINIMIZE"


def test_sum_expression():
    nodes = parse("MAXIMIZE SUM(x[i] FOR i IN 0..n)")
    obj = nodes[0]
    assert isinstance(obj, ObjectiveNode)
    s = obj.expr
    assert isinstance(s, SumNode)
    assert s.var == "i"
    assert s.start == NumberNode(value=0)
    assert isinstance(s.end, IdentNode)


def test_constraint_with_label():
    src = "SUBJECT TO\n  limit: x + y <= 100"
    nodes = parse(src)
    st = nodes[0]
    assert isinstance(st, SubjectToNode)
    assert len(st.constraints) == 1
    c = st.constraints[0]
    assert c.label == "limit"
    assert c.op == "<="


def test_constraint_without_label():
    src = "SUBJECT TO\n  x >= 0"
    nodes = parse(src)
    c = nodes[0].constraints[0]
    assert c.label is None
    assert c.op == ">="


def test_solve():
    nodes = parse("SOLVE WITH PULP")
    assert nodes == [SolveNode(solver="PULP")]


def test_operator_precedence():
    nodes = parse("MAXIMIZE a + b * c")
    obj = nodes[0]
    # Should parse as a + (b * c)
    assert isinstance(obj.expr, BinOpNode)
    assert obj.expr.op == "+"
    assert isinstance(obj.expr.right, BinOpNode)
    assert obj.expr.right.op == "*"


def test_parenthesized_expression():
    nodes = parse("MAXIMIZE (a + b) * c")
    obj = nodes[0]
    assert isinstance(obj.expr, BinOpNode)
    assert obj.expr.op == "*"
    assert isinstance(obj.expr.left, BinOpNode)
    assert obj.expr.left.op == "+"


def test_full_knapsack(knapsack_source: str):
    nodes = parse(knapsack_source)
    types = [type(n).__name__ for n in nodes]
    assert "ProblemNode" in types
    assert "ParamNode" in types
    assert "VarNode" in types
    assert "ObjectiveNode" in types
    assert "SubjectToNode" in types
    assert "SolveNode" in types


def test_full_production(production_source: str):
    nodes = parse(production_source)
    assert len(nodes) >= 6


def test_full_transportation(transportation_source: str):
    nodes = parse(transportation_source)
    st = [n for n in nodes if isinstance(n, SubjectToNode)][0]
    assert len(st.constraints) == 5


def test_full_diet(diet_source: str):
    nodes = parse(diet_source)
    obj = [n for n in nodes if isinstance(n, ObjectiveNode)][0]
    assert obj.sense == "MINIMIZE"


def test_syntax_error_message():
    try:
        parse("PROBLEM")
        assert False, "Should have raised SyntaxError"
    except SyntaxError as e:
        assert "expected" in str(e).lower() or "unexpected" in str(e).lower()


def test_multiple_constraints():
    src = """SUBJECT TO
  c1: x <= 10
  c2: y >= 5
  c3: x + y == 12"""
    nodes = parse(src)
    st = nodes[0]
    assert isinstance(st, SubjectToNode)
    assert len(st.constraints) == 3
    assert st.constraints[0].label == "c1"
    assert st.constraints[1].label == "c2"
    assert st.constraints[2].label == "c3"

"""Tests for the OPTL backends."""

from optl import compile_optl
from optl.parser import parse
from optl.backends.pulp_gen import PuLPGen
from optl.backends.cplex_gen import CPLEXGen
from optl.backends.hexaly_gen import HexalyGen


SIMPLE_MODEL = """\
PROBLEM simple
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  limit: x[0] + x[1] <= 2
SOLVE WITH PULP"""


def test_pulp_generates():
    code = compile_optl(SIMPLE_MODEL, "PULP")
    assert "import pulp" in code
    assert "LpVariable" in code
    assert "lpSum" in code
    assert "prob.solve()" in code


def test_cplex_generates():
    code = compile_optl(SIMPLE_MODEL, "CPLEX")
    assert "from docplex" in code
    assert "mdl = Model" in code
    assert "mdl.maximize" in code
    assert "mdl.add_constraint" in code
    assert "mdl.solve()" in code


def test_hexaly_generates():
    code = compile_optl(SIMPLE_MODEL, "HEXALY")
    assert "import hexaly" in code
    assert "model.bool()" in code
    assert "model.constraint" in code
    assert "optimizer.solve()" in code


def test_compile_auto_backend():
    """compile_optl should detect backend from SOLVE WITH."""
    code = compile_optl(SIMPLE_MODEL)
    assert "import pulp" in code


def test_knapsack_pulp(knapsack_source: str):
    code = compile_optl(knapsack_source, "PULP")
    assert "import pulp" in code
    assert "capacity" in code
    assert "prob +=" in code


def test_production_cplex(production_source: str):
    code = compile_optl(production_source, "CPLEX")
    assert "from docplex" in code
    assert "labor_cap" in code


def test_diet_pulp(diet_source: str):
    code = compile_optl(diet_source, "PULP")
    assert "LpMinimize" in code
    assert "protein_req" in code


def test_transportation_cplex(transportation_source: str):
    code = compile_optl(transportation_source, "CPLEX")
    assert "supply" in code


def test_var_integer_with_bounds():
    src = """\
PROBLEM test
VAR x INTEGER >= 0 <= 50
MAXIMIZE x
SUBJECT TO
  c1: x <= 50
SOLVE WITH PULP"""
    code = compile_optl(src, "PULP")
    assert "lowBound=0" in code
    assert "upBound=50" in code


def test_var_continuous_cplex():
    src = """\
PROBLEM test
VAR y CONTINUOUS >= 0
MINIMIZE y
SUBJECT TO
  c1: y >= 10
SOLVE WITH CPLEX"""
    code = compile_optl(src, "CPLEX")
    assert "continuous_var" in code


def test_unknown_backend_raises():
    try:
        compile_optl(SIMPLE_MODEL, "UNKNOWN")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Unknown backend" in str(e)


def test_all_fixtures_compile_pulp(fixtures_dir):
    """Every fixture should compile to PuLP without errors."""
    for f in fixtures_dir.glob("*.optl"):
        code = compile_optl(f.read_text(), "PULP")
        assert "import pulp" in code, f"{f.name} failed PuLP compilation"


def test_all_fixtures_compile_cplex(fixtures_dir):
    """Every fixture should compile to CPLEX without errors."""
    for f in fixtures_dir.glob("*.optl"):
        code = compile_optl(f.read_text(), "CPLEX")
        assert "from docplex" in code, f"{f.name} failed CPLEX compilation"


def test_all_fixtures_compile_hexaly(fixtures_dir):
    """Every fixture should compile to Hexaly without errors."""
    for f in fixtures_dir.glob("*.optl"):
        code = compile_optl(f.read_text(), "HEXALY")
        assert "import hexaly" in code, f"{f.name} failed Hexaly compilation"

"""Tests for the OPTL model comparison module."""

from optl.parser import parse
from optl.compare import snapshot, diff_models


BASE_MODEL = """\
PROBLEM p
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""


def test_identical_models():
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(BASE_MODEL)))
    assert d.vars_added == set()
    assert d.vars_removed == set()
    assert d.constraints_added == set()
    assert d.constraints_removed == set()
    assert d.constraints_changed == {}
    assert d.params_changed == {}
    assert not d.objective_changed
    assert not d.sense_changed


def test_add_constraint():
    b_src = """\
PROBLEM p
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] <= 1
  c2: x[1] <= 1
SOLVE WITH PULP"""
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert d.constraints_added == {"c2"}
    assert d.constraints_removed == set()


def test_remove_constraint():
    a_src = """\
PROBLEM p
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] <= 1
  c2: x[1] <= 1
SOLVE WITH PULP"""
    d = diff_models(snapshot(parse(a_src)), snapshot(parse(BASE_MODEL)))
    assert d.constraints_removed == {"c2"}
    assert d.constraints_added == set()


def test_change_param():
    b_src = BASE_MODEL.replace("PARAM n = 3", "PARAM n = 5")
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert d.params_changed == {"n": (3, 5)}


def test_add_param():
    b_src = BASE_MODEL.replace("PARAM n = 3", "PARAM n = 3\nPARAM m = 10")
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert d.params_added == {"m": 10}


def test_remove_param():
    a_src = BASE_MODEL.replace("PARAM n = 3", "PARAM n = 3\nPARAM m = 10")
    d = diff_models(snapshot(parse(a_src)), snapshot(parse(BASE_MODEL)))
    assert d.params_removed == {"m": 10}


def test_add_variable():
    b_src = BASE_MODEL.replace("VAR x[n] BINARY", "VAR x[n] BINARY\nVAR y CONTINUOUS")
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert d.vars_added == {"y"}
    assert "x" in d.vars_shared


def test_sense_changed():
    b_src = BASE_MODEL.replace("MAXIMIZE", "MINIMIZE")
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert d.sense_changed


def test_objective_expr_changed():
    b_src = BASE_MODEL.replace(
        "MAXIMIZE SUM(x[i] FOR i IN 0..n)",
        "MAXIMIZE SUM(x[i] * 2 FOR i IN 0..n)"
    )
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert d.objective_changed


def test_constraint_structural_change():
    b_src = BASE_MODEL.replace("c1: x[0] <= 1", "c1: x[0] <= 2")
    d = diff_models(snapshot(parse(BASE_MODEL)), snapshot(parse(b_src)))
    assert "c1" in d.constraints_changed
    assert d.constraints_shared == set()


def test_snapshot_preserves_name():
    snap = snapshot(parse(BASE_MODEL))
    assert snap.name == "p"
    assert snap.solver == "PULP"

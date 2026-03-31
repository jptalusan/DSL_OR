"""Tests for the OPTL semantic verifier."""

from optl.parser import parse
from optl.verify import verify, ModelContext, VerifyResult, VerifyError, RULES


VALID_MODEL = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""


def test_valid_model_passes():
    result = verify(parse(VALID_MODEL))
    assert result.ok
    assert result.errors == []


def test_undefined_var_in_objective():
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(y[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("'y'" in m and "not declared" in m for m in msgs)


def test_undefined_param_as_var_size():
    src = """\
PROBLEM test
VAR x[m] BINARY
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("'m'" in m for m in msgs)


def test_undefined_ident_in_constraint():
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] + z <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("'z'" in m for m in msgs)


def test_duplicate_param():
    src = """\
PROBLEM test
PARAM n = 3
PARAM n = 5
VAR x[n] BINARY
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("PARAM 'n'" in m and "more than once" in m for m in msgs)


def test_duplicate_var():
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
VAR x CONTINUOUS
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("VAR 'x'" in m and "more than once" in m for m in msgs)


def test_duplicate_constraint_label():
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
  c1: x[1] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("'c1'" in m and "more than once" in m for m in msgs)


def test_var_shadows_param():
    src = """\
PROBLEM test
PARAM x = 5
VAR x BINARY
MAXIMIZE x
SUBJECT TO
  c1: x <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("shadows" in m for m in msgs)


def test_missing_objective():
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("objective" in m.lower() for m in msgs)


def test_missing_problem_is_warning():
    src = """\
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert result.ok  # warnings don't fail
    msgs = [w.message for w in result.warnings]
    assert any("PROBLEM" in m for m in msgs)


def test_unknown_backend_is_warning():
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH GUROBI"""
    result = verify(parse(src))
    assert result.ok  # warnings don't fail
    msgs = [w.message for w in result.warnings]
    assert any("GUROBI" in m for m in msgs)


def test_sum_iteration_var_is_scoped():
    """The 'i' in SUM(x[i] FOR i IN 0..n) should be valid inside, not outside."""
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert result.ok  # 'i' is scoped inside the SUM, should not error


def test_sum_var_not_leaked():
    """Using a SUM iteration var outside the SUM should error."""
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[i] <= 1
SOLVE WITH PULP"""
    result = verify(parse(src))
    assert not result.ok
    msgs = [e.message for e in result.errors]
    assert any("'i'" in m and "not declared" in m for m in msgs)


def test_all_fixtures_verify(fixtures_dir):
    """All fixtures should pass verification."""
    for f in fixtures_dir.glob("*.optl"):
        result = verify(parse(f.read_text()))
        assert result.ok, f"{f.name} failed verification:\n{result}"


# ── Custom rule tests ─────────────────────────────────────────────────────────

class MaxVarsRule:
    """Example custom rule: error if the model has more than N variables."""

    def __init__(self, max_vars: int = 2) -> None:
        self.max_vars = max_vars

    def check(self, ctx: ModelContext, result: VerifyResult) -> None:
        if len(ctx.variables) > self.max_vars:
            result.errors.append(VerifyError(
                "custom",
                f"Model has {len(ctx.variables)} variables, max allowed is {self.max_vars}",
            ))


def test_custom_rule_fires():
    """A custom rule can be passed to verify() and it triggers."""
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
VAR y CONTINUOUS
VAR z INTEGER
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    # Run with only the custom rule
    result = verify(parse(src), rules=[MaxVarsRule(max_vars=2)])
    assert not result.ok
    assert any("3 variables" in e.message for e in result.errors)


def test_custom_rule_passes():
    """A custom rule passes when the condition is met."""
    result = verify(parse(VALID_MODEL), rules=[MaxVarsRule(max_vars=5)])
    assert result.ok


def test_custom_rule_combined_with_builtins():
    """Custom rules can run alongside the built-in rules."""
    src = """\
PROBLEM test
PARAM n = 3
VAR x[n] BINARY
VAR y CONTINUOUS
VAR z INTEGER
MAXIMIZE x[0]
SUBJECT TO
  c1: x[0] <= 1
SOLVE WITH PULP"""
    all_rules = RULES + [MaxVarsRule(max_vars=1)]
    result = verify(parse(src), rules=all_rules)
    assert not result.ok
    cats = [e.category for e in result.errors]
    assert "custom" in cats


def test_verify_with_empty_rules():
    """Passing an empty rules list skips all checks."""
    src = "MAXIMIZE undefined_var"  # would normally fail
    result = verify(parse(src), rules=[])
    assert result.ok

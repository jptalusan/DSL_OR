"""Set-theoretic model comparison for OPTL ASTs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from optl.ast_nodes import (
    ProblemNode, ParamNode, VarNode, ObjectiveNode,
    ConstraintNode, SubjectToNode, SolveNode,
)


@dataclass
class ModelSnapshot:
    """A structured snapshot of a parsed OPTL model for comparison."""
    name: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    variables: dict[str, VarNode] = field(default_factory=dict)
    constraints: dict[str, ConstraintNode] = field(default_factory=dict)
    objective: ObjectiveNode | None = None
    solver: str | None = None


@dataclass
class ModelDiff:
    """The result of comparing two ModelSnapshots."""
    # Variables
    vars_added: set[str] = field(default_factory=set)
    vars_removed: set[str] = field(default_factory=set)
    vars_shared: set[str] = field(default_factory=set)

    # Constraints
    constraints_added: set[str] = field(default_factory=set)
    constraints_removed: set[str] = field(default_factory=set)
    constraints_shared: set[str] = field(default_factory=set)
    constraints_changed: dict[str, tuple[ConstraintNode, ConstraintNode]] = field(
        default_factory=dict
    )

    # Params
    params_changed: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    params_added: dict[str, Any] = field(default_factory=dict)
    params_removed: dict[str, Any] = field(default_factory=dict)

    # Objective
    objective_changed: bool = False
    sense_changed: bool = False


def snapshot(nodes: list[Any]) -> ModelSnapshot:
    """Build a ModelSnapshot from a list of parsed AST nodes."""
    snap = ModelSnapshot()
    for node in nodes:
        match node:
            case ProblemNode(name=n):
                snap.name = n
            case ParamNode(name=n, value=v):
                snap.params[n] = v
            case VarNode(name=n):
                snap.variables[n] = node
            case ObjectiveNode():
                snap.objective = node
            case SubjectToNode(constraints=cs):
                for c in cs:
                    label = c.label or f"_anon_{len(snap.constraints)}"
                    snap.constraints[label] = c
            case SolveNode(solver=s):
                snap.solver = s
    return snap


def diff_models(a: ModelSnapshot, b: ModelSnapshot) -> ModelDiff:
    """Compute the set-theoretic diff between two model snapshots."""
    d = ModelDiff()

    # Variables
    va, vb = set(a.variables), set(b.variables)
    d.vars_added = vb - va
    d.vars_removed = va - vb
    d.vars_shared = va & vb

    # Constraints
    ca, cb = set(a.constraints), set(b.constraints)
    d.constraints_added = cb - ca
    d.constraints_removed = ca - cb
    d.constraints_shared = set()
    for label in ca & cb:
        c_a = a.constraints[label]
        c_b = b.constraints[label]
        # Structural equality ignores label differences
        if (c_a.lhs == c_b.lhs and c_a.op == c_b.op and c_a.rhs == c_b.rhs):
            d.constraints_shared.add(label)
        else:
            d.constraints_changed[label] = (c_a, c_b)

    # Params
    pa, pb = set(a.params), set(b.params)
    d.params_added = {k: b.params[k] for k in pb - pa}
    d.params_removed = {k: a.params[k] for k in pa - pb}
    for k in pa & pb:
        if a.params[k] != b.params[k]:
            d.params_changed[k] = (a.params[k], b.params[k])

    # Objective
    if a.objective and b.objective:
        d.objective_changed = a.objective.expr != b.objective.expr
        d.sense_changed = a.objective.sense != b.objective.sense
    elif a.objective or b.objective:
        d.objective_changed = True

    return d

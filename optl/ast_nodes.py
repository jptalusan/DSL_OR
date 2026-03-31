"""AST node dataclasses for the OPTL language.

All nodes are frozen (immutable). This is the single source of truth
for the OPTL abstract syntax tree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ── Expression nodes ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NumberNode:
    """A numeric literal."""
    value: int | float


@dataclass(frozen=True)
class StringNode:
    """A string literal."""
    value: str


@dataclass(frozen=True)
class IdentNode:
    """An identifier reference."""
    name: str


@dataclass(frozen=True)
class IndexNode:
    """An indexed access, e.g. ``x[i]``."""
    name: str
    index: Any


@dataclass(frozen=True)
class BinOpNode:
    """A binary operation (arithmetic or comparison)."""
    left: Any
    op: str
    right: Any


@dataclass(frozen=True)
class SumNode:
    """A summation expression: ``SUM(expr FOR var IN start..end)``."""
    expr: Any
    var: str
    start: Any
    end: Any


# ── Statement nodes ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProblemNode:
    """``PROBLEM name``."""
    name: str


@dataclass(frozen=True)
class ParamNode:
    """``PARAM name = value``."""
    name: str
    value: Any


@dataclass(frozen=True)
class VarNode:
    """``VAR name[size] TYPE [bounds]``."""
    name: str
    size: Any
    vartype: str
    lb: Any
    ub: Any


@dataclass(frozen=True)
class ObjectiveNode:
    """``MAXIMIZE expr`` or ``MINIMIZE expr``."""
    sense: str
    expr: Any


@dataclass(frozen=True)
class ConstraintNode:
    """A single constraint: ``label: lhs op rhs``."""
    label: str | None
    lhs: Any
    op: str
    rhs: Any


@dataclass(frozen=True)
class SubjectToNode:
    """``SUBJECT TO`` block containing constraints."""
    constraints: tuple[ConstraintNode, ...]


@dataclass(frozen=True)
class SolveNode:
    """``SOLVE WITH solver``."""
    solver: str

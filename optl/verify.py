"""Semantic verification pass for OPTL ASTs.

Runs after parsing but before code generation. Catches errors that are
syntactically valid but semantically wrong — undefined references,
duplicate names, missing required sections, etc.

Extensible via the rule registry: define a class with a ``check()`` method,
then append it to ``RULES``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from optl.ast_nodes import (
    NumberNode, StringNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, ConstraintNode,
    SubjectToNode, SolveNode,
)


# ── Result types ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class VerifyError:
    """A single verification error."""
    category: str
    message: str

    def __str__(self) -> str:
        return f"[{self.category}] {self.message}"


@dataclass
class VerifyResult:
    """The result of verifying an OPTL model."""
    errors: list[VerifyError] = field(default_factory=list)
    warnings: list[VerifyError] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if there are no errors (warnings are acceptable)."""
        return len(self.errors) == 0

    def __str__(self) -> str:
        parts: list[str] = []
        for e in self.errors:
            parts.append(f"ERROR: {e}")
        for w in self.warnings:
            parts.append(f"WARNING: {w}")
        if not parts:
            return "Verification passed."
        return "\n".join(parts)


# ── Model context (shared read-only state for all rules) ─────────────────────

@dataclass
class ModelContext:
    """Extracted declarations from an OPTL AST.

    Built once before any rules run. Rules read this to understand what
    the model declares, without walking the AST themselves.
    """
    nodes: list[Any] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    variables: dict[str, VarNode] = field(default_factory=dict)
    constraint_labels: dict[str, ConstraintNode] = field(default_factory=dict)
    problem_name: str | None = None
    objective: ObjectiveNode | None = None
    has_subject_to: bool = False
    solve_node: SolveNode | None = None


def build_context(nodes: list[Any]) -> ModelContext:
    """Walk the AST once and extract all declarations into a ModelContext."""
    ctx = ModelContext(nodes=nodes)
    for node in nodes:
        match node:
            case ProblemNode(name=name):
                ctx.problem_name = name
            case ParamNode(name=name, value=value):
                ctx.params[name] = value
            case VarNode(name=name):
                ctx.variables[name] = node
            case ObjectiveNode():
                ctx.objective = node
            case SubjectToNode(constraints=cs):
                ctx.has_subject_to = True
                for c in cs:
                    if c.label is not None:
                        ctx.constraint_labels[c.label] = c
            case SolveNode():
                ctx.solve_node = node
    return ctx


# ── Rule protocol ─────────────────────────────────────────────────────────────

class Rule(Protocol):
    """Interface that all verification rules implement.

    To create a custom rule:
        1. Write a class with a ``check(ctx, result)`` method.
        2. Append an instance to ``RULES``.

    The ``check`` method reads the ModelContext and appends errors/warnings
    to the VerifyResult. It must not modify the context.
    """

    def check(self, ctx: ModelContext, result: VerifyResult) -> None: ...


# ── Built-in rules ────────────────────────────────────────────────────────────

class DuplicateDeclarations:
    """Check for duplicate PARAM, VAR, or constraint label names."""

    def check(self, ctx: ModelContext, result: VerifyResult) -> None:
        seen_params: set[str] = set()
        seen_vars: set[str] = set()
        seen_labels: set[str] = set()

        for node in ctx.nodes:
            match node:
                case ParamNode(name=name):
                    if name in seen_params:
                        result.errors.append(VerifyError(
                            "duplicate", f"PARAM '{name}' declared more than once",
                        ))
                    seen_params.add(name)
                case VarNode(name=name):
                    if name in seen_vars:
                        result.errors.append(VerifyError(
                            "duplicate", f"VAR '{name}' declared more than once",
                        ))
                    if name in seen_params:
                        result.errors.append(VerifyError(
                            "shadow", f"VAR '{name}' shadows PARAM with the same name",
                        ))
                    seen_vars.add(name)
                case SubjectToNode(constraints=cs):
                    for c in cs:
                        if c.label is not None:
                            if c.label in seen_labels:
                                result.errors.append(VerifyError(
                                    "duplicate",
                                    f"Constraint label '{c.label}' used more than once",
                                ))
                            seen_labels.add(c.label)


class RequiredSections:
    """Check that the model has PROBLEM, objective, SUBJECT TO, SOLVE WITH."""

    def check(self, ctx: ModelContext, result: VerifyResult) -> None:
        if ctx.problem_name is None:
            result.warnings.append(VerifyError(
                "structure", "No PROBLEM statement found",
            ))
        if ctx.objective is None:
            result.errors.append(VerifyError(
                "structure", "No MAXIMIZE or MINIMIZE objective found",
            ))
        if not ctx.has_subject_to:
            result.warnings.append(VerifyError(
                "structure", "No SUBJECT TO block found (unconstrained model)",
            ))
        if ctx.solve_node is None:
            result.warnings.append(VerifyError(
                "structure", "No SOLVE WITH directive found",
            ))


class KnownBackend:
    """Warn if SOLVE WITH references an unregistered backend."""

    def check(self, ctx: ModelContext, result: VerifyResult) -> None:
        from optl.backends import BACKENDS
        if ctx.solve_node is not None and ctx.solve_node.solver.upper() not in BACKENDS:
            result.warnings.append(VerifyError(
                "backend",
                f"SOLVE WITH '{ctx.solve_node.solver}' — unknown backend. "
                f"Available: {', '.join(sorted(BACKENDS))}",
            ))


class ArraySizeDefined:
    """Check that array VAR sizes reference declared PARAMs."""

    def check(self, ctx: ModelContext, result: VerifyResult) -> None:
        for name, var in ctx.variables.items():
            if var.size is not None and isinstance(var.size, IdentNode):
                if var.size.name not in ctx.params:
                    result.errors.append(VerifyError(
                        "undefined",
                        f"VAR '{name}' has size '{var.size.name}' "
                        f"but no PARAM '{var.size.name}' is declared",
                    ))


class UndefinedReferences:
    """Check that all identifiers in expressions are declared."""

    def check(self, ctx: ModelContext, result: VerifyResult) -> None:
        for node in ctx.nodes:
            match node:
                case ObjectiveNode(expr=expr):
                    self._check_expr(expr, set(), ctx, result)
                case SubjectToNode(constraints=cs):
                    for c in cs:
                        self._check_expr(c.lhs, set(), ctx, result)
                        self._check_expr(c.rhs, set(), ctx, result)
                case VarNode(lb=lb, ub=ub):
                    if lb is not None:
                        self._check_expr(lb, set(), ctx, result)
                    if ub is not None:
                        self._check_expr(ub, set(), ctx, result)

    def _check_expr(
        self, node: Any, scope: set[str], ctx: ModelContext, result: VerifyResult,
    ) -> None:
        match node:
            case NumberNode() | StringNode():
                pass
            case IdentNode(name=name):
                if (name not in ctx.params
                        and name not in ctx.variables
                        and name not in scope):
                    result.errors.append(VerifyError(
                        "undefined",
                        f"Identifier '{name}' is not declared as a PARAM or VAR",
                    ))
            case IndexNode(name=name, index=idx):
                if name not in ctx.variables and name not in ctx.params:
                    result.errors.append(VerifyError(
                        "undefined",
                        f"Indexed identifier '{name}' is not declared as a PARAM or VAR",
                    ))
                self._check_expr(idx, scope, ctx, result)
            case BinOpNode(left=left, right=right):
                self._check_expr(left, scope, ctx, result)
                self._check_expr(right, scope, ctx, result)
            case SumNode(expr=expr, var=var, start=start, end=end):
                self._check_expr(start, scope, ctx, result)
                self._check_expr(end, scope, ctx, result)
                self._check_expr(expr, scope | {var}, ctx, result)


# ── Rule registry ─────────────────────────────────────────────────────────────

RULES: list[Rule] = [
    DuplicateDeclarations(),
    RequiredSections(),
    KnownBackend(),
    ArraySizeDefined(),
    UndefinedReferences(),
]
"""Registry of verification rules. Append your own rule instances here."""


# ── Public API ────────────────────────────────────────────────────────────────

def verify(nodes: list[Any], rules: list[Rule] | None = None) -> VerifyResult:
    """Verify semantic correctness of a parsed OPTL AST.

    Args:
        nodes: List of AST statement nodes from the parser.
        rules: Optional list of rules to run. Defaults to ``RULES``
               (the global registry).

    Returns:
        A VerifyResult containing any errors and warnings found.
    """
    ctx = build_context(nodes)
    result = VerifyResult()
    for rule in (rules if rules is not None else RULES):
        rule.check(ctx, result)
    return result

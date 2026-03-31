"""BaseGen — shared expression emitter and utilities for all backends."""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    NumberNode, StringNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, ConstraintNode,
    SubjectToNode, SolveNode,
)


class BaseGen:
    """Base code generator that all backends inherit from.

    Provides shared expression emission and AST node bucketing.
    Subclasses must implement ``generate()``, ``_var()``, and ``_sum()``.
    """

    def emit_expr(self, node: Any) -> str:
        """Walk an expression AST node and return a Python expression string."""
        match node:
            case NumberNode(value=v):
                return repr(v)
            case StringNode(value=v):
                return repr(v)
            case IdentNode(name=n):
                return n
            case IndexNode(name=n, index=idx):
                return f"{n}[{self.emit_expr(idx)}]"
            case BinOpNode(left=l, op=op, right=r):
                return f"({self.emit_expr(l)} {op} {self.emit_expr(r)})"
            case SumNode():
                return self._sum(node)
            case _:
                raise ValueError(f"Unknown expression node: {type(node).__name__}")

    def _sum(self, node: SumNode) -> str:
        """Emit a sum expression. Override in subclasses for solver-specific wrappers."""
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"sum({inner} for {node.var} in range({start}, {end}))"

    def lit(self, value: Any) -> str:
        """Convert a parsed OPTL literal to a Python literal string."""
        if isinstance(value, list):
            return "[" + ", ".join(self.lit(v) for v in value) + "]"
        return repr(value)

    @staticmethod
    def collect(nodes: list[Any]) -> dict[str, list[Any]]:
        """Bucket AST nodes by type name for ordered emission."""
        buckets: dict[str, list[Any]] = {}
        for node in nodes:
            key = type(node).__name__
            buckets.setdefault(key, []).append(node)
        return buckets

    def generate(self, nodes: list[Any]) -> str:
        """Generate target code from AST nodes. Must be overridden by subclasses."""
        raise NotImplementedError

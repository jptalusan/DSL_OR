"""LaTeX backend for the OPTL compiler.

Generates a LaTeX document fragment representing the optimization model
in standard mathematical notation, using the equation/aligned pattern
common in OR textbooks and papers.
"""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    NumberNode, StringNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode, SolveNode,
)
from optl.backends.base import BaseGen


_LATEX_OPS = {
    "+": "+",
    "-": "-",
    "*": "\\cdot ",
    "<=": "\\leq",
    ">=": "\\geq",
    "==": "=",
}


def _tex_name(name: str) -> str:
    """Wrap multi-letter names in \\mathrm{} so they don't render as italic products."""
    if len(name) == 1:
        return name
    safe = name.replace("_", r"\_")
    return f"\\mathrm{{{safe}}}"


def _tex_label(label: str) -> str:
    """Escape underscores in constraint labels for use inside \\text{}."""
    return label.replace("_", r"\_")


class LaTeXGen(BaseGen):
    """Generate LaTeX mathematical notation from an OPTL AST."""

    def emit_expr(self, node: Any) -> str:
        """Override expression emitter for LaTeX notation."""
        match node:
            case NumberNode(value=v):
                return str(v)
            case StringNode(value=v):
                return f"\\text{{{v}}}"
            case IdentNode(name=n):
                return _tex_name(n)
            case IndexNode(name=n, index=idx):
                return f"{_tex_name(n)}_{{{self.emit_expr(idx)}}}"
            case BinOpNode(left=l, op="/", right=r):
                return f"\\frac{{{self.emit_expr(l)}}}{{{self.emit_expr(r)}}}"
            case BinOpNode(left=l, op=op, right=r):
                latex_op = _LATEX_OPS.get(op, op)
                return f"{self.emit_expr(l)} {latex_op} {self.emit_expr(r)}"
            case SumNode():
                return self._sum(node)
            case _:
                raise ValueError(f"Unknown expression node: {type(node).__name__}")

    def _sum(self, node: SumNode) -> str:
        """Emit a LaTeX summation."""
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        inner = self.emit_expr(node.expr)
        return f"\\sum_{{{node.var}={start}}}^{{{end}}} {inner}"

    def _var(self, v: VarNode) -> list[str]:
        """Emit a LaTeX variable domain declaration."""
        type_map = {
            "BINARY": "\\{0, 1\\}",
            "INTEGER": "\\mathbb{Z}",
            "CONTINUOUS": "\\mathbb{R}",
        }
        domain = type_map[v.vartype]
        name = _tex_name(v.name)
        if v.size is not None:
            size = self.emit_expr(v.size)
            return [f"{name}_{{i}} \\in {domain}, \\quad i = 0, \\ldots, {size} - 1"]
        bounds_parts: list[str] = []
        if v.lb is not None:
            bounds_parts.append(f"{self.emit_expr(v.lb)} \\leq {name}")
        if v.ub is not None:
            bounds_parts.append(f"{name} \\leq {self.emit_expr(v.ub)}")
        if bounds_parts:
            joined = ", \\; ".join(bounds_parts)
            return [f"{name} \\in {domain}, \\quad {joined}"]
        return [f"{name} \\in {domain}"]

    def generate(self, nodes: list[Any]) -> str:
        """Generate a LaTeX optimization model in equation+aligned form."""
        buckets = self.collect(nodes)
        lines: list[str] = []

        # Problem name as a section-like header
        for p in buckets.get("ProblemNode", []):
            assert isinstance(p, ProblemNode)
            lines.append(f"% Problem: {p.name}")

        # Parameters as a comment block (data, not part of the math)
        param_nodes = buckets.get("ParamNode", [])
        if param_nodes:
            lines.append("%")
            lines.append("% Parameters:")
            for p in param_nodes:
                assert isinstance(p, ParamNode)
                lines.append(f"%   {p.name} = {self.lit(p.value)}")
            lines.append("")

        lines.append("\\begin{equation*}")
        lines.append("\\begin{aligned}")

        # Objective line:  \max_{x} \quad & \sum ...
        obj_nodes = buckets.get("ObjectiveNode", [])
        var_nodes = buckets.get("VarNode", [])
        if obj_nodes:
            o = obj_nodes[0]
            assert isinstance(o, ObjectiveNode)
            sense = "\\max" if o.sense == "MAXIMIZE" else "\\min"

            # Subscript with decision variable names
            var_names = ", ".join(_tex_name(v.name) for v in var_nodes if isinstance(v, VarNode))
            subscript = f"_{{{var_names}}}" if var_names else ""

            lines.append(f"  {sense}{subscript} \\quad & {self.emit_expr(o.expr)} \\\\")

        # "subject to" line + constraints
        st_nodes = buckets.get("SubjectToNode", [])
        if st_nodes:
            lines.append("  \\textrm{s.t.} \\quad")
            for st in st_nodes:
                assert isinstance(st, SubjectToNode)
                for i, c in enumerate(st.constraints):
                    lhs = self.emit_expr(c.lhs)
                    rhs = self.emit_expr(c.rhs)
                    op = _LATEX_OPS.get(c.op, c.op)
                    if c.label:
                        tag = f" \\tag{{{_tex_label(c.label)}}}"
                    else:
                        tag = ""
                    lines.append(f"  & {lhs} {op} {rhs}{tag} \\\\")

        # Variable domain declarations
        if var_nodes:
            for v in var_nodes:
                assert isinstance(v, VarNode)
                for vl in self._var(v):
                    lines.append(f"  & {vl} \\\\")

        # Remove trailing \\ from last line
        if lines and lines[-1].endswith(" \\\\"):
            lines[-1] = lines[-1][:-3]

        lines.append("\\end{aligned}")
        lines.append("\\end{equation*}")
        return "\n".join(lines)

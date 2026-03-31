"""PuLP backend for the OPTL compiler."""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode, SolveNode,
    SumNode,
)
from optl.backends.base import BaseGen


class PuLPGen(BaseGen):
    """Generate Python/PuLP code from an OPTL AST."""

    def _sum(self, node: SumNode) -> str:
        """Emit a ``pulp.lpSum`` call."""
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"pulp.lpSum({inner} for {node.var} in range({start}, {end}))"

    def _var(self, v: VarNode) -> list[str]:
        """Emit PuLP variable declarations."""
        lines: list[str] = []
        cat_map = {"BINARY": "Binary", "INTEGER": "Integer", "CONTINUOUS": "Continuous"}
        cat = cat_map[v.vartype]

        if v.size is not None:
            size_expr = self.emit_expr(v.size)
            lb_str = f", lowBound={self.emit_expr(v.lb)}" if v.lb is not None else ""
            ub_str = f", upBound={self.emit_expr(v.ub)}" if v.ub is not None else ""
            lines.append(
                f"{v.name} = [pulp.LpVariable(f\"{v.name}_{{i}}\", "
                f"cat=\"{cat}\"{lb_str}{ub_str}) "
                f"for i in range({size_expr})]"
            )
        else:
            lb_str = f", lowBound={self.emit_expr(v.lb)}" if v.lb is not None else ""
            ub_str = f", upBound={self.emit_expr(v.ub)}" if v.ub is not None else ""
            lines.append(
                f"{v.name} = pulp.LpVariable(\"{v.name}\", "
                f"cat=\"{cat}\"{lb_str}{ub_str})"
            )
        return lines

    def generate(self, nodes: list[Any]) -> str:
        """Generate a complete PuLP Python script from AST nodes."""
        buckets = self.collect(nodes)
        lines: list[str] = ["import pulp", ""]

        # Problem
        for p in buckets.get("ProblemNode", []):
            assert isinstance(p, ProblemNode)
            lines.append(f"# Problem: {p.name}")

        # Params
        for p in buckets.get("ParamNode", []):
            assert isinstance(p, ParamNode)
            lines.append(f"{p.name} = {self.lit(p.value)}")
        if buckets.get("ParamNode"):
            lines.append("")

        # Objective sense → model creation
        obj_nodes = buckets.get("ObjectiveNode", [])
        sense = "LpMaximize" if obj_nodes and obj_nodes[0].sense == "MAXIMIZE" else "LpMinimize"
        problem_name = buckets.get("ProblemNode", [ProblemNode("model")])[0].name
        lines.append(f"prob = pulp.LpProblem(\"{problem_name}\", pulp.{sense})")
        lines.append("")

        # Variables
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            lines.extend(self._var(v))
        if buckets.get("VarNode"):
            lines.append("")

        # Objective
        for o in obj_nodes:
            assert isinstance(o, ObjectiveNode)
            lines.append(f"prob += {self.emit_expr(o.expr)}")
        if obj_nodes:
            lines.append("")

        # Constraints
        for st in buckets.get("SubjectToNode", []):
            assert isinstance(st, SubjectToNode)
            for c in st.constraints:
                lhs = self.emit_expr(c.lhs)
                rhs = self.emit_expr(c.rhs)
                label = f", \"{c.label}\"" if c.label else ""
                lines.append(f"prob += ({lhs} {c.op} {rhs}{label})")
        if buckets.get("SubjectToNode"):
            lines.append("")

        # Solve
        lines.append("prob.solve()")
        lines.append("print(f\"Status: {pulp.LpStatus[prob.status]}\")")
        lines.append("print(f\"Objective: {pulp.value(prob.objective)}\")")

        return "\n".join(lines)

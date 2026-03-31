"""Hexaly backend for the OPTL compiler."""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode, SolveNode,
    SumNode,
)
from optl.backends.base import BaseGen


class HexalyGen(BaseGen):
    """Generate Python/Hexaly code from an OPTL AST."""

    def _sum(self, node: SumNode) -> str:
        """Emit a ``model.sum`` call."""
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"model.sum({inner} for {node.var} in range({start}, {end}))"

    def _var(self, v: VarNode) -> list[str]:
        """Emit Hexaly variable declarations."""
        lines: list[str] = []
        if v.size is not None:
            size_expr = self.emit_expr(v.size)
            match v.vartype:
                case "BINARY":
                    lines.append(
                        f"{v.name} = [model.bool() for i in range({size_expr})]"
                    )
                case "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "1000"
                    lines.append(
                        f"{v.name} = [model.int({lb}, {ub}) for i in range({size_expr})]"
                    )
                case _:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0.0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "1e8"
                    lines.append(
                        f"{v.name} = [model.float({lb}, {ub}) for i in range({size_expr})]"
                    )
        else:
            match v.vartype:
                case "BINARY":
                    lines.append(f"{v.name} = model.bool()")
                case "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "1000"
                    lines.append(f"{v.name} = model.int({lb}, {ub})")
                case _:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0.0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "1e8"
                    lines.append(f"{v.name} = model.float({lb}, {ub})")
        return lines

    def generate(self, nodes: list[Any]) -> str:
        """Generate a complete Hexaly Python script from AST nodes."""
        buckets = self.collect(nodes)
        lines: list[str] = ["import hexaly.optimizer as hx", ""]

        lines.append("with hx.HexalyOptimizer() as optimizer:")
        lines.append("    model = optimizer.model")
        lines.append("")

        indent = "    "

        # Params
        for p in buckets.get("ParamNode", []):
            assert isinstance(p, ParamNode)
            lines.append(f"{indent}{p.name} = {self.lit(p.value)}")
        if buckets.get("ParamNode"):
            lines.append("")

        # Variables
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            for vl in self._var(v):
                lines.append(f"{indent}{vl}")
        if buckets.get("VarNode"):
            lines.append("")

        # Constraints
        for st in buckets.get("SubjectToNode", []):
            assert isinstance(st, SubjectToNode)
            for c in st.constraints:
                lhs = self.emit_expr(c.lhs)
                rhs = self.emit_expr(c.rhs)
                lines.append(f"{indent}model.constraint({lhs} {c.op} {rhs})")
        if buckets.get("SubjectToNode"):
            lines.append("")

        # Objective
        for o in buckets.get("ObjectiveNode", []):
            assert isinstance(o, ObjectiveNode)
            if o.sense == "MAXIMIZE":
                lines.append(f"{indent}model.maximize({self.emit_expr(o.expr)})")
            else:
                lines.append(f"{indent}model.minimize({self.emit_expr(o.expr)})")
        if buckets.get("ObjectiveNode"):
            lines.append("")

        # Close & solve
        lines.append(f"{indent}model.close()")
        lines.append(f"{indent}optimizer.param.time_limit = 60")
        lines.append(f"{indent}optimizer.solve()")

        return "\n".join(lines)

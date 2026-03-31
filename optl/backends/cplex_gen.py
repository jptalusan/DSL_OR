"""CPLEX (docplex) backend for the OPTL compiler."""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode, SolveNode,
    SumNode,
)
from optl.backends.base import BaseGen


class CPLEXGen(BaseGen):
    """Generate Python/docplex code from an OPTL AST."""

    def _sum(self, node: SumNode) -> str:
        """Emit a ``mdl.sum`` call."""
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"mdl.sum({inner} for {node.var} in range({start}, {end}))"

    def _var(self, v: VarNode) -> list[str]:
        """Emit docplex variable declarations."""
        lines: list[str] = []
        if v.size is not None:
            size_expr = self.emit_expr(v.size)
            match v.vartype:
                case "BINARY":
                    lines.append(
                        f"{v.name} = [mdl.binary_var(name=f\"{v.name}_{{i}}\") "
                        f"for i in range({size_expr})]"
                    )
                case "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "1000"
                    lines.append(
                        f"{v.name} = [mdl.integer_var(lb={lb}, ub={ub}, "
                        f"name=f\"{v.name}_{{i}}\") for i in range({size_expr})]"
                    )
                case _:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    lines.append(
                        f"{v.name} = [mdl.continuous_var(lb={lb}, "
                        f"name=f\"{v.name}_{{i}}\") for i in range({size_expr})]"
                    )
        else:
            match v.vartype:
                case "BINARY":
                    lines.append(f"{v.name} = mdl.binary_var(name=\"{v.name}\")")
                case "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "1000"
                    lines.append(
                        f"{v.name} = mdl.integer_var(lb={lb}, ub={ub}, name=\"{v.name}\")"
                    )
                case _:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    lines.append(
                        f"{v.name} = mdl.continuous_var(lb={lb}, name=\"{v.name}\")"
                    )
        return lines

    def generate(self, nodes: list[Any]) -> str:
        """Generate a complete docplex Python script from AST nodes."""
        buckets = self.collect(nodes)
        lines: list[str] = ["from docplex.mp.model import Model", ""]

        problem_name = buckets.get("ProblemNode", [ProblemNode("model")])[0].name
        lines.append(f"mdl = Model(name=\"{problem_name}\")")
        lines.append("")

        # Params
        for p in buckets.get("ParamNode", []):
            assert isinstance(p, ParamNode)
            lines.append(f"{p.name} = {self.lit(p.value)}")
        if buckets.get("ParamNode"):
            lines.append("")

        # Variables
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            lines.extend(self._var(v))
        if buckets.get("VarNode"):
            lines.append("")

        # Objective
        for o in buckets.get("ObjectiveNode", []):
            assert isinstance(o, ObjectiveNode)
            if o.sense == "MAXIMIZE":
                lines.append(f"mdl.maximize({self.emit_expr(o.expr)})")
            else:
                lines.append(f"mdl.minimize({self.emit_expr(o.expr)})")
        if buckets.get("ObjectiveNode"):
            lines.append("")

        # Constraints
        for st in buckets.get("SubjectToNode", []):
            assert isinstance(st, SubjectToNode)
            for c in st.constraints:
                lhs = self.emit_expr(c.lhs)
                rhs = self.emit_expr(c.rhs)
                label = f", \"{c.label}\"" if c.label else ""
                lines.append(f"mdl.add_constraint({lhs} {c.op} {rhs}{label})")
        if buckets.get("SubjectToNode"):
            lines.append("")

        # Solve
        lines.append("sol = mdl.solve()")
        lines.append("if sol:")
        lines.append("    print(f\"Objective: {sol.objective_value}\")")
        lines.append("else:")
        lines.append("    print(\"No solution found.\")")

        return "\n".join(lines)

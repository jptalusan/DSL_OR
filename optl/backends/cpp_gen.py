"""C++ (OR-Tools MPSolver) backend for the OPTL compiler."""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    NumberNode, StringNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode,
)
from optl.backends.base import BaseGen


class CppGen(BaseGen):
    """Generate a standalone C++ program using Google OR-Tools MPSolver from an OPTL AST."""

    # ── expression emitter (C++ flavour) ─────────────────────────────────────

    def emit_expr(self, node: Any) -> str:
        """Walk an expression AST node and return a C++ expression string."""
        match node:
            case NumberNode(value=v):
                return self._cpp_num(v)
            case StringNode(value=v):
                return f'"{v}"'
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

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _cpp_num(v: int | float) -> str:
        """Format a number as a C++ literal."""
        if isinstance(v, float):
            return f"{v}"
        return str(v)

    def _cpp_lit(self, value: Any) -> str:
        """Convert a parsed OPTL literal to a C++ literal/initialiser."""
        if isinstance(value, list):
            return "{" + ", ".join(self._cpp_lit(v) for v in value) + "}"
        if isinstance(value, float):
            return f"{value}"
        if isinstance(value, str):
            return f'"{value}"'
        return str(value)

    def _cpp_type(self, value: Any) -> str:
        """Infer a C++ type string from a parsed OPTL literal."""
        if isinstance(value, list):
            if value and isinstance(value[0], float):
                return "std::vector<double>"
            if value and isinstance(value[0], str):
                return "std::vector<std::string>"
            return "std::vector<int>"
        if isinstance(value, float):
            return "double"
        if isinstance(value, str):
            return "std::string"
        return "int"

    # ── sum ───────────────────────────────────────────────────────────────────

    def _sum(self, node: SumNode) -> str:
        """Emit a C++ sum expression as a helper-lambda IIFE.

        OR-Tools ``LinearExpr`` supports operator+ chaining, so we build the
        sum inside an immediately-invoked lambda that accumulates into a
        ``LinearExpr``.
        """
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return (
            f"[&]() {{ operations_research::LinearExpr s; "
            f"for (int {node.var} = {start}; {node.var} < {end}; ++{node.var}) "
            f"s += {inner}; return s; }}()"
        )

    # ── constraint sum helper (returns LinearExpr) ───────────────────────────

    def _sum_constraint(self, node: SumNode) -> str:
        """Same as _sum but used when we know we need a LinearExpr result."""
        return self._sum(node)

    # ── variable declarations ────────────────────────────────────────────────

    def _var(self, v: VarNode) -> list[str]:
        """Emit OR-Tools MPVariable declarations."""
        lines: list[str] = []
        lb = self.emit_expr(v.lb) if v.lb is not None else "0.0"
        ub = self.emit_expr(v.ub) if v.ub is not None else "solver->infinity()"

        if v.vartype == "BINARY":
            lb, ub = "0.0", "1.0"

        if v.size is not None:
            size_expr = self.emit_expr(v.size)
            lines.append(f"std::vector<const operations_research::MPVariable*> {v.name};")
            lines.append(f"{v.name}.reserve({size_expr});")
            lines.append(f"for (int i = 0; i < {size_expr}; ++i) {{")
            if v.vartype == "BINARY":
                lines.append(
                    f'  {v.name}.push_back(solver->MakeBoolVar("{v.name}_" + std::to_string(i)));'
                )
            elif v.vartype == "INTEGER":
                lines.append(
                    f'  {v.name}.push_back(solver->MakeIntVar({lb}, {ub}, '
                    f'"{v.name}_" + std::to_string(i)));'
                )
            else:  # CONTINUOUS
                lines.append(
                    f'  {v.name}.push_back(solver->MakeNumVar({lb}, {ub}, '
                    f'"{v.name}_" + std::to_string(i)));'
                )
            lines.append("}")
        else:
            if v.vartype == "BINARY":
                lines.append(
                    f'const auto* {v.name} = solver->MakeBoolVar("{v.name}");'
                )
            elif v.vartype == "INTEGER":
                lines.append(
                    f'const auto* {v.name} = solver->MakeIntVar({lb}, {ub}, "{v.name}");'
                )
            else:
                lines.append(
                    f'const auto* {v.name} = solver->MakeNumVar({lb}, {ub}, "{v.name}");'
                )
        return lines

    # ── main code generator ──────────────────────────────────────────────────

    def generate(self, nodes: list[Any]) -> str:
        """Generate a complete C++ OR-Tools program from AST nodes."""
        buckets = self.collect(nodes)
        lines: list[str] = []

        # ── includes ─────────────────────────────────────────────────────────
        lines.append("#include <cstdlib>")
        lines.append("#include <iostream>")
        lines.append("#include <string>")
        lines.append("#include <vector>")
        lines.append("")
        lines.append('#include "ortools/linear_solver/linear_solver.h"')
        lines.append("")

        # ── main ─────────────────────────────────────────────────────────────
        lines.append("int main() {")

        # Problem name
        problem_name = "model"
        for p in buckets.get("ProblemNode", []):
            assert isinstance(p, ProblemNode)
            problem_name = p.name

        # Solver backend selection — default to SCIP (free, bundled with OR-Tools)
        lines.append("  std::unique_ptr<operations_research::MPSolver> solver(")
        lines.append('      operations_research::MPSolver::CreateSolver("SCIP"));')
        lines.append("  if (!solver) {")
        lines.append('    std::cerr << "Could not create solver SCIP" << std::endl;')
        lines.append("    return EXIT_FAILURE;")
        lines.append("  }")
        lines.append("")

        # ── params ───────────────────────────────────────────────────────────
        for p in buckets.get("ParamNode", []):
            assert isinstance(p, ParamNode)
            cpp_type = self._cpp_type(p.value)
            cpp_val = self._cpp_lit(p.value)
            if isinstance(p.value, list):
                lines.append(f"  {cpp_type} {p.name} = {cpp_val};")
            else:
                lines.append(f"  {cpp_type} {p.name} = {cpp_val};")
        if buckets.get("ParamNode"):
            lines.append("")

        # ── variables ────────────────────────────────────────────────────────
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            for vl in self._var(v):
                lines.append(f"  {vl}")
        if buckets.get("VarNode"):
            lines.append("")

        # ── objective ────────────────────────────────────────────────────────
        obj_nodes = buckets.get("ObjectiveNode", [])
        if obj_nodes:
            o = obj_nodes[0]
            assert isinstance(o, ObjectiveNode)
            lines.append("  operations_research::MPObjective* const objective =")
            if o.sense == "MAXIMIZE":
                lines.append("      solver->MutableObjective();")
                lines.append("  objective->SetMaximization();")
            else:
                lines.append("      solver->MutableObjective();")
                lines.append("  objective->SetMinimization();")
            lines.append("")
            lines.extend(self._emit_objective_terms(o))
            lines.append("")

        # ── constraints ──────────────────────────────────────────────────────
        ct_idx = 0
        for st in buckets.get("SubjectToNode", []):
            assert isinstance(st, SubjectToNode)
            for c in st.constraints:
                label = c.label if c.label else f"c{ct_idx}"
                lines.extend(self._emit_constraint(c, label))
                lines.append("")
                ct_idx += 1

        # ── solve ────────────────────────────────────────────────────────────
        lines.append("  const auto result_status = solver->Solve();")
        lines.append("")
        lines.append("  if (result_status == operations_research::MPSolver::OPTIMAL ||")
        lines.append("      result_status == operations_research::MPSolver::FEASIBLE) {")
        lines.append(f'    std::cout << "Problem: {problem_name}" << std::endl;')
        lines.append('    std::cout << "Status: Optimal" << std::endl;')
        lines.append('    std::cout << "Objective: " << objective->Value() << std::endl;')

        # Print variable values
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                lines.append(f"    for (int i = 0; i < {size_expr}; ++i) {{")
                lines.append(
                    f'      std::cout << "{v.name}[" << i << "] = " '
                    f"<< {v.name}[i]->solution_value() << std::endl;"
                )
                lines.append("    }")
            else:
                lines.append(
                    f'    std::cout << "{v.name} = " '
                    f"<< {v.name}->solution_value() << std::endl;"
                )

        lines.append("  } else {")
        lines.append('    std::cerr << "No optimal solution found." << std::endl;')
        lines.append("    return EXIT_FAILURE;")
        lines.append("  }")
        lines.append("")
        lines.append("  return EXIT_SUCCESS;")
        lines.append("}")
        lines.append("")

        return "\n".join(lines)

    # ── objective term emission ───────────────────────────────────────────────

    def _emit_objective_terms(self, o: ObjectiveNode) -> list[str]:
        """Emit code that builds the objective function via coefficient setting.

        For simple expressions we fall back to a LinearExpr assignment.
        """
        lines: list[str] = []
        expr_str = self.emit_expr(o.expr)
        lines.append(f"  // Objective: {o.sense}")
        lines.append("  {")
        lines.append(f"    operations_research::LinearExpr obj_expr = {expr_str};")
        lines.append("    objective->OptimizeLin(obj_expr);")
        lines.append("  }")
        return lines

    # ── constraint emission ──────────────────────────────────────────────────

    def _emit_constraint(self, c, label: str) -> list[str]:
        """Emit a single MPConstraint."""
        lines: list[str] = []
        lhs = self.emit_expr(c.lhs)
        rhs = self.emit_expr(c.rhs)

        if c.op == "<=":
            lines.append(f"  // Constraint: {label}")
            lines.append("  {")
            lines.append(f"    operations_research::LinearExpr lhs = {lhs};")
            lines.append(f"    operations_research::LinearExpr rhs_expr = {rhs};")
            lines.append(
                f'    operations_research::MPConstraint* const ct = '
                f'solver->MakeRowConstraint(-solver->infinity(), 0.0, "{label}");'
            )
            lines.append("    // lhs <= rhs  →  lhs - rhs <= 0")
            lines.append("    operations_research::LinearExpr diff = lhs - rhs_expr;")
            lines.append("    diff.AddToConstraint(ct);")
            lines.append("  }")
        elif c.op == ">=":
            lines.append(f"  // Constraint: {label}")
            lines.append("  {")
            lines.append(f"    operations_research::LinearExpr lhs = {lhs};")
            lines.append(f"    operations_research::LinearExpr rhs_expr = {rhs};")
            lines.append(
                f'    operations_research::MPConstraint* const ct = '
                f'solver->MakeRowConstraint(0.0, solver->infinity(), "{label}");'
            )
            lines.append("    // lhs >= rhs  →  lhs - rhs >= 0")
            lines.append("    operations_research::LinearExpr diff = lhs - rhs_expr;")
            lines.append("    diff.AddToConstraint(ct);")
            lines.append("  }")
        elif c.op == "==":
            lines.append(f"  // Constraint: {label}")
            lines.append("  {")
            lines.append(f"    operations_research::LinearExpr lhs = {lhs};")
            lines.append(f"    operations_research::LinearExpr rhs_expr = {rhs};")
            lines.append(
                f'    operations_research::MPConstraint* const ct = '
                f'solver->MakeRowConstraint(0.0, 0.0, "{label}");'
            )
            lines.append("    // lhs == rhs  →  lhs - rhs == 0")
            lines.append("    operations_research::LinearExpr diff = lhs - rhs_expr;")
            lines.append("    diff.AddToConstraint(ct);")
            lines.append("  }")

        return lines

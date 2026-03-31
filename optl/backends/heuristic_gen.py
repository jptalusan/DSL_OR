"""Heuristic (simulated annealing) backend for the OPTL compiler.

Generates a self-contained Python script that solves the optimization
problem using a greedy construction + simulated annealing local search.
No external solver dependencies required — only the Python standard library.
"""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode,
    SumNode, ConstraintNode,
)
from optl.backends.base import BaseGen


class HeuristicGen(BaseGen):
    """Generate a standalone heuristic solver script from an OPTL AST."""

    def _sum(self, node: SumNode) -> str:
        """Emit a plain Python sum comprehension."""
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"sum({inner} for {node.var} in range({start}, {end}))"

    def _var(self, _v: VarNode) -> list[str]:
        """Not used directly — variable init is handled inside the SA scaffold."""
        return []

    # ── code generation ──────────────────────────────────────────────────────

    def generate(self, nodes: list[Any]) -> str:
        """Generate a complete heuristic solver script from AST nodes."""
        buckets = self.collect(nodes)

        problem_name = "model"
        for p in buckets.get("ProblemNode", []):
            assert isinstance(p, ProblemNode)
            problem_name = p.name

        obj_nodes = buckets.get("ObjectiveNode", [])
        sense = "MAXIMIZE"
        if obj_nodes:
            assert isinstance(obj_nodes[0], ObjectiveNode)
            sense = obj_nodes[0].sense

        var_nodes: list[VarNode] = []
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            var_nodes.append(v)

        constraints: list[ConstraintNode] = []
        for st in buckets.get("SubjectToNode", []):
            assert isinstance(st, SubjectToNode)
            constraints.extend(st.constraints)

        lines: list[str] = []
        lines.append('"""')
        lines.append(f"Heuristic solver for: {problem_name}")
        lines.append("Greedy construction + simulated annealing.")
        lines.append("No external dependencies required.")
        lines.append('"""')
        lines.append("")
        lines.append("import copy")
        lines.append("import math")
        lines.append("import random")
        lines.append("")

        # ── params ───────────────────────────────────────────────────────────
        for p in buckets.get("ParamNode", []):
            assert isinstance(p, ParamNode)
            lines.append(f"{p.name} = {self.lit(p.value)}")
        if buckets.get("ParamNode"):
            lines.append("")

        # ── domain helpers ───────────────────────────────────────────────────
        lines.append("# ── Domain helpers ────────────────────────────────────")
        lines.append("")
        lines.extend(self._emit_domain_info(var_nodes))
        lines.append("")

        # ── objective function ───────────────────────────────────────────────
        lines.append("# ── Objective function ────────────────────────────────")
        lines.append(f"SENSE = \"{sense}\"")
        lines.append("")
        lines.extend(self._emit_objective_fn(obj_nodes, var_nodes))
        lines.append("")

        # ── feasibility checker ──────────────────────────────────────────────
        lines.append("# ── Feasibility checker ───────────────────────────────")
        lines.extend(self._emit_feasibility_fn(constraints, var_nodes))
        lines.append("")

        # ── penalty function (for infeasible solutions) ──────────────────────
        lines.append("# ── Constraint violation penalty ──────────────────────")
        lines.extend(self._emit_penalty_fn(constraints, var_nodes))
        lines.append("")

        # ── random solution generator ────────────────────────────────────────
        lines.append("# ── Random solution ─────────────────────────────────")
        lines.extend(self._emit_random_solution(var_nodes))
        lines.append("")

        # ── greedy construction ──────────────────────────────────────────────
        lines.append("# ── Greedy construction ───────────────────────────────")
        lines.extend(self._emit_greedy(var_nodes, sense))
        lines.append("")

        # ── neighbour generation ─────────────────────────────────────────────
        lines.append("# ── Neighbourhood move ────────────────────────────────")
        lines.extend(self._emit_neighbour(var_nodes))
        lines.append("")

        # ── simulated annealing ──────────────────────────────────────────────
        lines.append("# ── Simulated annealing ───────────────────────────────")
        lines.extend(self._emit_sa(sense))
        lines.append("")

        # ── main ─────────────────────────────────────────────────────────────
        lines.append("# ── Main ──────────────────────────────────────────────")
        lines.extend(self._emit_main(var_nodes, problem_name, sense))
        lines.append("")

        return "\n".join(lines)

    # ── private emitters ─────────────────────────────────────────────────────

    def _emit_domain_info(self, var_nodes: list[VarNode]) -> list[str]:
        """Emit metadata about each decision variable (type, bounds, size)."""
        lines: list[str] = []
        lines.append("VARIABLES = {")
        for v in var_nodes:
            size_str = self.emit_expr(v.size) if v.size is not None else "None"
            lb_str = self.emit_expr(v.lb) if v.lb is not None else "None"
            ub_str = self.emit_expr(v.ub) if v.ub is not None else "None"
            lines.append(
                f'    "{v.name}": {{"size": {size_str}, "type": "{v.vartype}", '
                f'"lb": {lb_str}, "ub": {ub_str}}},'
            )
        lines.append("}")
        return lines

    def _emit_objective_fn(
        self, obj_nodes: list[Any], var_nodes: list[VarNode]
    ) -> list[str]:
        """Emit an ``objective(sol)`` function that unpacks the solution dict."""
        lines: list[str] = []
        lines.append("def objective(sol):")
        lines.extend(self._emit_unpack(var_nodes, indent="    "))
        if obj_nodes:
            expr = self.emit_expr(obj_nodes[0].expr)
            lines.append(f"    return {expr}")
        else:
            lines.append("    return 0")
        return lines

    def _emit_feasibility_fn(
        self, constraints: list[ConstraintNode], var_nodes: list[VarNode]
    ) -> list[str]:
        """Emit an ``is_feasible(sol)`` function."""
        lines: list[str] = []
        lines.append("def is_feasible(sol):")
        lines.extend(self._emit_unpack(var_nodes, indent="    "))
        if not constraints:
            lines.append("    return True")
            return lines
        for c in constraints:
            lhs = self.emit_expr(c.lhs)
            rhs = self.emit_expr(c.rhs)
            lines.append(f"    if not ({lhs} {c.op} {rhs}):")
            lines.append("        return False")
        lines.append("    return True")
        return lines

    def _emit_penalty_fn(
        self, constraints: list[ConstraintNode], var_nodes: list[VarNode]
    ) -> list[str]:
        """Emit a ``penalty(sol)`` that returns total constraint violation magnitude."""
        lines: list[str] = []
        lines.append("def penalty(sol):")
        lines.extend(self._emit_unpack(var_nodes, indent="    "))
        lines.append("    p = 0.0")
        for c in constraints:
            lhs = self.emit_expr(c.lhs)
            rhs = self.emit_expr(c.rhs)
            if c.op == "<=":
                lines.append(f"    v = ({lhs}) - ({rhs})")
                lines.append("    if v > 0: p += v")
            elif c.op == ">=":
                lines.append(f"    v = ({rhs}) - ({lhs})")
                lines.append("    if v > 0: p += v")
            elif c.op == "==":
                lines.append(f"    p += abs(({lhs}) - ({rhs}))")
        lines.append("    return p")
        return lines

    def _emit_random_solution(self, var_nodes: list[VarNode]) -> list[str]:
        """Emit a ``random_solution()`` function."""
        lines: list[str] = []
        lines.append("def random_solution():")
        lines.append("    sol = {}")
        for v in var_nodes:
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                if v.vartype == "BINARY":
                    lines.append(
                        f'    sol["{v.name}"] = [random.randint(0, 1) '
                        f"for _ in range({size_expr})]"
                    )
                elif v.vartype == "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "100"
                    lines.append(
                        f'    sol["{v.name}"] = [random.randint({lb}, {ub}) '
                        f"for _ in range({size_expr})]"
                    )
                else:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0.0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "100.0"
                    lines.append(
                        f'    sol["{v.name}"] = [random.uniform({lb}, {ub}) '
                        f"for _ in range({size_expr})]"
                    )
            else:
                if v.vartype == "BINARY":
                    lines.append(f'    sol["{v.name}"] = random.randint(0, 1)')
                elif v.vartype == "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "100"
                    lines.append(f'    sol["{v.name}"] = random.randint({lb}, {ub})')
                else:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0.0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "100.0"
                    lines.append(f'    sol["{v.name}"] = random.uniform({lb}, {ub})')
        lines.append("    return sol")
        return lines

    def _emit_greedy(self, var_nodes: list[VarNode], sense: str) -> list[str]:
        """Emit a ``greedy_solution()`` that builds a feasible starting point.

        Strategy: for each variable slot, try each candidate value and keep
        the one that most improves the objective while remaining feasible.
        """
        lines: list[str] = []
        lines.append("def greedy_solution():")
        lines.append("    sol = {}")

        for v in var_nodes:
            candidates = self._greedy_candidates(v)
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                lines.append(f'    sol["{v.name}"] = [0] * {size_expr}')
                lines.append(f"    for idx in range({size_expr}):")
                lines.append("        best_val, best_obj = 0, None")
                lines.append(f"        for cand in {candidates}:")
                lines.append(f'            sol["{v.name}"][idx] = cand')
                lines.append("            if is_feasible(sol):")
                lines.append("                obj = objective(sol)")
                if sense == "MAXIMIZE":
                    lines.append("                if best_obj is None or obj > best_obj:")
                else:
                    lines.append("                if best_obj is None or obj < best_obj:")
                lines.append("                    best_val, best_obj = cand, obj")
                lines.append(f'        sol["{v.name}"][idx] = best_val')
            else:
                lines.append(f'    sol["{v.name}"] = 0')
                lines.append("    best_val, best_obj = 0, None")
                lines.append(f"    for cand in {candidates}:")
                lines.append(f'        sol["{v.name}"] = cand')
                lines.append("        if is_feasible(sol):")
                lines.append("            obj = objective(sol)")
                if sense == "MAXIMIZE":
                    lines.append("            if best_obj is None or obj > best_obj:")
                else:
                    lines.append("            if best_obj is None or obj < best_obj:")
                lines.append("                best_val, best_obj = cand, obj")
                lines.append(f'    sol["{v.name}"] = best_val')

        lines.append("    return sol")
        return lines

    @staticmethod
    def _greedy_candidates(v: VarNode) -> str:
        """Return a Python expression for candidate values to try during greedy."""
        if v.vartype == "BINARY":
            return "[0, 1]"
        return "[0, 1]"  # conservative for greedy; SA explores broader

    def _emit_neighbour(self, var_nodes: list[VarNode]) -> list[str]:
        """Emit a ``neighbour(sol)`` function that perturbs one variable slot."""
        lines: list[str] = []
        lines.append("def neighbour(sol):")
        lines.append("    new = copy.deepcopy(sol)")
        lines.append("    info = VARIABLES")
        lines.append("    var_name = random.choice(list(info.keys()))")
        lines.append("    meta = info[var_name]")
        lines.append("")
        lines.append("    if meta['size'] is not None:")
        lines.append("        idx = random.randint(0, meta['size'] - 1)")
        lines.append("    else:")
        lines.append("        idx = None")
        lines.append("")
        lines.append('    if meta["type"] == "BINARY":')
        lines.append("        if idx is not None:")
        lines.append("            new[var_name][idx] = 1 - new[var_name][idx]")
        lines.append("        else:")
        lines.append("            new[var_name] = 1 - new[var_name]")
        lines.append('    elif meta["type"] == "INTEGER":')
        lines.append("        lb = meta['lb'] if meta['lb'] is not None else 0")
        lines.append("        ub = meta['ub'] if meta['ub'] is not None else 1000")
        lines.append("        delta = random.choice([-2, -1, 1, 2])")
        lines.append("        if idx is not None:")
        lines.append("            new[var_name][idx] = max(lb, min(ub, new[var_name][idx] + delta))")
        lines.append("        else:")
        lines.append("            new[var_name] = max(lb, min(ub, new[var_name] + delta))")
        lines.append("    else:")
        lines.append("        lb = meta['lb'] if meta['lb'] is not None else 0.0")
        lines.append("        ub = meta['ub'] if meta['ub'] is not None else 1e8")
        lines.append("        delta = random.gauss(0, (ub - lb) * 0.05)")
        lines.append("        if idx is not None:")
        lines.append("            new[var_name][idx] = max(lb, min(ub, new[var_name][idx] + delta))")
        lines.append("        else:")
        lines.append("            new[var_name] = max(lb, min(ub, new[var_name] + delta))")
        lines.append("    return new")
        return lines

    def _emit_sa(self, sense: str) -> list[str]:
        """Emit the simulated annealing loop."""
        lines: list[str] = []
        lines.append("def simulated_annealing(")
        lines.append("    initial,")
        lines.append("    max_iter=50_000,")
        lines.append("    t_start=100.0,")
        lines.append("    t_end=0.01,")
        lines.append("    penalty_weight=1000.0,")
        lines.append("):")
        lines.append('    """Simulated annealing with adaptive penalty for infeasible moves."""')
        lines.append("    alpha = (t_end / t_start) ** (1.0 / max_iter)")
        lines.append("")
        lines.append("    def scored(sol):")
        lines.append("        obj = objective(sol)")
        lines.append("        pen = penalty(sol) * penalty_weight")
        if sense == "MAXIMIZE":
            lines.append("        return obj - pen")
        else:
            lines.append("        return -(obj + pen)")
        lines.append("")
        lines.append("    current = copy.deepcopy(initial)")
        lines.append("    best = copy.deepcopy(current)")
        lines.append("    current_score = scored(current)")
        lines.append("    best_score = current_score")
        lines.append("    temp = t_start")
        lines.append("")
        lines.append("    for iteration in range(max_iter):")
        lines.append("        cand = neighbour(current)")
        lines.append("        cand_score = scored(cand)")
        lines.append("        delta = cand_score - current_score")
        lines.append("")
        lines.append("        if delta > 0 or random.random() < math.exp(delta / max(temp, 1e-12)):")
        lines.append("            current = cand")
        lines.append("            current_score = cand_score")
        lines.append("            if current_score > best_score:")
        lines.append("                best = copy.deepcopy(current)")
        lines.append("                best_score = current_score")
        lines.append("")
        lines.append("        temp *= alpha")
        lines.append("")
        lines.append("    return best, best_score")
        return lines

    def _emit_main(
        self, var_nodes: list[VarNode], problem_name: str, sense: str
    ) -> list[str]:
        """Emit the if __name__ == '__main__' block."""
        lines: list[str] = []
        lines.append('if __name__ == "__main__":')
        lines.append(f'    print("Problem: {problem_name}")')
        lines.append('    print("Method:  Greedy + Simulated Annealing")')
        lines.append(f'    print("Sense:   {sense}")')
        lines.append("    print()")
        lines.append("")
        lines.append("    # Phase 1 — greedy construction")
        lines.append("    greedy_sol = greedy_solution()")
        lines.append("    greedy_obj = objective(greedy_sol)")
        lines.append("    greedy_ok = is_feasible(greedy_sol)")
        lines.append('    print(f"Greedy objective:  {greedy_obj}")')
        lines.append('    print(f"Greedy feasible:   {greedy_ok}")')
        lines.append("    print()")
        lines.append("")
        lines.append("    # Phase 2 — simulated annealing refinement")
        lines.append("    best_sol, best_score = simulated_annealing(greedy_sol)")
        lines.append("    best_obj = objective(best_sol)")
        lines.append("    best_ok = is_feasible(best_sol)")
        lines.append("")
        lines.append('    print(f"SA objective:      {best_obj}")')
        lines.append('    print(f"SA feasible:       {best_ok}")')
        lines.append('    print(f"SA internal score: {best_score}")')
        lines.append("    print()")
        lines.append("")
        lines.append("    # Print solution")
        lines.append('    print("Solution:")')
        for v in var_nodes:
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                lines.append(f"    for i in range({size_expr}):")
                lines.append(f'        print(f"  {v.name}[{{i}}] = {{best_sol[\'{v.name}\'][i]}}")')
            else:
                lines.append(f'    print(f"  {v.name} = {{best_sol[\'{v.name}\']}}")')
        return lines

    # ── shared helper ────────────────────────────────────────────────────────

    @staticmethod
    def _emit_unpack(var_nodes: list[VarNode], indent: str = "    ") -> list[str]:
        """Emit lines that unpack ``sol`` dict into local variable names."""
        lines: list[str] = []
        for v in var_nodes:
            lines.append(f'{indent}{v.name} = sol["{v.name}"]')
        return lines

"""Dynamic programming backend for the OPTL compiler.

Analyses the OPTL AST to detect DP-amenable structure (knapsack variants,
bounded resource allocation) and generates a specialised zero-dependency
Python DP solver.  Falls back to memoised brute-force enumeration for
small problems whose structure is not recognised.

Supported problem patterns
--------------------------
* **0/1 Knapsack** — BINARY variables, linear SUM objective, one or more
  ``SUM(w[i]*x[i] …) <= capacity`` constraints.
* **Bounded Knapsack** — INTEGER variables with ``>= 0`` and an upper bound
  (explicit or inferred from constraints), same constraint shape.
* **General finite-domain** — any problem where every variable has a small
  finite domain (BINARY, or INTEGER with tight bounds).  Solved via
  memoised enumeration over the Cartesian product of variable domains.
"""

from __future__ import annotations

from typing import Any

from optl.ast_nodes import (
    NumberNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode,
    ConstraintNode,
)
from optl.backends.base import BaseGen


# ── AST analysis helpers ─────────────────────────────────────────────────────

def _is_sum_of_products(node: Any) -> bool:
    """Return True if *node* is ``SUM(a[i]*x[i] FOR i IN …)``."""
    if not isinstance(node, SumNode):
        return False
    return _is_product_pair(node.expr)


def _is_product_pair(node: Any) -> bool:
    """Check if *node* is ``a[i] * b[i]`` (two indexed accesses multiplied)."""
    if isinstance(node, BinOpNode) and node.op == "*":
        return _is_indexed(node.left) and _is_indexed(node.right)
    return False


def _is_indexed(node: Any) -> bool:
    return isinstance(node, IndexNode)


def _extract_sum_coeff_var(node: SumNode) -> tuple[str, str] | None:
    """From ``SUM(a[i]*x[i] FOR i IN …)`` return ``("a", "x")``."""
    expr = node.expr
    if not (isinstance(expr, BinOpNode) and expr.op == "*"):
        return None
    left, right = expr.left, expr.right
    if isinstance(left, IndexNode) and isinstance(right, IndexNode):
        return (left.name, right.name)
    return None


def _is_scalar_param(node: Any) -> bool:
    """True for a bare identifier (parameter reference)."""
    return isinstance(node, IdentNode)


def _extract_knapsack_constraint(
    c: ConstraintNode,
) -> tuple[str, str, str, str] | None:
    """Try to decompose a constraint into knapsack form.

    Returns ``(weight_param, var_name, op, capacity_param)`` or *None*.
    Pattern: ``SUM(w[i]*x[i] FOR i IN …) <= cap``.
    """
    lhs, rhs = c.lhs, c.rhs

    if isinstance(lhs, SumNode) and _is_sum_of_products(lhs) and _is_scalar_param(rhs):
        pair = _extract_sum_coeff_var(lhs)
        if pair:
            return (pair[0], pair[1], c.op, rhs.name)  # type: ignore[union-attr]

    # Handle flipped form:  cap >= SUM(…)
    if isinstance(rhs, SumNode) and _is_sum_of_products(rhs) and _is_scalar_param(lhs):
        pair = _extract_sum_coeff_var(rhs)
        if pair:
            flipped = {"<=": ">=", ">=": "<=", "==": "=="}.get(c.op, c.op)
            return (pair[0], pair[1], flipped, lhs.name)  # type: ignore[union-attr]

    return None


# ── Code generator ───────────────────────────────────────────────────────────

class DPGen(BaseGen):
    """Generate a zero-dependency Python DP solver from an OPTL AST."""

    def _sum(self, node: SumNode) -> str:
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"sum({inner} for {node.var} in range({start}, {end}))"

    def _var(self, v: VarNode) -> list[str]:
        return []

    # ── entry point ──────────────────────────────────────────────────────────

    def generate(self, nodes: list[Any]) -> str:
        buckets = self.collect(nodes)

        problem_name = "model"
        for p in buckets.get("ProblemNode", []):
            assert isinstance(p, ProblemNode)
            problem_name = p.name

        params: list[ParamNode] = []
        for p in buckets.get("ParamNode", []):
            assert isinstance(p, ParamNode)
            params.append(p)

        var_nodes: list[VarNode] = []
        for v in buckets.get("VarNode", []):
            assert isinstance(v, VarNode)
            var_nodes.append(v)

        obj_nodes = buckets.get("ObjectiveNode", [])
        sense = "MAXIMIZE"
        obj_expr: Any = None
        if obj_nodes:
            assert isinstance(obj_nodes[0], ObjectiveNode)
            sense = obj_nodes[0].sense
            obj_expr = obj_nodes[0].expr

        constraints: list[ConstraintNode] = []
        for st in buckets.get("SubjectToNode", []):
            assert isinstance(st, SubjectToNode)
            constraints.extend(st.constraints)

        # ── try to detect knapsack structure ─────────────────────────────────
        knapsack = self._detect_knapsack(var_nodes, obj_expr, constraints)

        if knapsack is not None:
            return self._gen_knapsack(
                problem_name, params, var_nodes, sense,
                obj_expr, constraints, knapsack,
            )

        # ── fallback: memoised enumeration ───────────────────────────────────
        return self._gen_enumeration(
            problem_name, params, var_nodes, sense,
            obj_expr, constraints,
        )

    # ── knapsack detection ───────────────────────────────────────────────────

    def _detect_knapsack(
        self,
        var_nodes: list[VarNode],
        obj_expr: Any,
        constraints: list[ConstraintNode],
    ) -> dict[str, Any] | None:
        """Return knapsack metadata dict if the problem matches, else None.

        Requirements:
        * Exactly one indexed variable array (BINARY or INTEGER >= 0).
        * Objective is ``SUM(value[i] * x[i] FOR i IN 0..n)``.
        * Every constraint is ``SUM(w[i] * x[i] …) <= cap``.
        """
        # Single indexed variable array
        if len(var_nodes) != 1:
            return None
        var = var_nodes[0]
        if var.size is None:
            return None
        if var.vartype not in ("BINARY", "INTEGER"):
            return None

        # Objective must be SUM of products
        if not isinstance(obj_expr, SumNode) or not _is_sum_of_products(obj_expr):
            return None
        obj_pair = _extract_sum_coeff_var(obj_expr)
        if obj_pair is None or obj_pair[1] != var.name:
            return None

        # All constraints must be knapsack-form with <= operator
        knapsack_constraints: list[tuple[str, str]] = []  # (weight_param, cap_param)
        for c in constraints:
            info = _extract_knapsack_constraint(c)
            if info is None:
                return None
            weight_param, var_name, op, cap_param = info
            if var_name != var.name:
                return None
            if op != "<=":
                return None
            knapsack_constraints.append((weight_param, cap_param))

        if not knapsack_constraints:
            return None

        return {
            "value_param": obj_pair[0],
            "var_name": var.name,
            "vartype": var.vartype,
            "constraints": knapsack_constraints,
        }

    # ── knapsack DP generator ────────────────────────────────────────────────

    def _gen_knapsack(
        self,
        problem_name: str,
        params: list[ParamNode],
        var_nodes: list[VarNode],
        sense: str,
        obj_expr: Any,
        constraints: list[ConstraintNode],
        ks: dict[str, Any],
    ) -> str:
        var = var_nodes[0]
        value_param = ks["value_param"]
        vartype = ks["vartype"]
        ks_constraints: list[tuple[str, str]] = ks["constraints"]
        num_dims = len(ks_constraints)

        lines: list[str] = []
        lines.append('"""')
        lines.append(f"Dynamic programming solver for: {problem_name}")
        if num_dims == 1:
            lines.append(f"Detected pattern: {'0/1' if vartype == 'BINARY' else 'bounded'} knapsack")
        else:
            lines.append(
                f"Detected pattern: multi-dimensional "
                f"({'0/1' if vartype == 'BINARY' else 'bounded'}) knapsack "
                f"({num_dims} resource constraints)"
            )
        lines.append("No external dependencies required.")
        lines.append('"""')
        lines.append("")

        # ── params ───────────────────────────────────────────────────────────
        for p in params:
            lines.append(f"{p.name} = {self.lit(p.value)}")
        if params:
            lines.append("")

        n_expr = self.emit_expr(var.size)

        # ── 1-D knapsack (classic) ───────────────────────────────────────────
        if num_dims == 1:
            w_param, cap_param = ks_constraints[0]
            lines.extend(self._gen_1d_knapsack(
                problem_name, var.name, n_expr, value_param,
                w_param, cap_param, vartype, sense,
            ))
        else:
            # ── multi-dimensional knapsack ───────────────────────────────────
            lines.extend(self._gen_nd_knapsack(
                problem_name, var.name, n_expr, value_param,
                ks_constraints, vartype, sense,
            ))

        return "\n".join(lines)

    # ── 1-D knapsack DP ─────────────────────────────────────────────────────

    def _gen_1d_knapsack(
        self,
        problem_name: str,
        var_name: str,
        n_expr: str,
        value_param: str,
        weight_param: str,
        cap_param: str,
        vartype: str,
        sense: str,
    ) -> list[str]:
        lines: list[str] = []

        if vartype == "BINARY":
            lines.append("def solve():")
            lines.append('    """0/1 Knapsack DP — O(n * capacity)."""')
            lines.append(f"    _n = {n_expr}")
            lines.append(f"    W = int({cap_param})")
            lines.append("")

            if sense == "MAXIMIZE":
                lines.append("    # dp[j] = best value achievable with capacity j")
                lines.append("    dp = [0] * (W + 1)")
                lines.append("    # track which items were selected")
                lines.append("    chosen = [[False] * _n for _ in range(W + 1)]")
                lines.append("")
                lines.append("    for i in range(_n):")
                lines.append(f"        w_i = int({weight_param}[i])")
                lines.append(f"        v_i = {value_param}[i]")
                lines.append("        for j in range(W, w_i - 1, -1):")
                lines.append("            if dp[j - w_i] + v_i > dp[j]:")
                lines.append("                dp[j] = dp[j - w_i] + v_i")
                lines.append("                chosen[j] = chosen[j - w_i][:]")
                lines.append("                chosen[j][i] = True")
                lines.append("")
                lines.append("    best_val = dp[W]")
                lines.append("    selection = [1 if chosen[W][i] else 0 for i in range(_n)]")
            else:
                lines.append("    INF = float('inf')")
                lines.append("    dp = [INF] * (W + 1)")
                lines.append("    dp[0] = 0")
                lines.append("    chosen = [[False] * _n for _ in range(W + 1)]")
                lines.append("")
                lines.append("    for i in range(_n):")
                lines.append(f"        w_i = int({weight_param}[i])")
                lines.append(f"        v_i = {value_param}[i]")
                lines.append("        for j in range(W, w_i - 1, -1):")
                lines.append("            if dp[j - w_i] + v_i < dp[j]:")
                lines.append("                dp[j] = dp[j - w_i] + v_i")
                lines.append("                chosen[j] = chosen[j - w_i][:]")
                lines.append("                chosen[j][i] = True")
                lines.append("")
                lines.append("    best_val = dp[W]")
                lines.append("    selection = [1 if chosen[W][i] else 0 for i in range(_n)]")

            lines.append("    return best_val, selection")
            lines.append("")

        else:
            # INTEGER (bounded knapsack)
            lines.append("def solve():")
            lines.append('    """Bounded knapsack DP — O(n * capacity * max_count)."""')
            lines.append(f"    _n = {n_expr}")
            lines.append(f"    W = int({cap_param})")
            lines.append("")

            if sense == "MAXIMIZE":
                lines.append("    dp = [0] * (W + 1)")
                lines.append("    counts = [[0] * _n for _ in range(W + 1)]")
                lines.append("")
                lines.append("    for i in range(_n):")
                lines.append(f"        w_i = int({weight_param}[i])")
                lines.append(f"        v_i = {value_param}[i]")
                lines.append("        if w_i <= 0:")
                lines.append("            continue")
                lines.append("        max_k = W // w_i")
                lines.append("        for j in range(W, -1, -1):")
                lines.append("            for k in range(1, max_k + 1):")
                lines.append("                if k * w_i > j:")
                lines.append("                    break")
                lines.append("                if dp[j - k * w_i] + k * v_i > dp[j]:")
                lines.append("                    dp[j] = dp[j - k * w_i] + k * v_i")
                lines.append("                    counts[j] = counts[j - k * w_i][:]")
                lines.append("                    counts[j][i] = k")
            else:
                lines.append("    INF = float('inf')")
                lines.append("    dp = [INF] * (W + 1)")
                lines.append("    dp[0] = 0")
                lines.append("    counts = [[0] * _n for _ in range(W + 1)]")
                lines.append("")
                lines.append("    for i in range(_n):")
                lines.append(f"        w_i = int({weight_param}[i])")
                lines.append(f"        v_i = {value_param}[i]")
                lines.append("        if w_i <= 0:")
                lines.append("            continue")
                lines.append("        max_k = W // w_i")
                lines.append("        for j in range(W, -1, -1):")
                lines.append("            for k in range(1, max_k + 1):")
                lines.append("                if k * w_i > j:")
                lines.append("                    break")
                lines.append("                if dp[j - k * w_i] + k * v_i < dp[j]:")
                lines.append("                    dp[j] = dp[j - k * w_i] + k * v_i")
                lines.append("                    counts[j] = counts[j - k * w_i][:]")
                lines.append("                    counts[j][i] = k")

            lines.append("")
            lines.append("    best_val = dp[W]")
            lines.append("    selection = counts[W]")
            lines.append("    return best_val, selection")
            lines.append("")

        # ── main ─────────────────────────────────────────────────────────────
        lines.extend(self._gen_main(problem_name, var_name, n_expr, sense))
        return lines

    # ── multi-dimensional knapsack DP ────────────────────────────────────────

    def _gen_nd_knapsack(
        self,
        problem_name: str,
        var_name: str,
        n_expr: str,
        value_param: str,
        ks_constraints: list[tuple[str, str]],
        vartype: str,
        sense: str,
    ) -> list[str]:
        """Multi-dimensional knapsack via dict-based DP over capacity tuples."""
        lines: list[str] = []
        num_dims = len(ks_constraints)

        lines.append("def solve():")
        lines.append(f'    """Multi-dimensional knapsack DP ({num_dims} resources)."""')
        lines.append(f"    _n = {n_expr}")
        lines.append("")

        # Capacity vector
        cap_names = [c[1] for c in ks_constraints]
        weight_names = [c[0] for c in ks_constraints]
        lines.append(f"    caps = ({', '.join(f'int({c})' for c in cap_names)},)")
        lines.append(f"    weight_arrays = [{', '.join(weight_names)}]")
        lines.append(f"    dims = {num_dims}")
        lines.append("")

        cmp_better = ">" if sense == "MAXIMIZE" else "<"
        init_worst = "0" if sense == "MAXIMIZE" else "float('inf')"

        lines.append("    # dp maps capacity-tuple → (best_value, selection_list)")
        lines.append("    zero_sel = [0] * _n")
        lines.append(f"    dp = {{caps: ({init_worst}, zero_sel[:])}}")
        lines.append("")

        if vartype == "BINARY":
            lines.append("    for i in range(_n):")
            lines.append(f"        v_i = {value_param}[i]")
            lines.append("        w_i = tuple(int(weight_arrays[d][i]) for d in range(dims))")
            lines.append("        new_dp = {}")
            lines.append("        for state, (val, sel) in dp.items():")
            lines.append("            # option 1: don't take item i")
            lines.append("            if state not in new_dp or "
                         f"val {cmp_better} new_dp[state][0]:")
            lines.append("                new_dp[state] = (val, sel)")
            lines.append("            # option 2: take item i")
            lines.append("            new_state = tuple(state[d] - w_i[d] for d in range(dims))")
            lines.append("            if all(s >= 0 for s in new_state):")
            lines.append("                new_val = val + v_i")
            lines.append("                if new_state not in new_dp or "
                         f"new_val {cmp_better} new_dp[new_state][0]:")
            lines.append("                    new_sel = sel[:]")
            lines.append("                    new_sel[i] = 1")
            lines.append("                    new_dp[new_state] = (new_val, new_sel)")
            lines.append("        dp = new_dp")
        else:
            # INTEGER (bounded) — enumerate counts per item
            lines.append("    for i in range(_n):")
            lines.append(f"        v_i = {value_param}[i]")
            lines.append("        w_i = tuple(int(weight_arrays[d][i]) for d in range(dims))")
            lines.append("        if all(ww == 0 for ww in w_i):")
            lines.append("            continue")
            lines.append("        max_k = min(caps[d] // w_i[d] for d in range(dims) "
                         "if w_i[d] > 0) if any(ww > 0 for ww in w_i) else 0")
            lines.append("        new_dp = {}")
            lines.append("        for state, (val, sel) in dp.items():")
            lines.append("            for k in range(0, max_k + 1):")
            lines.append("                new_state = tuple(state[d] - k * w_i[d] "
                         "for d in range(dims))")
            lines.append("                if any(s < 0 for s in new_state):")
            lines.append("                    break")
            lines.append("                new_val = val + k * v_i")
            lines.append("                if new_state not in new_dp or "
                         f"new_val {cmp_better} new_dp[new_state][0]:")
            lines.append("                    new_sel = sel[:]")
            lines.append("                    new_sel[i] = k")
            lines.append("                    new_dp[new_state] = (new_val, new_sel)")
            lines.append("        dp = new_dp")

        lines.append("")
        lines.append("    # find best across all remaining-capacity states")
        lines.append(f"    best_val = {init_worst}")
        lines.append("    best_sel = zero_sel")
        lines.append("    for state, (val, sel) in dp.items():")
        lines.append(f"        if val {cmp_better} best_val:")
        lines.append("            best_val = val")
        lines.append("            best_sel = sel")
        lines.append("")
        lines.append("    return best_val, best_sel")
        lines.append("")

        lines.extend(self._gen_main(problem_name, var_name, n_expr, sense))
        return lines

    # ── enumeration fallback ─────────────────────────────────────────────────

    def _gen_enumeration(
        self,
        problem_name: str,
        params: list[ParamNode],
        var_nodes: list[VarNode],
        sense: str,
        obj_expr: Any,
        constraints: list[ConstraintNode],
    ) -> str:
        """Generate brute-force enumeration for small finite-domain problems."""
        lines: list[str] = []
        lines.append('"""')
        lines.append(f"Dynamic programming solver for: {problem_name}")
        lines.append("Pattern not recognised — using memoised enumeration.")
        lines.append("Suitable for small problem instances only.")
        lines.append('"""')
        lines.append("")
        lines.append("import itertools")
        lines.append("")

        # Params
        for p in params:
            lines.append(f"{p.name} = {self.lit(p.value)}")
        if params:
            lines.append("")

        # Build domain list per variable slot
        lines.append("# ── Variable domains ──────────────────────────────────")
        domain_exprs: list[str] = []
        var_slot_names: list[str] = []
        for v in var_nodes:
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                if v.vartype == "BINARY":
                    lines.append(
                        f"domains_{v.name} = [range(0, 2)] * {size_expr}"
                    )
                elif v.vartype == "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "10"
                    lines.append(
                        f"domains_{v.name} = [range({lb}, {ub} + 1)] * {size_expr}"
                    )
                else:
                    lines.append(
                        f"# WARNING: CONTINUOUS variable '{v.name}' discretised to integers"
                    )
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "10"
                    lines.append(
                        f"domains_{v.name} = [range(int({lb}), int({ub}) + 1)] * {size_expr}"
                    )
                domain_exprs.append(f"domains_{v.name}")
                var_slot_names.append(v.name)
            else:
                if v.vartype == "BINARY":
                    lines.append(f"domain_{v.name} = [range(0, 2)]")
                elif v.vartype == "INTEGER":
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "10"
                    lines.append(f"domain_{v.name} = [range({lb}, {ub} + 1)]")
                else:
                    lb = self.emit_expr(v.lb) if v.lb is not None else "0"
                    ub = self.emit_expr(v.ub) if v.ub is not None else "10"
                    lines.append(
                        f"# WARNING: CONTINUOUS variable '{v.name}' discretised"
                    )
                    lines.append(f"domain_{v.name} = [range(int({lb}), int({ub}) + 1)]")
                domain_exprs.append(f"domain_{v.name}")
                var_slot_names.append(v.name)

        lines.append(f"all_domains = {' + '.join(domain_exprs)}")
        lines.append("")

        # Objective function
        lines.append("def objective(sol_flat):")
        lines.extend(self._emit_unpack_flat(var_nodes, "    "))
        if obj_expr is not None:
            lines.append(f"    return {self.emit_expr(obj_expr)}")
        else:
            lines.append("    return 0")
        lines.append("")

        # Feasibility
        lines.append("def is_feasible(sol_flat):")
        lines.extend(self._emit_unpack_flat(var_nodes, "    "))
        if not constraints:
            lines.append("    return True")
        else:
            for c in constraints:
                lhs = self.emit_expr(c.lhs)
                rhs = self.emit_expr(c.rhs)
                lines.append(f"    if not ({lhs} {c.op} {rhs}):")
                lines.append("        return False")
            lines.append("    return True")
        lines.append("")

        # Solve via enumeration
        cmp = ">" if sense == "MAXIMIZE" else "<"
        init = "float('-inf')" if sense == "MAXIMIZE" else "float('inf')"

        lines.append("def solve():")
        lines.append(f'    """Enumerate all feasible assignments."""')
        lines.append(f"    best_val = {init}")
        lines.append("    best_sol = None")
        lines.append("    for combo in itertools.product(*all_domains):")
        lines.append("        sol = list(combo)")
        lines.append("        if not is_feasible(sol):")
        lines.append("            continue")
        lines.append("        val = objective(sol)")
        lines.append(f"        if val {cmp} best_val:")
        lines.append("            best_val = val")
        lines.append("            best_sol = sol[:]")
        lines.append("    return best_val, best_sol")
        lines.append("")

        # Main
        lines.append('if __name__ == "__main__":')
        lines.append(f'    print("Problem: {problem_name}")')
        lines.append('    print("Method:  Exhaustive enumeration (DP fallback)")')
        lines.append(f'    print("Sense:   {sense}")')
        lines.append("    print()")
        lines.append("    best_val, best_sol = solve()")
        lines.append("    if best_sol is None:")
        lines.append('        print("No feasible solution found.")')
        lines.append("    else:")
        lines.append('        print(f"Objective: {best_val}")')
        lines.append('        print("Solution:")')

        # Print per-variable
        offset = 0
        for v in var_nodes:
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                lines.append(f"        for i in range({size_expr}):")
                lines.append(
                    f'            print(f"  {v.name}[{{i}}] = {{best_sol[{offset} + i]}}")'
                )
                lines.append(f"        offset_{v.name} = {offset}")
                offset_str = f"{offset} + {size_expr}"
            else:
                lines.append(f'        print(f"  {v.name} = {{best_sol[{offset}]}}")')
                offset_str = f"{offset} + 1"
            offset = offset_str  # type: ignore[assignment]

        lines.append("")
        return "\n".join(lines)

    # ── shared helpers ───────────────────────────────────────────────────────

    def _emit_unpack_flat(self, var_nodes: list[VarNode], indent: str) -> list[str]:
        """Unpack a flat solution list into named variables."""
        lines: list[str] = []
        offset = "0"
        for v in var_nodes:
            if v.size is not None:
                size_expr = self.emit_expr(v.size)
                lines.append(f"{indent}{v.name} = sol_flat[{offset}:{offset} + {size_expr}]")
                offset = f"{offset} + {size_expr}"
            else:
                lines.append(f"{indent}{v.name} = sol_flat[{offset}]")
                offset = f"{offset} + 1"
        return lines

    @staticmethod
    def _gen_main(
        problem_name: str, var_name: str, n_expr: str, sense: str,
    ) -> list[str]:
        """Emit the standard main block for knapsack solvers."""
        lines: list[str] = []
        lines.append('if __name__ == "__main__":')
        lines.append(f'    print("Problem: {problem_name}")')
        lines.append('    print("Method:  Dynamic Programming")')
        lines.append(f'    print("Sense:   {sense}")')
        lines.append("    print()")
        lines.append("    best_val, selection = solve()")
        lines.append('    print(f"Objective: {best_val}")')
        lines.append("    print()")
        lines.append('    print("Solution:")')
        lines.append(f"    for i in range({n_expr}):")
        lines.append(f'        print(f"  {var_name}[{{i}}] = {{selection[i]}}")')
        lines.append("")
        return lines

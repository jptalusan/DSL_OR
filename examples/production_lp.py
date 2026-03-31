"""Example: compile a production planning model to CPLEX and PuLP."""

from optl import compile_optl

SOURCE = """\
PROBLEM production
PARAM n = 3
PARAM profit = [25, 30, 14]
PARAM labor = [2, 4, 3]
PARAM material = [4, 1, 3]
PARAM labor_cap = 100
PARAM material_cap = 120
VAR x[n] INTEGER >= 0
MAXIMIZE SUM(profit[i] * x[i] FOR i IN 0..n)
SUBJECT TO
  labor_limit: SUM(labor[i] * x[i] FOR i IN 0..n) <= labor_cap
  material_limit: SUM(material[i] * x[i] FOR i IN 0..n) <= material_cap
SOLVE WITH PULP
"""

if __name__ == "__main__":
    print("# === PuLP backend ===")
    print(compile_optl(SOURCE, "PULP"))
    print()
    print("# === CPLEX backend ===")
    print(compile_optl(SOURCE, "CPLEX"))

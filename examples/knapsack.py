"""Example: compile a knapsack problem from OPTL to PuLP Python."""

from optl import compile_optl

SOURCE = """\
PROBLEM knapsack
PARAM n = 5
PARAM values = [10, 20, 30, 40, 50]
PARAM weights = [5, 10, 15, 20, 25]
PARAM capacity = 40
VAR x[n] BINARY
MAXIMIZE SUM(values[i] * x[i] FOR i IN 0..n)
SUBJECT TO
  weight_limit: SUM(weights[i] * x[i] FOR i IN 0..n) <= capacity
SOLVE WITH PULP
"""

if __name__ == "__main__":
    code = compile_optl(SOURCE)
    print("# Generated PuLP code:")
    print(code)

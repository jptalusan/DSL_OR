"""Example: end-to-end NL → OPTL → Python code.

Requires ANTHROPIC_API_KEY environment variable.
"""

import os

from optl import compile_optl

DESCRIPTION = """
I need to solve a knapsack problem. I have 4 items.
Their values are 60, 100, 120, and 80.
Their weights are 10, 20, 30, and 15.
My knapsack can carry at most 50 units of weight.
I want to maximize the total value of items I select.
"""

if __name__ == "__main__":
    if "ANTHROPIC_API_KEY" not in os.environ:
        print("Set ANTHROPIC_API_KEY to run this example.")
        print("Showing a static compilation instead:\n")
        static_source = """\
PROBLEM knapsack
PARAM n = 4
PARAM values = [60, 100, 120, 80]
PARAM weights = [10, 20, 30, 15]
PARAM capacity = 50
VAR x[n] BINARY
MAXIMIZE SUM(values[i] * x[i] FOR i IN 0..n)
SUBJECT TO
  weight_limit: SUM(weights[i] * x[i] FOR i IN 0..n) <= capacity
SOLVE WITH PULP"""
        print("OPTL source:")
        print(static_source)
        print("\nGenerated Python:")
        print(compile_optl(static_source))
    else:
        from optl.nl.llm_frontend import nl_to_optl

        print("Generating OPTL from natural language...")
        optl_source = nl_to_optl(DESCRIPTION)
        print("\nOPTL source:")
        print(optl_source)
        print("\nGenerated Python:")
        print(compile_optl(optl_source))

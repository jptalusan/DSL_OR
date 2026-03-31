# OPTL — Optimization Problem Language

OPTL is a domain-specific language (DSL) and multi-backend compiler for mathematical optimization. It converts a simple, human-readable modeling language into executable solver code.

```
OPTL source  ──>  Lexer  ──>  Parser  ──>  AST  ──>  Backend  ──>  Output
                                                        │
                              ┌──────────┬──────────┬───┼───┬──────────┬──────────┐
                              ▼          ▼          ▼   ▼   ▼          ▼          ▼
                         Python/PuLP  docplex    Hexaly LaTeX  C++/OR-Tools  Heuristic  DP
```

The lexer and parser read OPTL. The backend is a code generator that walks the AST and **prints strings** in whatever target language you want. Adding a new output target means writing one new file — the lexer and parser never change.

## Hello World

Here is a minimal OPTL model — a knapsack problem:

```
PROBLEM knapsack
PARAM n = 3
PARAM values = [60, 100, 120]
PARAM weights = [10, 20, 30]
PARAM capacity = 50
VAR x[n] BINARY
MAXIMIZE SUM(values[i] * x[i] FOR i IN 0..n)
SUBJECT TO
  weight_limit: SUM(weights[i] * x[i] FOR i IN 0..n) <= capacity
SOLVE WITH PULP
```

Every OPTL model has this structure:

| Keyword      | Purpose                                  |
|-------------|------------------------------------------|
| `PROBLEM`   | Names the model                          |
| `PARAM`     | Declares data (numbers, lists)           |
| `VAR`       | Declares decision variables with a type (`BINARY`, `INTEGER`, `CONTINUOUS`) and optional bounds |
| `MAXIMIZE` / `MINIMIZE` | Sets the objective function |
| `SUBJECT TO` | Defines constraints (with optional labels) |
| `SOLVE WITH` | Selects the backend                     |

### Compiling it

```python
from optl import compile_optl

source = """
PROBLEM knapsack
PARAM n = 3
PARAM values = [60, 100, 120]
PARAM weights = [10, 20, 30]
PARAM capacity = 50
VAR x[n] BINARY
MAXIMIZE SUM(values[i] * x[i] FOR i IN 0..n)
SUBJECT TO
  weight_limit: SUM(weights[i] * x[i] FOR i IN 0..n) <= capacity
SOLVE WITH PULP
"""

print(compile_optl(source))  # uses the SOLVE WITH directive (PULP)
```

This outputs a complete, runnable Python script:

```python
import pulp

# Problem: knapsack
n = 3
values = [60, 100, 120]
weights = [10, 20, 30]
capacity = 50

prob = pulp.LpProblem("knapsack", pulp.LpMaximize)

x = [pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n)]

prob += pulp.lpSum((values[i] * x[i]) for i in range(0, n))

prob += (pulp.lpSum((weights[i] * x[i]) for i in range(0, n)) <= capacity, "weight_limit")

prob.solve()
print(f"Status: {pulp.LpStatus[prob.status]}")
print(f"Objective: {pulp.value(prob.objective)}")
```

You can also override the backend:

```python
compile_optl(source, "CPLEX")      # generates docplex Python
compile_optl(source, "HEXALY")     # generates Hexaly Python
compile_optl(source, "LATEX")      # generates LaTeX math notation
compile_optl(source, "CPP")        # generates C++ / OR-Tools
compile_optl(source, "HEURISTIC")  # generates SA heuristic solver (no deps)
compile_optl(source, "DP")         # generates DP solver (no deps)
```

## Available Backends

| Backend     | Output                        | `SOLVE WITH` value | Dependencies         |
|-------------|-------------------------------|---------------------|----------------------|
| PuLP        | Python / `pulp`               | `PULP`              | `pulp`               |
| CPLEX       | Python / `docplex`            | `CPLEX`             | `docplex`            |
| Hexaly      | Python / `hexaly`             | `HEXALY`            | `hexaly`             |
| LaTeX       | LaTeX `align*`                | `LATEX`             | None                 |
| C++         | C++ / Google OR-Tools         | `CPP`               | OR-Tools C++ headers |
| Heuristic   | Python (SA meta-heuristic)    | `HEURISTIC`         | None (stdlib only)   |
| DP          | Python (dynamic programming)  | `DP`                | None (stdlib only)   |

### Solver-free backends

The **Heuristic** and **DP** backends generate self-contained Python scripts that use only the standard library — no solver installation required.

- **Heuristic** — greedy construction + simulated annealing. Works on any problem shape. Approximate.
- **DP** — detects knapsack structure (0/1, bounded, multi-dimensional) and emits specialised dynamic programming. Falls back to brute-force enumeration for small unrecognised problems. Exact for recognised patterns.

## Adding a New Backend

A backend is a class that subclasses `BaseGen` and implements three methods. That's it — no changes to the lexer, parser, or any existing backend.

### Step 1: Create the generator file

Create `optl/backends/mybackend_gen.py`:

```python
from optl.ast_nodes import (
    ProblemNode, ParamNode, VarNode, ObjectiveNode, SubjectToNode,
    SolveNode, SumNode,
)
from optl.backends.base import BaseGen


class MyBackendGen(BaseGen):

    def _sum(self, node: SumNode) -> str:
        """How your target language writes a summation."""
        inner = self.emit_expr(node.expr)
        start = self.emit_expr(node.start)
        end = self.emit_expr(node.end)
        return f"my_sum({inner}, {node.var}, {start}, {end})"

    def _var(self, v: VarNode) -> list[str]:
        """How your target language declares a variable. Return a list of lines."""
        return [f"var {v.name} : {v.vartype};"]

    def generate(self, nodes: list) -> str:
        """Walk the AST and build the full output string."""
        buckets = self.collect(nodes)  # groups nodes by type
        lines = []

        for p in buckets.get("ParamNode", []):
            lines.append(f"const {p.name} = {self.lit(p.value)};")

        for v in buckets.get("VarNode", []):
            lines.extend(self._var(v))

        for o in buckets.get("ObjectiveNode", []):
            lines.append(f"objective: {self.emit_expr(o.expr)};")

        for st in buckets.get("SubjectToNode", []):
            for c in st.constraints:
                lines.append(
                    f"constraint {c.label}: "
                    f"{self.emit_expr(c.lhs)} {c.op} {self.emit_expr(c.rhs)};"
                )

        return "\n".join(lines)
```

The key helpers inherited from `BaseGen`:

- `self.emit_expr(node)` — recursively turns an expression AST node into a string. Calls `self._sum()` when it hits a `SumNode`, so your override controls summation syntax.
- `self.lit(value)` — turns a Python literal (int, float, list) into a string.
- `self.collect(nodes)` — buckets the AST nodes by type name (`"ParamNode"`, `"VarNode"`, etc.) so you can emit them in whatever order your target language needs.

### Step 2: Register it (one line)

In `optl/backends/__init__.py`, add:

```python
from optl.backends.mybackend_gen import MyBackendGen

# add to the BACKENDS dict:
BACKENDS["MYBACKEND"] = MyBackendGen
```

### Step 3: Use it

```python
compile_optl(source, "MYBACKEND")
```

Or in OPTL directly: `SOLVE WITH MYBACKEND`

No other files need to change.

## Model Comparison

OPTL can diff two models at the AST level (not string level):

```python
from optl import compare_models

diff = compare_models(source_a, source_b)

print(diff.constraints_added)    # {'new_budget_limit'}
print(diff.params_changed)       # {'capacity': (10, 15)}
print(diff.sense_changed)        # True if MAXIMIZE ↔ MINIMIZE
```

## Natural Language Frontend

With an `ANTHROPIC_API_KEY` set, you can generate OPTL from plain English:

```python
from optl.nl.llm_frontend import nl_to_optl

optl_source = nl_to_optl("I have 5 items with values and weights, maximize value under a weight limit of 40")
```

The frontend sends the description to Claude, parses the response, and retries with the parse error if it fails (up to 2 self-correction attempts).

## Running Tests

```bash
pytest -v tests/
```

## Project Structure

```
optl/
├── lexer.py              # Tokenizer (reads OPTL text, produces tokens)
├── ast_nodes.py          # Frozen dataclasses for every AST node
├── parser.py             # Recursive descent parser (tokens → AST)
├── compare.py            # Set-theoretic model comparison
├── backends/
│   ├── base.py           # BaseGen — shared expression emitter
│   ├── pulp_gen.py       # PuLP backend
│   ├── cplex_gen.py      # CPLEX/docplex backend
│   ├── hexaly_gen.py     # Hexaly backend
│   ├── latex_gen.py      # LaTeX backend
│   ├── cpp_gen.py        # C++ / OR-Tools backend
│   ├── heuristic_gen.py  # Simulated annealing heuristic backend
│   └── dp_gen.py         # Dynamic programming backend
└── nl/
    ├── llm_frontend.py   # NL → OPTL via Anthropic API
    └── system_prompt.txt  # Prompt for the LLM
```

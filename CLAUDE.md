# CLAUDE.md — OPTL Optimization Language Scaffold

> This file is the authoritative guide for Claude Code when scaffolding,
> extending, or debugging the OPTL project. Read it fully before making
> any changes to the codebase.

---

## Project Overview

OPTL (Optimization Problem Language) is a domain-specific language and
multi-backend compiler that converts:

```
Natural Language (via LLM) → OPTL source → Python (PuLP | CPLEX | Hexaly)
```

OPTL is an algebraic modeling language in the tradition of AMPL/GAMS, but
designed to be:
- Simple enough to generate from an LLM in one shot
- Structured enough to be human-verifiable before solver execution
- Extensible without overhauling the compiler (Open/Closed Principle)

---

## Repository Structure

Scaffold exactly this layout. Do not deviate from it.

```
optl/
├── CLAUDE.md                    # this file
├── README.md
├── pyproject.toml               # build config (use hatchling)
├── requirements.txt
│
├── optl/                        # core library (importable as `import optl`)
│   ├── __init__.py              # exports: compile_optl, tokenize, Parser, compare_models
│   ├── lexer.py                 # Phase 1 — Lexer / tokenizer
│   ├── ast_nodes.py             # AST node dataclasses (single source of truth)
│   ├── parser.py                # Phase 2 — Recursive descent parser
│   ├── compare.py               # Set-theoretic model comparison
│   │
│   ├── backends/
│   │   ├── __init__.py          # exports: BACKENDS dict, BaseGen
│   │   ├── base.py              # BaseGen — shared expr emitter, lit(), collect()
│   │   ├── pulp_gen.py          # PuLP backend
│   │   ├── cplex_gen.py         # docplex (CPLEX) backend
│   │   └── hexaly_gen.py        # Hexaly backend
│   │
│   └── nl/
│       ├── __init__.py
│       └── llm_frontend.py      # NL → OPTL via Anthropic API
│
├── tests/
│   ├── conftest.py
│   ├── test_lexer.py
│   ├── test_parser.py
│   ├── test_backends.py
│   ├── test_compare.py          # set-theoretic diff tests
│   ├── test_nl_frontend.py      # mocked LLM tests
│   └── fixtures/
│       ├── knapsack.optl
│       ├── production.optl
│       ├── transportation.optl
│       └── diet.optl
│
├── examples/
│   ├── knapsack.py
│   ├── production_lp.py
│   └── nl_to_solver.py          # end-to-end NL → Python demo
│
└── web/                         # optional React frontend (Vite)
    ├── package.json
    └── src/
        ├── App.tsx
        ├── compiler/            # JS port of lexer + parser + backends
        └── components/
            ├── NLInput.tsx
            ├── OptlEditor.tsx
            ├── PythonOutput.tsx
            └── ModelDiff.tsx    # set-theory comparison view
```

---

## OPTL Grammar (canonical reference)

```
program     ::= statement*

statement   ::= problem_stmt
              | param_stmt
              | var_stmt
              | objective_stmt
              | subject_to_stmt
              | solve_stmt

problem_stmt    ::= "PROBLEM" IDENT
param_stmt      ::= "PARAM" IDENT "=" literal
var_stmt        ::= "VAR" IDENT ("[" expr "]")? vartype bound*
vartype         ::= "BINARY" | "INTEGER" | "CONTINUOUS"
bound           ::= (">=" | "<=") primary
objective_stmt  ::= ("MAXIMIZE" | "MINIMIZE") expr
subject_to_stmt ::= "SUBJECT" "TO" constraint*
constraint      ::= (IDENT ":")? expr RELOP expr
solve_stmt      ::= "SOLVE" "WITH" IDENT

expr        ::= term (("+"|"-") term)*
term        ::= factor (("*"|"/") factor)*
factor      ::= primary ("[" expr "]")*
primary     ::= NUMBER | STRING | IDENT | sum_expr | "(" expr ")"
sum_expr    ::= "SUM" "(" expr "FOR" IDENT "IN" expr ".." expr ")"

literal     ::= NUMBER | STRING | "[" (literal ("," literal)*)? "]"
RELOP       ::= "<=" | ">=" | "=="
```

**Grammar extension rule:** when adding new constructs, add them as new
`statement` or `primary` alternatives ONLY. Never modify existing rules.

---

## AST Nodes (`optl/ast_nodes.py`)

All nodes are frozen dataclasses. **Never add mutable state.**

```python
# Expression nodes
@dataclass(frozen=True) class NumberNode:  value: int | float
@dataclass(frozen=True) class StringNode:  value: str
@dataclass(frozen=True) class IdentNode:   name: str
@dataclass(frozen=True) class IndexNode:   name: str; index: Any
@dataclass(frozen=True) class BinOpNode:   left: Any; op: str; right: Any
@dataclass(frozen=True) class SumNode:     expr: Any; var: str; start: Any; end: Any

# Statement nodes
@dataclass(frozen=True) class ProblemNode:    name: str
@dataclass(frozen=True) class ParamNode:      name: str; value: Any
@dataclass(frozen=True) class VarNode:        name: str; size: Any; vartype: str; lb: Any; ub: Any
@dataclass(frozen=True) class ObjectiveNode:  sense: str; expr: Any
@dataclass(frozen=True) class ConstraintNode: label: str | None; lhs: Any; op: str; rhs: Any
@dataclass(frozen=True) class SubjectToNode:  constraints: tuple[ConstraintNode, ...]
@dataclass(frozen=True) class SolveNode:      solver: str
```

### Adding a new AST node (checklist)

Follow this order. Do not skip steps.

- [ ] Add frozen dataclass to `ast_nodes.py`
- [ ] Export it from `optl/__init__.py`
- [ ] Add `parse_<node>()` method to `parser.py`
- [ ] Wire into `Parser.parse_statement()` or `Parser.parse_primary()` with a new `elif`
- [ ] Add `isinstance(node, NewNode)` branch to `BaseGen.emit()` in `base.py`
- [ ] Override or extend in each backend only if backend-specific output differs
- [ ] Add at least one `.optl` fixture and corresponding test in `test_parser.py`

---

## Lexer (`optl/lexer.py`)

### Token types (in match priority order)

```
COMMENT   #[^\n]*
STRING    "[^"]*"
NUMBER    \d+(\.\d+)?
RANGE     \.\.            ← must precede OP to avoid matching two dots
OP        >=|<=|==|!=|>|<|\+|-|\*|/
ASSIGN    =
COLON     :
COMMA     ,
LBRACKET  \[
RBRACKET  \]
LPAREN    \(
RPAREN    \)
IDENT     [A-Za-z_][A-Za-z0-9_]*
SKIP      [ \t\n\r]+
```

Keywords are detected post-match: if `IDENT.upper() in KEYWORDS`, emit as
keyword token. **Do not add keyword-specific regex rules.**

### Adding a new keyword

1. Add the string (uppercase) to the `KEYWORDS` frozenset in `lexer.py`.
2. That is all. The lexer needs no other changes.

### Adding a new token type

Only do this for punctuation or operators with no ambiguity (e.g. `@`, `|`).
Insert the new rule **before** `IDENT` in `TOKEN_RULES`. Update the test in
`test_lexer.py` with a round-trip tokenize/detokenize test.

---

## Parser (`optl/parser.py`)

Recursive descent. Each grammar rule is one method. Rules:

- `parse()` — top-level dispatcher
- `parse_statement()` — branches on peek type
- `parse_<construct>()` — one method per statement type
- `parse_expr()` → `parse_term()` → `parse_factor()` → `parse_primary()`

**Do not combine expression levels.** Operator precedence lives in the
call chain structure, not in any table or data structure.

The `eat(type)` helper asserts the current token type, advances, and returns
the token. It raises `SyntaxError` with line info on mismatch.

---

## Backends (`optl/backends/`)

### BaseGen (`base.py`)

Provides:
- `emit_expr(node) -> str` — walks expression AST, returns Python string
- `lit(value) -> str` — converts parsed data literals to Python literals
- `collect(nodes) -> dict` — buckets AST nodes by type for ordered emission
- `emit(node) -> str` — **override in subclasses for statement nodes**

### Backend contract

Every backend subclasses `BaseGen` and implements:

```python
class MyBackend(BaseGen):
    def generate(self, nodes: list) -> str: ...   # entry point
    def _var(self, v: VarNode) -> list[str]: ...  # variable declaration lines
    def _sum(self, node: SumNode) -> str: ...     # solver-specific sum wrapper
```

### Registering a new backend

In `optl/backends/__init__.py`:

```python
from .my_backend import MyBackend
BACKENDS["MYBACKEND"] = MyBackend
```

That is the only file that needs to change to register a new backend.
The parser, lexer, and other backends are untouched.

---

## Set-Theoretic Model Comparison (`optl/compare.py`)

This module compares two parsed OPTL ASTs and returns a structured diff.
Comparison is performed at the **AST level**, not string level.

### ModelSnapshot dataclass

```python
@dataclass
class ModelSnapshot:
    name:        str
    params:      dict[str, Any]          # name → value
    variables:   dict[str, VarNode]      # name → VarNode
    constraints: dict[str, ConstraintNode] # label → ConstraintNode
    objective:   ObjectiveNode | None
    solver:      str | None
```

### Comparison result

```python
@dataclass
class ModelDiff:
    # Variables
    vars_added:    set[str]   # in B, not in A
    vars_removed:  set[str]   # in A, not in B
    vars_shared:   set[str]   # intersection

    # Constraints
    constraints_added:   set[str]
    constraints_removed: set[str]
    constraints_shared:  set[str]
    constraints_changed: dict[str, tuple[ConstraintNode, ConstraintNode]]

    # Params
    params_changed: dict[str, tuple[Any, Any]]   # name → (old, new)
    params_added:   dict[str, Any]
    params_removed: dict[str, Any]

    # Objective
    objective_changed: bool
    sense_changed:     bool
```

### Usage

```python
from optl.compare import snapshot, diff_models

snap_a = snapshot(parse("model_a.optl"))
snap_b = snapshot(parse("model_b.optl"))
d = diff_models(snap_a, snap_b)

print(d.constraints_added)    # {'new_budget_limit'}
print(d.params_changed)       # {'capacity': (10, 15)}
```

### Constraint structural equality

Two `ConstraintNode` objects are structurally equal if their `lhs`, `op`,
and `rhs` AST subtrees are equal (frozen dataclasses, so `==` works).
Label changes alone do not count as a structural change.

---

## NL Frontend (`optl/nl/llm_frontend.py`)

### Interface

```python
def nl_to_optl(
    description: str,
    model: str = "claude-sonnet-4-20250514",
    max_retries: int = 2,
) -> str:
    """Convert natural language to OPTL source string.
    
    Raises OPTLGenerationError if the model output fails to parse
    after max_retries self-correction attempts.
    """
```

### Self-correction loop

```
1. Send NL + SYSTEM_PROMPT → Claude API
2. Attempt parse(response)
3. If SyntaxError:
     Send error + original response back: "Fix this OPTL parse error: ..."
     Retry up to max_retries times
4. If still failing: raise OPTLGenerationError
```

### System prompt location

The system prompt lives in `optl/nl/system_prompt.txt` (not hardcoded in
Python). Load it with `importlib.resources`. This makes prompt iteration
easy without touching Python code.

### Environment variable

```
ANTHROPIC_API_KEY   # required, never hardcode
```

---

## Testing

Use `pytest`. Run with `pytest -v tests/`.

### Fixture format

Each `.optl` file in `tests/fixtures/` has a corresponding `_expected_pulp.py`
and `_expected_cplex.py` file. Backend tests assert exact string equality
after stripping trailing whitespace per line.

### Lexer tests

Round-trip test: `tokenize(src)` should produce a token sequence that,
when re-joined, produces equivalent OPTL.

### Parser tests

Test each grammar construct in isolation. Prefer constructing expected AST
nodes directly rather than comparing string output.

### Comparison tests

```python
def test_add_constraint():
    a = parse("PROBLEM p\nPARAM n=3\nVAR x[n] BINARY\nMAXIMIZE SUM(x[i] FOR i IN 0..n)\nSUBJECT TO\n  c1: x[0] <= 1\nSOLVE WITH PULP")
    b = parse("PROBLEM p\nPARAM n=3\nVAR x[n] BINARY\nMAXIMIZE SUM(x[i] FOR i IN 0..n)\nSUBJECT TO\n  c1: x[0] <= 1\n  c2: x[1] <= 1\nSOLVE WITH PULP")
    d = diff_models(snapshot(a), snapshot(b))
    assert d.constraints_added == {"c2"}
    assert d.constraints_removed == set()
```

---

## Planned Extensions (implement in this order)

### Phase 1 — Core stabilization (do first)
- [ ] `FORALL i IN 0..n: expr` — generates a constraint per index iteration
- [ ] Multi-dimensional params `PARAM cost[n][m] = [[...]]`
- [ ] `SET products = ["A","B","C"]` — named index sets (string iteration)

### Phase 2 — Comparison & analysis
- [ ] `compare.py` full implementation
- [ ] `ModelDiff.to_markdown()` — human-readable diff report
- [ ] `ModelDiff.to_latex()` — for academic/report use

### Phase 3 — NL robustness
- [ ] Self-correction retry loop in `llm_frontend.py`
- [ ] Multi-turn refinement: "change capacity to 150" re-prompts with current OPTL as context
- [ ] Ambiguity detection: flag constraints the LLM was uncertain about

### Phase 4 — New backends
- [ ] Gurobi (`gurobipy`) — almost identical to CPLEX
- [ ] OR-Tools (`ortools.sat.python`) — for CP-SAT problems
- [ ] SciPy (`scipy.optimize.linprog`) — for pure LP fallback

### Phase 5 — Execution layer
- [ ] Sandboxed runner: compile OPTL → execute Python → return solution JSON
- [ ] Solution overlay on OPTL: annotate each variable with its optimal value

---

## Coding Conventions

- Python 3.11+. Use `match` statements where they clarify parser dispatch.
- All AST nodes are **frozen dataclasses**. No exceptions.
- Backend `generate()` methods return `str`, never print directly.
- No global mutable state anywhere in the compiler pipeline.
- Type hints on all public functions. Run `mypy optl/` clean before committing.
- Docstrings on all public classes and functions (Google style).
- Line length: 100 chars.

---

## What NOT to do

- **Do not** modify existing `parse_*` methods when adding new constructs.
  Only add new methods and new `elif` branches in the dispatcher.
- **Do not** put solver-specific logic in `BaseGen`. It belongs in the
  backend subclass.
- **Do not** hardcode API keys anywhere. Use `os.environ["ANTHROPIC_API_KEY"]`.
- **Do not** compare OPTL models as strings. Always compare at AST level.
- **Do not** add mutable state to AST nodes. If you need annotations
  (e.g. solution values), use a separate `SolutionOverlay` dataclass.

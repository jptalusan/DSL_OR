"""Phase 2 — Recursive descent parser for the OPTL language."""

from __future__ import annotations

from typing import Any

from optl.lexer import Token, tokenize
from optl.ast_nodes import (
    NumberNode, StringNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, ConstraintNode,
    SubjectToNode, SolveNode,
)


class Parser:
    """Recursive descent parser that produces an OPTL AST."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    # ── Helpers ────────────────────────────────────────────────────────────

    def peek(self) -> Token | None:
        """Return the current token without consuming it."""
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def peek_type(self) -> str | None:
        """Return the type of the current token, or None at EOF."""
        tok = self.peek()
        return tok.type if tok else None

    def eat(self, expected_type: str) -> Token:
        """Consume and return the current token, asserting its type."""
        tok = self.peek()
        if tok is None:
            raise SyntaxError(f"Unexpected end of input, expected {expected_type}")
        if tok.type != expected_type:
            raise SyntaxError(
                f"Line {tok.line}, col {tok.col}: "
                f"expected {expected_type}, got {tok.type} ({tok.value!r})"
            )
        self.pos += 1
        return tok

    def at_end(self) -> bool:
        """Return True when all tokens have been consumed."""
        return self.pos >= len(self.tokens)

    # ── Top-level ──────────────────────────────────────────────────────────

    def parse(self) -> list[Any]:
        """Parse the full program and return a list of statement AST nodes."""
        nodes: list[Any] = []
        while not self.at_end():
            nodes.append(self.parse_statement())
        return nodes

    def parse_statement(self) -> Any:
        """Dispatch to the appropriate statement parser based on the next token."""
        tt = self.peek_type()
        if tt == "PROBLEM":
            return self.parse_problem()
        elif tt == "PARAM":
            return self.parse_param()
        elif tt == "VAR":
            return self.parse_var()
        elif tt in ("MAXIMIZE", "MINIMIZE"):
            return self.parse_objective()
        elif tt == "SUBJECT":
            return self.parse_subject_to()
        elif tt == "SOLVE":
            return self.parse_solve()
        else:
            tok = self.peek()
            raise SyntaxError(
                f"Line {tok.line}, col {tok.col}: "  # type: ignore[union-attr]
                f"unexpected token {tok.type} ({tok.value!r})"  # type: ignore[union-attr]
            )

    # ── Statement parsers ──────────────────────────────────────────────────

    def parse_problem(self) -> ProblemNode:
        """Parse ``PROBLEM name``."""
        self.eat("PROBLEM")
        name = self.eat("IDENT").value
        return ProblemNode(name=name)

    def parse_param(self) -> ParamNode:
        """Parse ``PARAM name = literal``."""
        self.eat("PARAM")
        name = self.eat("IDENT").value
        self.eat("ASSIGN")
        value = self.parse_literal()
        return ParamNode(name=name, value=value)

    def parse_var(self) -> VarNode:
        """Parse ``VAR name([size]) TYPE [bounds]``."""
        self.eat("VAR")
        name = self.eat("IDENT").value

        # Optional size
        size: Any = None
        if self.peek_type() == "LBRACKET":
            self.eat("LBRACKET")
            size = self.parse_expr()
            self.eat("RBRACKET")

        # Variable type
        vartype = "CONTINUOUS"
        if self.peek_type() in ("BINARY", "INTEGER", "CONTINUOUS"):
            vartype = self.eat(self.peek_type()).value  # type: ignore[arg-type]

        # Optional bounds
        lb: Any = None
        ub: Any = None
        while self.peek_type() == "OP" and self.peek() is not None and self.peek().value in (">=", "<="):  # type: ignore[union-attr]
            tok = self.eat("OP")
            bound_val = self.parse_primary()
            if tok.value == ">=":
                lb = bound_val
            else:
                ub = bound_val

        return VarNode(name=name, size=size, vartype=vartype, lb=lb, ub=ub)

    def parse_objective(self) -> ObjectiveNode:
        """Parse ``MAXIMIZE expr`` or ``MINIMIZE expr``."""
        tok = self.eat(self.peek_type())  # type: ignore[arg-type]
        sense = tok.value
        expr = self.parse_expr()
        return ObjectiveNode(sense=sense, expr=expr)

    def parse_subject_to(self) -> SubjectToNode:
        """Parse ``SUBJECT TO`` followed by one or more constraints."""
        self.eat("SUBJECT")
        self.eat("TO")
        constraints: list[ConstraintNode] = []
        while not self.at_end() and self.peek_type() not in ("SOLVE", "PROBLEM", "MAXIMIZE", "MINIMIZE"):
            constraints.append(self.parse_constraint())
        return SubjectToNode(constraints=tuple(constraints))

    def parse_constraint(self) -> ConstraintNode:
        """Parse ``[label:] lhs RELOP rhs``."""
        label: str | None = None

        # Look ahead for label: pattern (IDENT followed by COLON)
        if (self.peek_type() == "IDENT"
                and self.pos + 1 < len(self.tokens)
                and self.tokens[self.pos + 1].type == "COLON"):
            label = self.eat("IDENT").value
            self.eat("COLON")

        lhs = self.parse_expr()
        op_tok = self.eat("OP")
        if op_tok.value not in ("<=", ">=", "=="):
            raise SyntaxError(
                f"Line {op_tok.line}, col {op_tok.col}: "
                f"invalid constraint operator {op_tok.value!r}"
            )
        rhs = self.parse_expr()
        return ConstraintNode(label=label, lhs=lhs, op=op_tok.value, rhs=rhs)

    def parse_solve(self) -> SolveNode:
        """Parse ``SOLVE WITH solver``."""
        self.eat("SOLVE")
        self.eat("WITH")
        solver = self.eat("IDENT").value
        return SolveNode(solver=solver)

    # ── Literal parser (for PARAM values) ──────────────────────────────────

    def parse_literal(self) -> Any:
        """Parse a literal value: number, string, or list."""
        tt = self.peek_type()
        if tt == "NUMBER":
            tok = self.eat("NUMBER")
            return float(tok.value) if "." in tok.value else int(tok.value)
        elif tt == "STRING":
            tok = self.eat("STRING")
            return tok.value[1:-1]  # strip quotes
        elif tt == "LBRACKET":
            return self.parse_list_literal()
        else:
            tok = self.peek()
            raise SyntaxError(
                f"Line {tok.line}, col {tok.col}: "  # type: ignore[union-attr]
                f"expected literal, got {tok.type}"  # type: ignore[union-attr]
            )

    def parse_list_literal(self) -> list[Any]:
        """Parse ``[literal, literal, ...]``."""
        self.eat("LBRACKET")
        items: list[Any] = []
        if self.peek_type() != "RBRACKET":
            items.append(self.parse_literal())
            while self.peek_type() == "COMMA":
                self.eat("COMMA")
                items.append(self.parse_literal())
        self.eat("RBRACKET")
        return items

    # ── Expression parsers (precedence climbing) ───────────────────────────

    def parse_expr(self) -> Any:
        """Parse ``term (('+' | '-') term)*``."""
        node = self.parse_term()
        while (self.peek_type() == "OP"
               and self.peek() is not None
               and self.peek().value in ("+", "-")):  # type: ignore[union-attr]
            op = self.eat("OP").value
            right = self.parse_term()
            node = BinOpNode(left=node, op=op, right=right)
        return node

    def parse_term(self) -> Any:
        """Parse ``factor (('*' | '/') factor)*``."""
        node = self.parse_factor()
        while (self.peek_type() == "OP"
               and self.peek() is not None
               and self.peek().value in ("*", "/")):  # type: ignore[union-attr]
            op = self.eat("OP").value
            right = self.parse_factor()
            node = BinOpNode(left=node, op=op, right=right)
        return node

    def parse_factor(self) -> Any:
        """Parse ``primary ('[' expr ']')*``."""
        node = self.parse_primary()
        while self.peek_type() == "LBRACKET":
            self.eat("LBRACKET")
            index = self.parse_expr()
            self.eat("RBRACKET")
            if isinstance(node, IdentNode):
                node = IndexNode(name=node.name, index=index)
            else:
                raise SyntaxError("Only identifiers can be indexed")
        return node

    def parse_primary(self) -> Any:
        """Parse a primary expression: number, string, ident, SUM, or '(' expr ')'."""
        tt = self.peek_type()

        if tt == "NUMBER":
            tok = self.eat("NUMBER")
            val = float(tok.value) if "." in tok.value else int(tok.value)
            return NumberNode(value=val)

        elif tt == "STRING":
            tok = self.eat("STRING")
            return StringNode(value=tok.value[1:-1])

        elif tt == "IDENT":
            tok = self.eat("IDENT")
            return IdentNode(name=tok.value)

        elif tt == "SUM":
            return self.parse_sum()

        elif tt == "LPAREN":
            self.eat("LPAREN")
            node = self.parse_expr()
            self.eat("RPAREN")
            return node

        else:
            tok = self.peek()
            raise SyntaxError(
                f"Line {tok.line}, col {tok.col}: "  # type: ignore[union-attr]
                f"unexpected {tok.type} ({tok.value!r}) in expression"  # type: ignore[union-attr]
            )

    def parse_sum(self) -> SumNode:
        """Parse ``SUM(expr FOR var IN start..end)``."""
        self.eat("SUM")
        self.eat("LPAREN")
        expr = self.parse_expr()
        self.eat("FOR")
        var = self.eat("IDENT").value
        self.eat("IN")
        start = self.parse_primary()
        self.eat("RANGE")
        end = self.parse_primary()
        self.eat("RPAREN")
        return SumNode(expr=expr, var=var, start=start, end=end)


def parse(source: str) -> list[Any]:
    """Convenience function: tokenize + parse an OPTL source string."""
    tokens = tokenize(source)
    return Parser(tokens).parse()

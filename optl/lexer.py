"""Phase 1 — Lexer / tokenizer for the OPTL language."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator


KEYWORDS: frozenset[str] = frozenset({
    "PROBLEM", "PARAM", "VAR", "BINARY", "INTEGER", "CONTINUOUS",
    "MAXIMIZE", "MINIMIZE", "SUBJECT", "TO", "SOLVE", "WITH",
    "SUM", "FOR", "IN",
})

TOKEN_RULES: list[tuple[str, str]] = [
    ("COMMENT",  r"#[^\n]*"),
    ("STRING",   r'"[^"]*"'),
    ("NUMBER",   r"\d+(\.\d+)?"),
    ("RANGE",    r"\.\."),
    ("OP",       r">=|<=|==|!=|>|<|\+|-|\*|/"),
    ("ASSIGN",   r"="),
    ("COLON",    r":"),
    ("COMMA",    r","),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("LPAREN",   r"\("),
    ("RPAREN",   r"\)"),
    ("IDENT",    r"[A-Za-z_][A-Za-z0-9_]*"),
    ("SKIP",     r"[ \t\n\r]+"),
]

_MASTER_PATTERN = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_RULES)
)


@dataclass(frozen=True)
class Token:
    """A single lexical token."""
    type: str
    value: str
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Tokenize an OPTL source string into a list of Tokens.

    Comments and whitespace are discarded. Keywords are detected
    by checking identifiers against the KEYWORDS set.
    """
    tokens: list[Token] = []
    line = 1
    line_start = 0

    for mo in _MASTER_PATTERN.finditer(source):
        kind = mo.lastgroup
        assert kind is not None
        value = mo.group()
        col = mo.start() - line_start + 1

        # Track newlines inside the match for line counting
        newlines = value.count("\n")
        if newlines:
            line += newlines
            line_start = value.rfind("\n") + mo.start() + 1

        if kind == "SKIP" or kind == "COMMENT":
            continue

        # Keywords are identifiers whose uppercase form is in KEYWORDS
        if kind == "IDENT" and value.upper() in KEYWORDS:
            kind = value.upper()
            value = value.upper()

        tokens.append(Token(type=kind, value=value, line=line, col=col))

    return tokens

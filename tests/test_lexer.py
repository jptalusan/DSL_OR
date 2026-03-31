"""Tests for the OPTL lexer."""

from optl.lexer import tokenize, Token


def test_keywords_detected():
    tokens = tokenize("PROBLEM PARAM VAR BINARY INTEGER CONTINUOUS")
    types = [t.type for t in tokens]
    assert types == ["PROBLEM", "PARAM", "VAR", "BINARY", "INTEGER", "CONTINUOUS"]


def test_case_insensitive_keywords():
    tokens = tokenize("problem param var")
    types = [t.type for t in tokens]
    assert types == ["PROBLEM", "PARAM", "VAR"]


def test_identifiers():
    tokens = tokenize("myVar x_1 total")
    assert all(t.type == "IDENT" for t in tokens)
    assert [t.value for t in tokens] == ["myVar", "x_1", "total"]


def test_numbers():
    tokens = tokenize("42 3.14")
    assert tokens[0] == Token(type="NUMBER", value="42", line=1, col=1)
    assert tokens[1] == Token(type="NUMBER", value="3.14", line=1, col=4)


def test_strings():
    tokens = tokenize('"hello" "world"')
    assert tokens[0].type == "STRING"
    assert tokens[0].value == '"hello"'


def test_operators():
    tokens = tokenize(">= <= == != + - * /")
    values = [t.value for t in tokens]
    assert values == [">=", "<=", "==", "!=", "+", "-", "*", "/"]


def test_range_token():
    tokens = tokenize("0..10")
    assert tokens[0].type == "NUMBER"
    assert tokens[1].type == "RANGE"
    assert tokens[2].type == "NUMBER"


def test_punctuation():
    tokens = tokenize("[ ] ( ) : , =")
    types = [t.type for t in tokens]
    assert types == ["LBRACKET", "RBRACKET", "LPAREN", "RPAREN", "COLON", "COMMA", "ASSIGN"]


def test_comments_stripped():
    tokens = tokenize("PROBLEM test # this is a comment\nPARAM n = 5")
    types = [t.type for t in tokens]
    assert "COMMENT" not in types
    assert types == ["PROBLEM", "IDENT", "PARAM", "IDENT", "ASSIGN", "NUMBER"]


def test_line_tracking():
    tokens = tokenize("PROBLEM test\nPARAM n = 5")
    assert tokens[0].line == 1
    assert tokens[2].line == 2  # PARAM on line 2


def test_round_trip_knapsack(knapsack_source: str):
    """Tokenize a real fixture — should not raise."""
    tokens = tokenize(knapsack_source)
    assert len(tokens) > 0
    # All keywords should be recognized
    keyword_tokens = [t for t in tokens if t.type not in (
        "IDENT", "NUMBER", "STRING", "OP", "ASSIGN", "COLON", "COMMA",
        "LBRACKET", "RBRACKET", "LPAREN", "RPAREN", "RANGE",
    )]
    for t in keyword_tokens:
        assert t.type == t.value  # keyword tokens have type == value


def test_full_fixture_set(fixtures_dir):
    """All fixtures should tokenize without errors."""
    for f in fixtures_dir.glob("*.optl"):
        tokens = tokenize(f.read_text())
        assert len(tokens) > 0, f"{f.name} produced no tokens"

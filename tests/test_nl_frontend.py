"""Tests for the NL → OPTL frontend (mocked LLM calls)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from optl.nl.llm_frontend import nl_to_optl, OPTLGenerationError


VALID_OPTL = """\
PROBLEM knapsack
PARAM n = 3
VAR x[n] BINARY
MAXIMIZE SUM(x[i] FOR i IN 0..n)
SUBJECT TO
  c1: x[0] + x[1] <= 2
SOLVE WITH PULP"""

INVALID_OPTL = "THIS IS NOT VALID OPTL CODE"


def _mock_response(text: str) -> MagicMock:
    """Create a mock Anthropic API response."""
    response = MagicMock()
    content_block = MagicMock()
    content_block.text = text
    response.content = [content_block]
    return response


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
@patch("optl.nl.llm_frontend.anthropic.Anthropic")
def test_successful_generation(mock_anthropic_cls: MagicMock):
    client = MagicMock()
    mock_anthropic_cls.return_value = client
    client.messages.create.return_value = _mock_response(VALID_OPTL)

    result = nl_to_optl("Solve a knapsack problem")
    assert "PROBLEM" in result
    assert "knapsack" in result
    client.messages.create.assert_called_once()


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
@patch("optl.nl.llm_frontend.anthropic.Anthropic")
def test_self_correction(mock_anthropic_cls: MagicMock):
    client = MagicMock()
    mock_anthropic_cls.return_value = client
    # First call returns invalid, second returns valid
    client.messages.create.side_effect = [
        _mock_response(INVALID_OPTL),
        _mock_response(VALID_OPTL),
    ]

    result = nl_to_optl("Solve a knapsack problem", max_retries=2)
    assert "PROBLEM" in result
    assert client.messages.create.call_count == 2


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
@patch("optl.nl.llm_frontend.anthropic.Anthropic")
def test_exhausted_retries(mock_anthropic_cls: MagicMock):
    client = MagicMock()
    mock_anthropic_cls.return_value = client
    client.messages.create.return_value = _mock_response(INVALID_OPTL)

    with pytest.raises(OPTLGenerationError, match="Failed to generate"):
        nl_to_optl("Bad input", max_retries=1)
    # 1 initial + 1 retry = 2 calls
    assert client.messages.create.call_count == 2

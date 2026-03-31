"""NL → OPTL via Anthropic API with self-correction retry loop."""

from __future__ import annotations

import importlib.resources
import os
from typing import Any

import anthropic

from optl.parser import parse


class OPTLGenerationError(Exception):
    """Raised when the LLM fails to produce valid OPTL after retries."""


def _load_system_prompt() -> str:
    """Load the system prompt from the bundled text file."""
    ref = importlib.resources.files("optl.nl").joinpath("system_prompt.txt")
    return ref.read_text(encoding="utf-8")


def nl_to_optl(
    description: str,
    model: str = "claude-sonnet-4-20250514",
    max_retries: int = 2,
) -> str:
    """Convert a natural language problem description to OPTL source.

    Uses the Anthropic API to generate OPTL, then validates by parsing.
    On parse failure, sends the error back for self-correction up to
    ``max_retries`` times.

    Args:
        description: Natural language optimization problem description.
        model: Anthropic model to use.
        max_retries: Number of self-correction attempts on parse failure.

    Returns:
        Valid OPTL source string.

    Raises:
        OPTLGenerationError: If the model output fails to parse after retries.
    """
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    system_prompt = _load_system_prompt()

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": description},
    ]

    for attempt in range(1 + max_retries):
        response = client.messages.create(
            model=model,
            max_tokens=2048,
            system=system_prompt,
            messages=messages,
        )
        optl_source = response.content[0].text.strip()

        try:
            parse(optl_source)
            return optl_source
        except SyntaxError as e:
            if attempt < max_retries:
                messages.append({"role": "assistant", "content": optl_source})
                messages.append({
                    "role": "user",
                    "content": f"Fix this OPTL parse error: {e}\n\nOriginal output:\n{optl_source}",
                })
            else:
                raise OPTLGenerationError(
                    f"Failed to generate valid OPTL after {1 + max_retries} attempts. "
                    f"Last error: {e}"
                ) from e

    # Should not reach here, but satisfy type checker
    raise OPTLGenerationError("Unexpected state in retry loop")

"""Shared test configuration and fixtures for OPTL tests."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to the test fixtures directory."""
    return FIXTURES_DIR


@pytest.fixture
def knapsack_source() -> str:
    """Return the knapsack fixture source."""
    return (FIXTURES_DIR / "knapsack.optl").read_text()


@pytest.fixture
def production_source() -> str:
    """Return the production fixture source."""
    return (FIXTURES_DIR / "production.optl").read_text()


@pytest.fixture
def transportation_source() -> str:
    """Return the transportation fixture source."""
    return (FIXTURES_DIR / "transportation.optl").read_text()


@pytest.fixture
def diet_source() -> str:
    """Return the diet fixture source."""
    return (FIXTURES_DIR / "diet.optl").read_text()

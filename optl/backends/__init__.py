"""Backend registry for the OPTL compiler."""

from optl.backends.base import BaseGen
from optl.backends.pulp_gen import PuLPGen
from optl.backends.cplex_gen import CPLEXGen
from optl.backends.hexaly_gen import HexalyGen
from optl.backends.latex_gen import LaTeXGen
from optl.backends.cpp_gen import CppGen
from optl.backends.heuristic_gen import HeuristicGen
from optl.backends.dp_gen import DPGen

BACKENDS: dict[str, type[BaseGen]] = {
    "PULP": PuLPGen,
    "CPLEX": CPLEXGen,
    "HEXALY": HexalyGen,
    "LATEX": LaTeXGen,
    "CPP": CppGen,
    "HEURISTIC": HeuristicGen,
    "DP": DPGen,
}

__all__ = ["BACKENDS", "BaseGen"]

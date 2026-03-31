"""OPTL — Optimization Problem Language compiler."""

from optl.lexer import tokenize
from optl.parser import Parser, parse
from optl.compare import snapshot, diff_models, ModelSnapshot, ModelDiff
from optl.verify import verify, VerifyResult, VerifyError, ModelContext, RULES
from optl.backends import BACKENDS, BaseGen
from optl.ast_nodes import (
    NumberNode, StringNode, IdentNode, IndexNode, BinOpNode, SumNode,
    ProblemNode, ParamNode, VarNode, ObjectiveNode, ConstraintNode,
    SubjectToNode, SolveNode,
)


class OPTLVerificationError(Exception):
    """Raised when OPTL verification finds errors."""

    def __init__(self, result: VerifyResult) -> None:
        self.result = result
        super().__init__(str(result))


def compile_optl(source: str, backend: str | None = None, skip_verify: bool = False) -> str:
    """Compile OPTL source to Python code for the specified backend.

    If no backend is given, uses the SOLVE WITH directive from the source.
    Runs semantic verification before code generation unless skip_verify=True.

    Raises:
        OPTLVerificationError: If the model has semantic errors.
    """
    nodes = parse(source)

    if not skip_verify:
        result = verify(nodes)
        if not result.ok:
            raise OPTLVerificationError(result)

    if backend is None:
        for node in nodes:
            if isinstance(node, SolveNode):
                backend = node.solver
                break
    if backend is None:
        raise ValueError("No backend specified and no SOLVE WITH directive found")
    backend = backend.upper()
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend}. Available: {list(BACKENDS)}")
    gen = BACKENDS[backend]()
    return gen.generate(nodes)


def compare_models(source_a: str, source_b: str) -> ModelDiff:
    """Compare two OPTL source strings and return the diff."""
    return diff_models(snapshot(parse(source_a)), snapshot(parse(source_b)))


__all__ = [
    "compile_optl",
    "tokenize",
    "Parser",
    "parse",
    "verify",
    "VerifyResult",
    "VerifyError",
    "ModelContext",
    "RULES",
    "OPTLVerificationError",
    "compare_models",
    "snapshot",
    "diff_models",
    "ModelSnapshot",
    "ModelDiff",
    "BACKENDS",
    "BaseGen",
    "NumberNode", "StringNode", "IdentNode", "IndexNode", "BinOpNode", "SumNode",
    "ProblemNode", "ParamNode", "VarNode", "ObjectiveNode", "ConstraintNode",
    "SubjectToNode", "SolveNode",
]

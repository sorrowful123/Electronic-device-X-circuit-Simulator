"""CPU linear solves shared by assembled systems and matrix-free operators."""

from collections.abc import Callable
import warnings

import numpy as np
from scipy.sparse import issparse, spmatrix
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, spsolve


Operator = spmatrix | LinearOperator
LinearSolver = Callable[[Operator, np.ndarray], np.ndarray]


class LinearSolveError(ValueError):
    """A numerical failure that the calling analysis can handle in context."""


def solve_linear(operator: Operator, rhs: np.ndarray, *,
                 solver: LinearSolver | None = None) -> np.ndarray:
    """Solve A x = b for one real vector. Inputs are borrowed, read-only.

    Custom solvers receive the original operator, must check convergence and
    raise on failure. The caller retains its physical residual checks.
    """
    sparse = issparse(operator)
    if not sparse and not isinstance(operator, LinearOperator):
        raise TypeError("expected a sparse matrix or LinearOperator")
    if solver is None:
        if not sparse:
            raise ValueError("direct solve requires a sparse matrix")
        solver = spsolve
    b = np.asarray(rhs)
    if b.ndim != 1 or not b.size or operator.shape != (b.size, b.size):
        raise LinearSolveError("expected a square system and one matching vector")
    if b.dtype.kind not in "iuf" or not np.isfinite(b).all() or operator.dtype.kind == "c":
        raise LinearSolveError("expected a real operator and finite real right-hand side")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            x = solver(operator, b.astype(np.float64, copy=False))
    except MatrixRankWarning as exc:
        raise LinearSolveError("singular matrix") from exc
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        raise LinearSolveError(str(exc)) from exc
    x = np.asarray(x)
    if x.shape != b.shape or x.dtype.kind not in "iuf":
        raise LinearSolveError("expected one real solution vector matching the RHS")
    x = x.astype(np.float64, copy=False)
    bad = np.flatnonzero(~np.isfinite(x))
    if bad.size:
        raise LinearSolveError(f"non-finite solution at row {bad[0]}")
    return x

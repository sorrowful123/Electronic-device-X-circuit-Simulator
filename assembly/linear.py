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


def _solution_vector(x, shape):
    """Validate and normalize before either checking residuals or returning x."""
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "iuf":
        raise LinearSolveError("expected one real solution vector matching the RHS")
    with np.errstate(over="ignore"):
        x = x.astype(np.float64, copy=False)
    bad = np.flatnonzero(~np.isfinite(x))
    if bad.size:
        raise LinearSolveError(f"non-finite solution at row {bad[0]}")
    return x


def solve_linear(operator: Operator, rhs: np.ndarray, *,
                 solver: LinearSolver | None = None) -> np.ndarray:
    """Solve A x = b for one real vector. Inputs are borrowed, read-only.

    Custom solvers receive the original operator, must check convergence and
    raise on failure. The caller retains its physical residual checks.
    """
    sparse = issparse(operator)
    if not sparse and not isinstance(operator, LinearOperator):
        raise TypeError("expected a sparse matrix or LinearOperator")
    b = np.asarray(rhs)
    if b.ndim != 1 or not b.size or operator.shape != (b.size, b.size):
        raise LinearSolveError("expected a square system and one matching vector")
    if (b.dtype.kind not in "iuf" or not np.isfinite(b).all()
            or (operator.dtype is not None and operator.dtype.kind == "c")):
        raise LinearSolveError("expected a real operator and finite real right-hand side")
    if solver is None:
        if not sparse:
            raise ValueError("direct solve requires a sparse matrix")
        # spsolve sums duplicates in place. Preserve borrowed storage, even
        # when its positions are used as an assembly map by the caller.
        if operator.format not in ("csr", "csc"):
            operator = operator.tocsr()
        elif not operator.has_canonical_format:
            operator = operator.copy()
        solver = spsolve
    if sparse:
        entries = operator if operator.format in ("csr", "csc", "coo") else operator.tocsr()
        if not np.isfinite(entries.data).all():
            raise LinearSolveError("non-finite matrix coefficient")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            x = solver(operator, b.astype(np.float64, copy=False))
    except MatrixRankWarning as exc:
        raise LinearSolveError("singular matrix") from exc
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        raise LinearSolveError(str(exc)) from exc
    return _solution_vector(x, b.shape)

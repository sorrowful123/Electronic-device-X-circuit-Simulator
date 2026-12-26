"""FP64 CPU Krylov solvers for the shared linear_solver callback."""

from functools import partial

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, bicgstab, cg, spilu

from .linear import LinearSolveError
from .preconditioner import PreconditionedSolver


def identity(a):
    """Builder for unpreconditioned reference runs."""
    return lambda r: r


def jacobi(a):
    """Copy the diagonal at setup. Negative entries are allowed outside CG."""
    if not issparse(a):
        raise LinearSolveError("Jacobi requires an explicit sparse diagonal")
    diagonal = a.diagonal().astype(np.float64)
    if not np.isfinite(diagonal).all() or np.any(diagonal == 0):
        raise LinearSolveError("Jacobi requires a finite nonzero diagonal")
    return lambda r: r / diagonal


def ilu(a):
    """SciPy incomplete LU with the same settings as the PN baseline."""
    if not issparse(a):
        raise LinearSolveError("ILU requires an explicit sparse matrix")
    return spilu(a.tocsc(copy=True).astype(float, copy=False), drop_tol=1e-4,
                 fill_factor=8).solve


def _iterate(method, limit, matvec, b, apply, *, rtol):
    # BiCGSTAB has absolute breakdown thresholds. Normalize the RHS so that
    # the units of the physical residual do not set those thresholds.
    scale = norm(b)
    if not np.isfinite(scale):
        raise LinearSolveError("non-finite right-hand side norm")
    if scale == 0:
        return np.zeros_like(b), dict(iterations=0)

    shape = (len(b), len(b))
    calls = 0

    def product(p):
        q = matvec(p)
        if method is cg and not np.dot(p, q) > 0:
            raise LinearSolveError("CG needs positive curvature")
        return q

    def action(r):
        nonlocal calls
        calls += 1
        z = apply(r)
        if method is cg and not np.dot(r, z) > 0:
            raise LinearSolveError("CG needs a positive definite preconditioner")
        return z

    def work():
        # One application per CG step. BiCGSTAB can finish after the
        # first of two applications without invoking SciPy's callback.
        return dict(iterations=calls if method is cg else (calls + 1)//2)

    a = LinearOperator(shape, matvec=product, dtype=float)
    m = LinearOperator(shape, matvec=action, dtype=float)
    try:
        y, info = method(a, b / scale, M=m, rtol=rtol, atol=0., maxiter=limit)
        if info < 0:
            raise LinearSolveError(f"{method.__name__} breakdown (info={info})")
        # SciPy can return info=maxiter without checking the final update.
        # PreconditionedSolver verifies the actual FP64 residual in all cases.
        return y * scale, dict(work(), limit_reached=info > 0)
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError,
            MatrixRankWarning, LinearSolveError) as exc:
        error = LinearSolveError(str(exc))
        error.stats = work()
        raise error from exc


def _iteration(method, maxiter):
    if type(maxiter) is not int or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    return partial(_iterate, method, maxiter)


class CG(PreconditionedSolver):
    """Conjugate gradient for SPD systems with a fixed SPD preconditioner.

    Callers guarantee definiteness and, for matrix-free inputs, symmetry.
    Explicit symmetry and curvature tests detect some violations only.
    """

    def __init__(self, build=identity, *, maxiter=256, **options):
        if build is ilu:
            raise ValueError("general ILU is not an SPD preconditioner for CG")
        super().__init__(_iteration(cg, maxiter), build, **options)

    def __call__(self, operator, b):
        self.last_attempts = ()
        if issparse(operator):
            a = operator.tocsr()
            if not a.has_canonical_format:
                a = a.copy()
                a.sum_duplicates()
            if (a != a.T).nnz or np.any(a.diagonal() <= 0):
                raise LinearSolveError("CG requires a symmetric positive definite matrix")
        return super().__call__(operator, b)


class BiCGSTAB(PreconditionedSolver):
    """BiCGSTAB for general real systems with a fixed linear preconditioner."""

    def __init__(self, build=identity, *, maxiter=256, **options):
        super().__init__(_iteration(bicgstab, maxiter), build, **options)

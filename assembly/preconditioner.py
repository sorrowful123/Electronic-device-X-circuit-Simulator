"""Per-solver CPU preconditioners. Always multiply by the current operator."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning

from .linear import LinearSolveError, Operator, _solution_vector


@dataclass(frozen=True)
class Attempt:
    reason: str
    iterations: int
    matvecs: int
    projection_pairs: int
    failed: bool
    applications: int = 0


@dataclass(frozen=True)
class _Cache:
    apply: Callable
    iterations: int
    shape: tuple[int, int]
    operator: LinearOperator | None = None
    indptr: np.ndarray | None = None
    indices: np.ndarray | None = None
    values: np.ndarray | None = None

    def matches(self, a):
        if self.shape != a.shape:
            return False
        if self.operator is not None or not issparse(a):
            return self.operator is a
        return (np.array_equal(self.indptr, a.indptr)
                and np.array_equal(self.indices, a.indices))


class PreconditionedSolver:
    """A sequential linear_solver callback with one last successful setup.

    build(A) returns an independently reusable apply function. It must not
    mutate old factors or retain mutable input coefficients. iterate returns
    (x, stats) with 'iterations' and optionally 'projection_pairs'. Numerical
    failures may carry the same information as exception.stats.
    """

    def __init__(self, iterate, build, *, policy="always", threshold=60,
                 change_tol=None, rtol=1e-10):
        if policy not in ("always", "frozen", "on_demand"):
            raise ValueError("unknown preconditioner policy")
        if type(threshold) is not int or threshold < 1:
            raise ValueError("threshold must be a positive integer")
        if not 0 < rtol < 1:
            raise ValueError("expected 0 < rtol < 1")
        if change_tol is not None and (not np.isfinite(change_tol) or change_tol < 0):
            raise ValueError("change_tol must be finite and nonnegative")
        self.iterate, self.build = iterate, build
        self.policy, self.threshold = policy, threshold
        self.change_tol, self.rtol = change_tol, rtol
        self.builds = self.reuses = self.iterations = 0
        self.matvecs = self.projection_pairs = self.applications = 0
        self.last_attempts = ()
        self._cache = None

    def invalidate(self):
        """Discard setup after a hidden remapping, retaining all work counts."""
        self._cache = None

    def _reason(self, a):
        old = self._cache
        if old is None:
            return "initial"
        if self.policy == "always":
            return "always"
        if not old.matches(a):
            return "structure"
        if self.policy == "on_demand":
            if old.iterations >= self.threshold:
                return "threshold"
            if self.change_tol is not None:
                if old.values is None:  # No observable matrix-free coefficients.
                    return "opaque"
                if np.any(np.abs(a.data - old.values) > self.change_tol * np.abs(old.values)):
                    return "change"
        return "reuse"

    def _setup(self, a):
        apply = self.build(a)
        if not issparse(a):
            return _Cache(apply, 0, a.shape, operator=a)
        track = self.policy == "on_demand" and self.change_tol is not None
        return _Cache(apply, 0, a.shape, indptr=a.indptr.copy(), indices=a.indices.copy(),
                      values=a.data.astype(float) if track else None)

    def __call__(self, operator: Operator, b: np.ndarray) -> np.ndarray:
        a = operator.tocsr() if issparse(operator) else operator
        reason = self._reason(a)
        self.last_attempts = ()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                return self._attempt(a, b, reason)
            except LinearSolveError:
                if reason != "reuse" or self.policy != "on_demand":
                    raise
            return self._attempt(a, b, "retry")

    def _attempt(self, a, b, reason):
        products = applications = 0
        stats = {}
        failed = True

        def matvec(x):
            nonlocal products
            products += 1
            return a @ x

        def apply(r):
            nonlocal applications
            applications += 1
            return setup.apply(r)

        try:
            if reason == "reuse":
                self.reuses += 1
                setup = self._cache
            else:
                self.builds += 1
                setup = self._setup(a)
            x, stats = self.iterate(matvec, b, apply, rtol=self.rtol)
            x = _solution_vector(x, b.shape)
            residual = b - matvec(x)
            target = self.rtol * norm(b)
            if not np.isfinite(target) or not np.isfinite(residual).all() or norm(residual) > target:
                prefix = "iteration limit reached, " if stats.get("limit_reached") else ""
                raise LinearSolveError(prefix + "true residual exceeds tolerance")
            self._cache = replace(setup, iterations=stats["iterations"])
            failed = False
            return x
        except (RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError,
                MatrixRankWarning, LinearSolveError) as exc:
            stats = getattr(exc, "stats", stats)
            raise LinearSolveError(str(exc)) from exc
        finally:
            step = Attempt(reason, stats.get("iterations", 0), products,
                           stats.get("projection_pairs", 0), failed, applications)
            self.last_attempts += (step,)
            self.iterations += step.iterations
            self.matvecs += products
            self.applications += applications
            self.projection_pairs += step.projection_pairs


@dataclass
class _Trial:
    rejected: bool = False

    def reject(self):
        self.rejected = True


@contextmanager
def solver_trial(solver, *, temporary=False):
    """Keep a setup only if its enclosing physical trial succeeds.

    Snapshots share immutable factors. Rejection never erases attempted work.
    Direct solves and ordinary callbacks have no setup managed here.
    """
    trial = _Trial()
    if not isinstance(solver, PreconditionedSolver):
        yield trial
        return
    saved = solver._cache
    accepted = False
    try:
        yield trial
        accepted = not (temporary or trial.rejected)
    finally:
        if not accepted:
            solver._cache = saved

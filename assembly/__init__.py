"""Sparse numerical assembly independent of physical models and AD."""

from .core import Assembly
from .linear import LinearSolveError, LinearSolver, solve_linear
from .preconditioner import PreconditionedSolver, solver_trial
from .krylov import BiCGSTAB, CG, identity, ilu, jacobi

__all__ = ["Assembly", "LinearSolveError", "LinearSolver", "PreconditionedSolver",
           "solve_linear", "solver_trial", "BiCGSTAB", "CG", "identity", "ilu", "jacobi"]

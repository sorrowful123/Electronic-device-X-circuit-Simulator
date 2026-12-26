"""Sparse numerical assembly independent of physical models and AD."""

from .core import Assembly
from .linear import LinearSolveError, LinearSolver, solve_linear

__all__ = ["Assembly", "LinearSolveError", "LinearSolver", "solve_linear"]

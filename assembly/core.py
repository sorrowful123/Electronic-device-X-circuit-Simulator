"""Accumulate local equation blocks without assuming a particular stencil."""

from collections.abc import Mapping, Set
from math import isfinite
from numbers import Integral, Real
from operator import index

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def _integer(value) -> int:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Integral):
        raise TypeError("assembly size and indices must be integers")
    return index(value)


def _check_layout(values, ndim, label):
    if isinstance(values, (Mapping, Set)):
        raise TypeError(f"{label} requires ordered values")
    if isinstance(values, np.ndarray) and values.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")


def _indices(values, size):
    _check_layout(values, 1, "indices")
    result = tuple(_integer(v) for v in values)
    for i in result:
        if not 0 <= i < size:
            raise IndexError(f"index {i} outside [0, {size})")
    return result


def _vector(values, length, label):
    # Validate before floating-point conversion, including objects with __float__.
    _check_layout(values, 1, label)
    values = tuple(values)
    if len(values) != length:
        raise ValueError(f"{label} expects {length} entries")
    result = []
    for i, value in enumerate(values):
        if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Real):
            raise TypeError(f"{label}[{i}] must be a real number")
        number = float(value)
        if not isfinite(number):
            raise ValueError(f"{label}[{i}] must be finite")
        result.append(number)
    return result


class Assembly:
    """One evaluation of N equations in N unknowns, all indices zero-based."""

    def __init__(self, N: int):
        self._size = _integer(N)
        if self._size < 1:
            raise ValueError("assembly size must be positive")
        self._residual = [0.0] * self._size
        self._rows = []
        self._cols = []
        self._data = []

    def add_block(self, rows, cols, r, K) -> None:
        """Add r[m], K[m,k] with repeated indices allowed, including k=0."""
        rows = _indices(rows, self._size)
        cols = _indices(cols, self._size)
        m, k = len(rows), len(cols)
        if not m:
            raise ValueError("at least one equation row is required")
        residual = _vector(r, m, "r")
        _check_layout(K, 2, "K")
        matrix = [_vector(line, k, f"K[{i}]") for i, line in enumerate(K)]
        if len(matrix) != m:
            raise ValueError(f"K expects {m} rows")

        # No mutation until every entry in the block has passed validation.
        for row, value, line in zip(rows, residual, matrix):
            self._residual[row] += value
            for col, entry in zip(cols, line):
                if entry:
                    self._rows.append(row)
                    self._cols.append(col)
                    self._data.append(entry)

    def finish(self) -> tuple[np.ndarray, csr_matrix]:
        """Return independent float64 snapshots, summing duplicate coordinates."""
        residual = np.array(self._residual)
        bad = np.flatnonzero(~np.isfinite(residual))
        if bad.size:
            raise ValueError(f"non-finite residual at row {bad[0]}")

        shape = (self._size, self._size)
        entries = coo_matrix((self._data, (self._rows, self._cols)), shape=shape)
        matrix = entries.tocsr()
        bad = np.flatnonzero(~np.isfinite(matrix.data))
        if bad.size:
            row = np.searchsorted(matrix.indptr, bad[0], side="right") - 1
            raise ValueError(f"non-finite Jacobian at row {row}")
        matrix.eliminate_zeros()
        return residual, matrix

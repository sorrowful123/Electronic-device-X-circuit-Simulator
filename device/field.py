"""Scalar fields on one mesh. Units are labels, never conversion factors."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .mesh import Mesh1D, is_real_scalar


@dataclass(frozen=True, eq=False, slots=True, init=False)
class Field:
    """Fixed metadata and an independently owned vector, updated via assign()."""

    mesh: Mesh1D
    name: str
    location: Literal["vertex", "edge"]
    role: Literal["unknown", "parameter", "derived"]
    unit: str
    _data: np.ndarray = field(repr=False)

    def __init__(self, mesh: Mesh1D, name: str, *, location, role, unit: str, values):
        if not isinstance(mesh, Mesh1D):
            raise TypeError("expected a Mesh1D")
        if not all(isinstance(s, str) and s.strip() for s in (name, unit, location, role)):
            raise ValueError("field labels must be nonempty strings")
        if location not in ("vertex", "edge"):
            raise ValueError("location must be vertex or edge")
        if role not in ("unknown", "parameter", "derived"):
            raise ValueError("role must be unknown, parameter or derived")
        size = mesh.n_vertices if location == "vertex" else mesh.n_edges
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "location", location)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "_data", np.empty(size, dtype=np.float64))
        self.assign(values)

    @property
    def values(self) -> np.ndarray:
        """Read-only live view. Reshaping the view cannot change field size."""
        return np.frombuffer(memoryview(self._data).toreadonly(), dtype=np.float64)

    def assign(self, values) -> None:
        """Validate the entire update before replacing any previous values."""
        # Keep mixed Python sequences intact until booleans and strings are checked.
        raw = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
        if raw.shape != self._data.shape:
            raise ValueError(f"{self.name} expects shape {self._data.shape}")
        if np.ma.is_masked(raw):
            raise ValueError("masked values are missing field data")
        if raw.dtype.kind not in "iuf" and not (
            raw.dtype.kind == "O" and all(map(is_real_scalar, raw))
        ):
            raise TypeError("field values must be real numbers")
        data = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(data).all():
            raise ValueError("field values must be finite")
        self._data[:] = data

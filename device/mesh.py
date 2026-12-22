"""Fixed, vertex-centred line meshes. All lengths are in metres."""

from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from numbers import Integral, Real
from operator import index

import numpy as np


def is_real_scalar(value) -> bool:
    # NumPy registers timedelta64 as Integral, even for non-numeric durations.
    return isinstance(value, Real) and not isinstance(value, (bool, np.timedelta64))


def checked_index(value, size: int) -> int:
    """Reject Python's wraparound and booleans for entity and DOF indices."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("index must be an integer")
    i = index(value)
    if not 0 <= i < size:
        raise IndexError(f"index {i} outside [0, {size})")
    return i


def _labels(items, size, kind):
    if isinstance(items, str):
        raise TypeError(f"{kind} must be a sequence of labels")
    labels = tuple(items)
    if len(labels) != size or any(not isinstance(s, str) or not s.strip() for s in labels):
        raise ValueError(f"expected {size} nonempty {kind} labels")
    return labels


@dataclass(frozen=True, slots=True, eq=False)
class Mesh1D:
    """Ordered vertices, one region tag per edge and two endpoint contacts.

    Edge i is directed from i to i+1. The two halves of each edge contribute
    to the adjacent vertex control lengths, before any cross-section factor.
    """

    x: tuple[float, ...]
    regions: tuple[str, ...] | None = field(default=None, kw_only=True)
    contacts: tuple[str, str] = field(default=("left", "right"), kw_only=True)
    edge_lengths: tuple[float, ...] = field(init=False)
    control_lengths: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        coords = tuple(self.x)
        if not all(map(is_real_scalar, coords)):
            raise TypeError("coordinates must be real numbers")
        x = tuple(float(v) for v in coords)
        if len(x) < 2 or not all(map(isfinite, x)):
            raise ValueError("at least two finite coordinates are required")
        lengths = tuple(b - a for a, b in pairwise(x))
        if any(h <= 0 or not isfinite(h) for h in lengths):
            raise ValueError("coordinates must increase with finite edge lengths")

        halves = tuple(h / 2 for h in lengths)
        if any(2 * half != h for half, h in zip(halves, lengths)):
            raise ValueError("half-edge length cannot be represented exactly")
        controls = (halves[0], *(a + b for a, b in pairwise(halves)), halves[-1])
        regions = ("bulk",) * len(lengths) if self.regions is None else self.regions
        contacts = _labels(self.contacts, 2, "contact")
        if contacts[0] == contacts[1]:
            raise ValueError("endpoint contacts must be distinct")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "regions", _labels(regions, len(lengths), "region"))
        object.__setattr__(self, "contacts", contacts)
        object.__setattr__(self, "edge_lengths", lengths)
        object.__setattr__(self, "control_lengths", controls)

    @property
    def n_vertices(self) -> int:
        return len(self.x)

    @property
    def n_edges(self) -> int:
        return len(self.edge_lengths)

    def edge_vertices(self, edge: int) -> tuple[int, int]:
        i = checked_index(edge, self.n_edges)
        return i, i + 1

"""Global unknown numbering for fields sharing a single mesh."""

from collections.abc import Iterable

from .field import Field
from .mesh import checked_index


class DofMap:
    """Contiguous, field-major columns including endpoint unknowns.

    A range per unknown field keeps storage independent of the mesh size.
    Parameter and derived names participate in validation but have no range.
    """

    def __init__(self, fields: Iterable[Field]):
        self._columns: dict[str, range] = {}
        self._size = 0
        mesh = None
        names = set()
        for field in fields:
            if not isinstance(field, Field):
                raise TypeError("expected a sequence of fields")
            if mesh is None:
                mesh = field.mesh
            if field.mesh is not mesh:
                raise ValueError("all fields must belong to the same mesh")
            if field.name in names:
                raise ValueError(f"duplicate field name: {field.name}")
            names.add(field.name)
            if field.role == "unknown":
                stop = self._size + field.values.size
                self._columns[field.name] = range(self._size, stop)
                self._size = stop
        if mesh is None:
            raise ValueError("at least one field is required")

    @property
    def size(self) -> int:
        return self._size

    def index(self, name: str, entity: int) -> int:
        """Look up a vertex or edge in an unknown field."""
        columns = self._columns[name]
        return columns.start + checked_index(entity, len(columns))

    def key(self, column: int) -> tuple[str, int]:
        """Recover the field name and its zero-based entity index."""
        j = checked_index(column, self.size)
        for name, columns in self._columns.items():
            if j in columns:
                return name, j - columns.start
        raise RuntimeError("inconsistent column ranges")

    def local(self, keys: Iterable[tuple[str, int]]) -> tuple[int, ...]:
        """Return global columns in local slot order, preserving repeated keys."""
        return tuple(self.index(name, i) for name, i in keys)

"""Convert one AD scalar to one numerical equation contribution."""

from ADEngine.DenseADVar import ADVar
from ADEngine.SparseADVar import SparseADVar

from .core import Assembly


class ADAdapter:
    def __init__(self, assembly: Assembly):
        self._assembly = assembly

    def add_ad(self, row, expr, columns=None) -> None:
        """Map every dense slot or use the sparse derivative's global keys."""
        if isinstance(expr, ADVar):
            if columns is None:
                raise ValueError("dense derivatives require explicit columns")
            # add_block checks the actual vector length and sums aliased slots.
            derivatives = expr.getDeriv()
        elif isinstance(expr, SparseADVar):
            if columns is not None:
                raise ValueError("sparse derivative keys are already global columns")
            sparse = expr.getDeriv()
            if not isinstance(sparse, dict):
                raise TypeError("expected a sparse derivative dictionary")
            columns, derivatives = sparse.keys(), sparse.values()
        else:
            raise TypeError("expected a dense or sparse AD scalar")

        self._assembly.add_block([row], columns, [expr.getVal()], [derivatives])

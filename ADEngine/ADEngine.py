"""Factories for dense and sparse forward-mode differentiation."""

from dataclasses import dataclass
from numbers import Integral

if __package__:
    from . import DenseADVar as D, SparseADVar as S
else:  # Running ADEngine.py or importing it from the module directory.
    import DenseADVar as D
    import SparseADVar as S


@dataclass(frozen=True)
class ADContext:
    """An independent variable factory for one derivative space."""

    mode: str = "sparse"
    size: int = 0

    def __post_init__(self):
        if self.mode not in ("dense", "sparse"):
            raise ValueError("mode must be 'dense' or 'sparse'")
        if not isinstance(self.size, Integral) or self.size < 0:
            raise ValueError("size must be a nonnegative integer")

    def Var(self, val, idx=-1):
        if self.mode == "dense":
            return D.ADVar(val, idx=idx, size=self.size)
        return S.SparseADVar(val, idx=idx)


class ADEngine:
    """Compatibility interface. Use ADContext for independent solvers."""

    _default = ADContext()

    @staticmethod
    def initialize(mode='sparse', size=0):
        ADEngine._default = ADContext(mode, size)

    @staticmethod
    def Var(val, idx=-1):
        return ADEngine._default.Var(val, idx)


if __name__ == "__main__":
    ADEngine.initialize(mode="sparse")
    v_node = ADEngine.Var(5.0, idx=1)
    ADEngine.initialize(mode="dense", size=100)
    v_flux = ADEngine.Var(0.0, idx=50)

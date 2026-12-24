"""Elementary branches in SI units. Current is positive from p to n."""

from collections.abc import Callable
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
from scipy.constants import Boltzmann, elementary_charge


def _real(value, label: str, *, positive=False) -> float:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"invalid {label}: {value}")
    return value


@dataclass(frozen=True)
class _Branch:
    name: str
    p: str
    n: str

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.name, self.p, self.n)):
            raise ValueError("element and node names must be nonempty strings")
        if self.p == self.n:
            raise ValueError(f"{self.name} needs two distinct nodes")


@dataclass(frozen=True)
class Resistor(_Branch):
    resistance: float

    def __post_init__(self):
        super().__post_init__()
        _real(self.resistance, "resistance in ohms", positive=True)


@dataclass(frozen=True)
class Capacitor(_Branch):
    capacitance: float

    def __post_init__(self):
        super().__post_init__()
        _real(self.capacitance, "capacitance in F", positive=True)


@dataclass(frozen=True)
class Inductor(_Branch):
    inductance: float

    def __post_init__(self):
        super().__post_init__()
        _real(self.inductance, "inductance in H", positive=True)


@dataclass(frozen=True)
class Amplifier(_Branch):
    """Ideal infinite input impedance, V(p)-V(n) = gain * (V(plus)-V(minus))."""

    plus: str
    minus: str
    gain: float

    def __post_init__(self):
        super().__post_init__()
        if not all(isinstance(s, str) and s.strip() for s in (self.plus, self.minus)):
            raise ValueError("amplifier control nodes must be nonempty strings")
        _real(self.gain, "gain")


@dataclass(frozen=True)
class _Source(_Branch):
    value: float | Callable[[float], float]

    def __post_init__(self):
        super().__post_init__()
        if not callable(self.value):
            _real(self.value, self.name)

    def at(self, time: float) -> float:
        return _real(self.value(time) if callable(self.value) else self.value, self.name)


class VoltageSource(_Source):
    """Prescribe V(p) - V(n) in volts."""


class CurrentSource(_Source):
    """Prescribe current from p to n in amperes."""


@dataclass(frozen=True)
class Diode(_Branch):
    """Memoryless Shockley junction. Put any series resistance in a separate branch."""

    saturation_current: float = 1e-12
    ideality: float = 1.
    temperature_k: float = 300.

    def __post_init__(self):
        super().__post_init__()
        _real(self.saturation_current, "saturation current in A", positive=True)
        _real(self.ideality, "ideality factor", positive=True)
        _real(self.temperature_k, "temperature in K", positive=True)
        _real(self.voltage_scale, "diode voltage scale", positive=True)

    @property
    def voltage_scale(self) -> float:
        return float(self.ideality) * (Boltzmann / elementary_charge) * float(self.temperature_k)

    def iv(self, voltage: float) -> tuple[float, float]:
        """Current (A) and differential conductance (S) at junction bias (V)."""
        terms, slope = self._linearize(voltage)
        return math.fsum(terms), slope

    def _linearize(self, voltage):
        scale = self.voltage_scale
        bias = _real(voltage, "junction voltage") / scale
        saturation = float(self.saturation_current)
        exponential = saturation * math.exp(bias)
        # Near zero use expm1. In reverse bias, defer cancellation of -Is
        # until KCL includes every branch, even when exp(bias) << machine epsilon.
        terms = ((exponential, -saturation) if bias < -1.
                 else (saturation * math.expm1(bias),))
        return terms, exponential / scale

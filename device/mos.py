"""Ideal 1D SiO₂ / p-Si MOS capacitor in thermal equilibrium (SI units)."""

from dataclasses import dataclass
from math import copysign, expm1, hypot, isfinite, log, sqrt

from scipy.constants import epsilon_0
from scipy.optimize import brentq

from .mesh import is_real_scalar
from .pn import EPS, NI, Q, VT

NA = 1e22
TOX = 5e-9
EPS_OX = 3.9*epsilon_0
COX = EPS_OX/TOX
P0 = NA/2 + hypot(NA/2, NI)
N0 = NI**2/P0
PHI_F = VT*log(P0/NI)
DEBYE = sqrt(EPS*VT/(Q*(P0+N0)))


def _gate_voltage(gate):
    if not is_real_scalar(gate) or not isfinite(gate):
        raise ValueError("gate must be a finite voltage in V")
    return float(gate)


@dataclass(frozen=True)
class Reference:
    """Surface potential [V], gate charge [C/m²] and dQg/dVg [F/m²]."""

    surface: float
    charge: float
    capacitance: float


def _remainder(z):
    """exp(z) - 1 - z, preserving the quadratic term at flat band."""
    if abs(z) < .001:
        return z*z*(.5 + z*(1/6 + z*(1/24 + z*(1/120 + z/720))))
    return expm1(z) - z


def _first_integral(u):
    # With x pointing into silicon, the signed displacement equals Qg.
    if abs(u) < 1e-15:
        return EPS/DEBYE*VT*u, EPS/DEBYE
    energy = P0*_remainder(-u) + N0*_remainder(u)
    charge = copysign(sqrt(2*EPS*Q*VT*energy), u)
    slope = EPS*Q*(N0*expm1(u) - P0*expm1(-u))/charge
    return charge, slope


def reference(gate: float) -> Reference:
    """Semi-infinite silicon with zero field and potential at infinity."""
    gate = _gate_voltage(gate)

    def mismatch(u):
        return VT*u + _first_integral(u)[0]/COX - gate

    # Tighten the bracket before evaluating the exponential at large biases.
    end = copysign(min(abs(gate)/VT, 100.), gate)
    u = brentq(mismatch, min(0., end), max(0., end), xtol=1e-30)
    charge, slope = _first_integral(u)
    return Reference(VT*u, charge, COX*slope/(COX+slope))

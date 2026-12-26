"""Ideal 1D SiO₂ / p-Si MOS capacitor in thermal equilibrium (SI units)."""

from dataclasses import dataclass
from math import copysign, expm1, hypot, isfinite, log, sqrt, ulp
from numbers import Integral

import numpy as np
from scipy.constants import epsilon_0
from scipy.optimize import brentq
from scipy.sparse import diags

from assembly import LinearSolveError, solve_linear, solver_trial
from .mesh import Mesh1D, is_real_scalar
from .pn import EPS, NI, Q, VT
from .pn_solver import ConvergenceError, _newton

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
    # Let relative tolerance govern even when the entire bracket is tiny.
    u = brentq(mismatch, min(0., end), max(0., end), xtol=ulp(0.))
    charge, slope = _first_integral(u)
    return Reference(VT*u, charge, COX*slope/(COX+slope))


@dataclass(frozen=True, eq=False)
class Point(Reference):
    """psi on mesh vertices, field on edges (+x into Si), n and p on Si vertices."""

    device: "MOSCapacitor"
    gate: float
    silicon_charge: float
    back_charge: float
    psi: np.ndarray
    field: np.ndarray
    n: np.ndarray
    p: np.ndarray
    iterations: int
    residual: float
    update: float


def _count(value, name, minimum=0):
    if not is_real_scalar(value) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class MOSCapacitor:
    """Graded silicon mesh, with a uniform oxide or its exact series capacitance."""

    def __init__(self, segments=512, *, oxide_cells=5, depth=2e-6):
        segments = _count(segments, "segments", 2)
        m = self.oxide_cells = _count(oxide_cells, "oxide_cells")
        if not is_real_scalar(depth) or not isfinite(depth) or depth <= 0.:
            raise ValueError("depth must be a positive finite length in m")
        oxide = np.linspace(-TOX, 0., m+1)[:-1]
        silicon = float(depth)*(np.expm1(np.linspace(0., 6., segments+1))/np.expm1(6.))
        self.mesh = Mesh1D(np.r_[oxide, silicon], regions=("oxide",)*m + ("silicon",)*segments,
                           contacts=("gate" if m else "surface", "back"))
        h = np.array(self.mesh.edge_lengths)
        # A reduced mesh has an extra electrical connection outside the mesh.
        # In either case exclude the gate and neutral back from the unknowns.
        self._g = np.r_[EPS_OX/h[:m] if m else COX, EPS/h[m:]]
        self._si = slice(max(m-1, 0), None)
        self._width = np.array(self.mesh.control_lengths[m:-1])
        self._width[0] = h[m]/2

    def _sheet(self, u):
        # Subtract neutral bulk analytically before integration. The back
        # half-cell has zero charge at the prescribed bulk potential.
        v = u[self._si]
        return Q*self._width*(P0*np.expm1(-v) - N0*np.expm1(v))

    def _jacobian(self, u):
        v = u[self._si]
        g = self._g
        diagonal = g[:-1] + g[1:]
        diagonal[self._si] += Q*self._width*(P0*np.exp(-v)+N0*np.exp(v))/VT
        off = -g[1:-1]/COX
        return diags([off, diagonal/COX, off], [-1, 0, 1], format="csr")

    def _capacitance(self, u, linear_solver):
        # J times d(psi/VT)/d(Vg/VT) equals the gate coupling column.
        matrix = self._jacobian(u)
        rhs = np.zeros_like(u)
        rhs[0] = self._g[0]/COX
        try:
            slope = solve_linear(matrix, rhs, solver=linear_solver)
        except LinearSolveError as exc:
            raise ConvergenceError(f"gate sensitivity solve failed: {exc}") from exc
        cap = self._g[0]*(1.-slope[0])
        if not 0 < cap < COX or np.max(abs(matrix @ slope - rhs)) > 1e-9*rhs[0]:
            raise ConvergenceError("invalid gate sensitivity")
        return float(cap)

    def solve(self, gate, previous=None, *, max_iterations=50, linear_solver=None) -> Point:
        """Damped Newton solve, with a converged point on this device as optional seed."""
        gate = _gate_voltage(gate)
        limit = _count(max_iterations, "max_iterations")
        if previous is not None and (not isinstance(previous, Point) or previous.device is not self):
            raise ValueError("previous point must belong to this capacitor")
        # Scale both the voltage unknown and Gauss's law by the same voltage.
        # Otherwise an iterative solver's absolute tolerance can accept a
        # zero step on a nonzero gate perturbation near flat band.
        unit = min(VT, abs(gate)) or VT
        ratio = unit/VT
        # Prefer the nearer of the known flat-band solution and the supplied
        # bias. An absolute Newton tolerance can swamp a tiny return voltage.
        if previous is None or abs(gate) < abs(gate-previous.gate):
            initial = np.zeros(self._g.size-1)
            old_gate = 0.
        else:
            initial = previous.psi[int(self.oxide_cells > 0):-1]/unit
            old_gate = previous.gate

        def residual(z):
            displacement = -self._g*np.diff(np.r_[gate, unit*z, 0.])
            r = np.diff(displacement)
            r[self._si] -= self._sheet(ratio*z)
            return r/(COX*unit)

        def jacobian(z):
            return self._jacobian(ratio*z)

        with solver_trial(linear_solver):
            z, count, error, change = _newton(initial, residual, jacobian, limit, linear_solver,
                                              require_step=gate != old_gate)
            u = ratio*z
            cap = self._capacitance(u, linear_solver)
            volts = np.r_[gate, unit*z, 0.]
            displacement = -self._g*np.diff(volts)
            charge, back = float(displacement[0]), -float(displacement[-1])
            silicon = float(self._sheet(u).sum())
            if abs(charge + silicon + back) > 1e-11:
                raise ConvergenceError("MOS charge imbalance exceeds 1e-11 C/m²")
            psi = volts if self.oxide_cells else volts[1:]
            field = -np.diff(psi)/self.mesh.edge_lengths
            v = np.r_[u[self._si], 0.]
            return Point(float(psi[self.oxide_cells]), charge, cap, self, gate, silicon, back,
                         psi, field, N0*np.exp(v), P0*np.exp(-v), count, error, change)

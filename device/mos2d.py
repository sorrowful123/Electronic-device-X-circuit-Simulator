"""Equilibrium MOS on a conforming Box mesh, per metre out of plane."""

from dataclasses import dataclass
from itertools import pairwise
from math import dist, fsum

import numpy as np
from scipy.sparse import diags

from assembly import LinearSolveError, solve_linear, solver_trial
from .mos import COX, EPS_OX, N0, P0, _count, _gate_voltage
from .plane import Mesh2D, _indices
from .pn import EPS, Q, VT
from .pn_solver import ConvergenceError, _newton


@dataclass(frozen=True, eq=False)
class Point2D:
    device: "MOS2D"
    gate: float                  # V
    psi: np.ndarray              # V, all vertices
    n: np.ndarray                # m^-3, silicon vertices including the interface
    p: np.ndarray
    charge: float                # gate reaction, C/m
    silicon_charge: float        # C/m
    back_charge: float           # C/m
    capacitance: float           # dQ_gate/dV_gate, F/m
    iterations: int
    residual: float
    update: float


def _electrode(mesh, chain, region):
    nodes = _indices(chain, len(mesh.points))
    if len(set(nodes)) != len(nodes) or len(nodes) < 2:
        raise ValueError("electrodes require a chain of distinct vertices")
    other = "silicon" if region == "oxide" else "oxide"
    if set(nodes).intersection(mesh.region_vertices[other]):
        raise ValueError(f"electrode must touch only {region}")
    for a, b in pairwise(nodes):
        if None not in mesh.sides.get(tuple(sorted((a, b))), ()):
            raise ValueError("electrodes must follow exterior edges")
    return np.asarray(nodes)


def _silicon_area(mesh):
    # Split each dual face by material before integrating. Using the entire
    # vertex control area would introduce mobile charge inside the oxide.
    area = np.zeros(len(mesh.points))
    for nodes, region, weights in zip(mesh.cells, mesh.regions, mesh.weights):
        if region == "silicon":
            for i, j, w in zip(nodes, nodes[1:]+nodes[:1], weights):
                part = w*dist(mesh.points[i], mesh.points[j])**2/4
                area[i] += part
                area[j] += part
    return area


class MOS2D:
    """Ideal p-Si MOS with a biased oxide electrode, neutral back and insulating remainder.

    Each material has one region ID ("oxide" or "silicon"). Pass exterior
    vertex chains for the two electrodes. Point charges and capacitance are
    per unit out-of-plane depth. Divide by gate_length for projected area.
    """

    def __init__(self, mesh: Mesh2D, gate, back):
        if set(mesh.region_vertices) != {"oxide", "silicon"}:
            raise ValueError("expected oxide and silicon regions")
        self.mesh = mesh
        self.gate = _electrode(mesh, gate, "oxide")
        self.back = _electrode(mesh, back, "silicon")
        self.gate_length = fsum(dist(mesh.points[i], mesh.points[j])
                                for i, j in pairwise(self.gate))
        self.silicon = np.asarray(mesh.region_vertices["silicon"])
        self.silicon_area = _silicon_area(mesh)
        self.free = np.setdiff1d(np.arange(len(mesh.points)), np.r_[self.gate, self.back])
        self._si = np.flatnonzero(self.silicon_area[self.free])
        self._scale = COX*self.gate_length
        self._weight = Q*self.silicon_area[self.free[self._si]]/self._scale
        matrix = mesh.stiffness({"oxide": EPS_OX, "silicon": EPS})/self._scale
        self._K = matrix[self.free][:, self.free]
        # Keep the original electrode rows. Both oxide flux and lateral
        # fringing flux at the gate tips contribute to terminal charge.
        self._gate_row = np.asarray(matrix[self.gate].sum(axis=0)).ravel()
        self._back_row = np.asarray(matrix[self.back].sum(axis=0)).ravel()
        self._coupling = self._gate_row[self.free]

    def _charge(self, u):
        return self._weight*(P0*np.expm1(-u) - N0*np.expm1(u))

    def _capacitance(self, matrix, linear_solver):
        # Differentiate all free equations at the converged operating point.
        try:
            slope = solve_linear(matrix, -self._coupling, solver=linear_solver)
        except LinearSolveError as exc:
            raise ConvergenceError(f"gate sensitivity failed: {exc}") from exc
        error = np.linalg.norm(matrix @ slope + self._coupling, 1)
        cap = self._gate_row[self.gate].sum() + self._coupling @ slope
        if not np.isfinite(cap) or cap <= 0 or not error <= 1e-8:
            raise ConvergenceError("invalid gate sensitivity")
        return float(cap*self._scale)

    def solve(self, gate, previous=None, *, max_iterations=50, linear_solver=None) -> Point2D:
        gate = _gate_voltage(gate)
        limit = _count(max_iterations, "max_iterations")
        if previous is not None and (not isinstance(previous, Point2D) or previous.device is not self):
            raise ValueError("previous point must belong to this capacitor")
        unit = min(VT, abs(gate)) or VT
        if previous is None or abs(gate) < abs(gate-previous.gate):
            initial, old_gate = np.zeros(len(self.free)), 0.
        else:
            initial, old_gate = previous.psi[self.free]/unit, previous.gate

        def residual(z):
            r = self._K @ z + self._coupling*(gate/unit)
            r[self._si] -= self._charge(z[self._si]*(unit/VT))/unit
            return r

        def jacobian(z):
            u = z[self._si]*(unit/VT)
            diagonal = np.zeros_like(z)
            diagonal[self._si] = self._weight*(P0*np.exp(-u)+N0*np.exp(u))/VT
            return self._K + diags(diagonal, format="csr")

        with solver_trial(linear_solver):
            z, count, error, change = _newton(initial, residual, jacobian, limit, linear_solver,
                                              require_step=gate != old_gate)
            cap = self._capacitance(jacobian(z), linear_solver)
            psi = np.zeros(len(self.mesh.points))
            psi[self.gate], psi[self.free] = gate, unit*z
            charge = float(self._gate_row @ psi)*self._scale
            back = float(self._back_row @ psi)*self._scale
            body = float(self._charge(psi[self.free[self._si]]/VT).sum())*self._scale
            if not abs(charge+back+body) <= 1e-8*self._scale*unit:
                raise ConvergenceError("MOS terminal and body charges do not balance")
            u = psi[self.silicon]/VT
            return Point2D(self, gate, psi, N0*np.exp(u), P0*np.exp(-u),
                           charge, body, back, cap, count, error, change)

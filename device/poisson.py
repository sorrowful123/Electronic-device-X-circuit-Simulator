"""Vertex-centred 1D Poisson equation in SI units, per unit cross section."""

from collections.abc import Mapping, Set
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix

from ADEngine import ADContext
from assembly import Assembly, LinearSolveError, LinearSolver, solve_linear, solver_trial
from assembly.ad import ADAdapter

from .dof import DofMap
from .field import Field
from .mesh import is_real_scalar


def _check_field(field, location, role, unit):
    if not isinstance(field, Field):
        raise TypeError(f"expected a {location} Field in {unit}")
    if (field.location, field.role, field.unit) != (location, role, unit):
        raise ValueError(f"{field.name} must be a {location} {role} in {unit}")


def _boundary_values(boundary):
    if isinstance(boundary, (Mapping, Set)):
        raise ValueError("boundary voltages must be ordered (left, right)")
    try:
        left, right = boundary
        if not all(map(is_real_scalar, (left, right))):
            raise TypeError
        values = float(left), float(right)
        if not all(map(isfinite, values)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("boundary requires two finite voltages (left, right)") from exc
    return values


def _check_finite(vector, label):
    bad = np.flatnonzero(~np.isfinite(vector))
    if bad.size:
        raise ValueError(f"non-finite {label} at row {bad[0]}")


class _Poisson1D:
    """Fixed coefficients and DOFs for evaluations at different potentials."""

    def __init__(self, phi, epsilon, rho, boundary, mode):
        _check_field(phi, "vertex", "unknown", "V")
        _check_field(epsilon, "edge", "parameter", "F/m")
        _check_field(rho, "vertex", "parameter", "C/m^3")
        self.dofs = DofMap((phi, epsilon, rho))
        self.name = phi.name
        self.mesh = phi.mesh
        self.boundary = _boundary_values(boundary)
        if not isinstance(mode, str) or mode not in ("analytic", "dense", "sparse"):
            raise ValueError("mode must be 'analytic', 'dense' or 'sparse'")
        self.context = None if mode == "analytic" else ADContext(mode, 2 if mode == "dense" else 0)

        self.weights = []
        for edge, (eps, h) in enumerate(zip(epsilon.values, self.mesh.edge_lengths)):
            g = float(eps) / h
            if not isfinite(g) or g <= 0:
                raise ValueError(f"{epsilon.name}/h must be finite and positive at edge {edge}")
            self.weights.append(g)
        with np.errstate(over="ignore"):
            self.source = -rho.values * self.mesh.control_lengths
        _check_finite(self.source, f"integrated {rho.name}")

    def balance(self, values):
        """Flux difference minus integrated charge, before contact conditions."""
        a = Assembly(self.dofs.size)
        adapter = ADAdapter(a)
        for edge, g in enumerate(self.weights):
            ends = self.mesh.edge_vertices(edge)
            columns = self.dofs.local((self.name, v) for v in ends)
            i, j = columns
            left, right = float(values[i]), float(values[j])
            if self.context is None:
                flux = g * (left - right)
                if not isfinite(flux):
                    raise ValueError(f"non-finite flux at edge {edge}")
                a.add_block(columns, columns, [flux, -flux], [[g, -g], [-g, g]])
            else:
                dense = self.context.mode == "dense"
                seeds = (0, 1) if dense else columns
                mapping = columns if dense else None
                u = self.context.Var(left, seeds[0])
                v = self.context.Var(right, seeds[1])
                flux = g * (u - v)
                if not isfinite(flux.getVal()):
                    raise ValueError(f"non-finite flux at edge {edge}")
                adapter.add_ad(i, flux, mapping)
                adapter.add_ad(j, -flux, mapping)

        n = self.dofs.size
        a.add_block(range(n), (), self.source, np.empty((n, 0)))
        return a.finish()

    def assemble(self, values):
        residual, jacobian = self.balance(values)
        # Replace rows only. Interior equations still depend on the endpoint DOFs.
        jacobian = jacobian.tolil()
        for row, voltage in zip((0, self.dofs.size - 1), self.boundary):
            residual[row] = float(values[row]) - voltage
            jacobian.rows[row] = [row]
            jacobian.data[row] = [1.0]
        _check_finite(residual, "Dirichlet residual")
        return residual, jacobian.tocsr()

    def verify(self, candidate):
        residual, jacobian = self.assemble(candidate)
        # At zero potential all fluxes vanish. Only charge and contacts remain.
        constant = self.source.copy()
        constant[0], constant[-1] = (-v for v in self.boundary)
        with np.errstate(over="ignore"):
            scale = np.abs(constant) + abs(jacobian) @ np.abs(candidate)
        _check_finite(scale, "residual scale")
        tolerance = 1e-12 + 1e-10 * scale
        bad = np.flatnonzero(np.abs(residual) > tolerance)
        if bad.size:
            i = bad[0]
            unit = "V" if i in (0, self.dofs.size - 1) else "C/m^2"
            raise ValueError(
                f"{self.name} residual at row {i} is {residual[i]} {unit}, "
                f"outside ±{tolerance[i]} {unit}"
            )
        return residual


def assemble_poisson(
    phi: Field, epsilon: Field, rho: Field, boundary, *, mode: str
) -> tuple[np.ndarray, csr_matrix]:
    """Return R and dR/dφ without modifying fields. Endpoint rows are in V.

    Interior rows measure C/m². Supply (left, right) voltages and explicitly
    choose 'analytic', 'dense' or 'sparse' for the Jacobian.
    """
    problem = _Poisson1D(phi, epsilon, rho, boundary, mode)
    return problem.assemble(phi.values)


def solve_poisson(
    phi: Field, epsilon: Field, rho: Field, boundary, *, mode: str,
    linear_solver: LinearSolver | None = None,
) -> np.ndarray:
    """Apply one linear correction to phi and return the recomputed residual.

    Inputs and units follow assemble_poisson. No field is written unless the
    candidate passes the residual check separately at every vertex.
    """
    problem = _Poisson1D(phi, epsilon, rho, boundary, mode)
    residual, jacobian = problem.assemble(phi.values)
    with solver_trial(linear_solver):
        try:
            delta = solve_linear(jacobian, -residual, solver=linear_solver)
        except LinearSolveError as exc:
            raise ValueError(f"{exc} in Poisson system for {phi.name}") from exc
        with np.errstate(over="ignore"):
            candidate = phi.values + delta
        _check_finite(candidate, phi.name)
        updated_residual = problem.verify(candidate)
        phi.assign(candidate)
        return updated_residual

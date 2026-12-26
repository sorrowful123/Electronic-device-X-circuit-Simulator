"""Damped steady-state solves for the one-dimensional PN junction."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags

from assembly import LinearSolveError, LinearSolver, solve_linear, solver_trial

from .pn import EPS, NI, Q, VT


@dataclass(frozen=True)
class OperatingPoint:
    bias: float
    iterations: int
    residual: float
    update: float
    state: np.ndarray
    psi: np.ndarray
    n: np.ndarray
    p: np.ndarray
    recombination: np.ndarray
    field: np.ndarray
    jn: np.ndarray
    jp: np.ndarray

    @property
    def density(self):
        return float(self.jn[0] + self.jp[0])

    @property
    def spread(self):
        return float(np.ptp(self.jn + self.jp))


class ConvergenceError(RuntimeError):
    """A failed trial never supplies an operating point."""


def _norm(x):
    return float(np.max(abs(x)))


def _newton(initial, residual, jacobian, limit, linear_solver, *, require_step=False):
    state = initial.copy()
    # A new bias predictor can have a tiny scaled residual but unbalanced currents.
    update = np.inf if require_step else 0.
    for k in range(limit+1):
        r = residual(state)
        err = _norm(r)
        if err <= 1e-10 and update <= 1e-8:
            return state, k, err, update
        if k == limit:
            break
        matrix = jacobian(state)
        try:
            step = solve_linear(matrix, -r, solver=linear_solver)
        except LinearSolveError as exc:
            raise ConvergenceError(f"Newton linear solve failed: {exc}") from exc
        # Once all equations meet tolerance, the maximum can be pinned by
        # Poisson roundoff while a minority-carrier row still improves.
        # Compare both residuals on the SAME local Jacobian scale.
        if err <= 1e-10:
            scale = np.asarray(abs(matrix).sum(axis=1)).ravel()
        for backtrack in range(25):
            delta = step * (0.5**backtrack)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    trial = state + delta
                    candidate = residual(trial)
                    error = _norm(candidate)
            except (OverflowError, FloatingPointError):
                continue
            within = err <= 1e-10 and error <= 1e-10
            if error < err or (within and (not backtrack and _norm(step) <= 1e-8
                                           or _norm(candidate/scale) < _norm(r/scale))):
                state, update = trial, _norm(delta)
                break
        else:
            raise ConvergenceError(f"line search failed after {k} updates, residual {err:g}")
    raise ConvergenceError(f"iteration limit {limit}, residual {err:g}")


def _point(j, bias, state, iterations, residual, update):
    n, p, rate, disp, jn, jp = j.fields(state, bias)
    if not all(np.isfinite(f).all() for f in (n, p, rate, disp, jn, jp)) or min(n.min(), p.min()) <= 0:
        raise ConvergenceError("invalid carrier or field value")
    point = OperatingPoint(bias, iterations, residual, update, state, VT*state[:len(n)],
                           n, p, rate, disp/EPS, jn, jp)
    if point.spread > 1e-7 + 1e-5*_norm(jn+jp):
        raise ConvergenceError(f"current imbalance {point.spread:g} A/m²")
    return point


def equilibrium(junction, *, max_iterations=50, linear_solver: LinearSolver | None = None):
    """At zero bias a = b = 0. Solve Poisson, then check all three equations."""
    j = junction
    g = EPS * VT / j.h / j.charge_scale
    weight = Q * j.dx[1:-1] / j.charge_scale

    def residual(u):
        r = np.empty_like(u)
        r[[0, -1]] = u[[0, -1]] - j.u0
        r[1:-1] = -np.diff(g * np.diff(u)) + weight*(2*NI*np.sinh(u[1:-1])-j.doping[1:-1])
        return r

    def jacobian(u):
        diagonal = g[:-1] + g[1:] + weight*2*NI*np.cosh(u[1:-1])
        return diags([np.r_[-g[:-1], 0.], np.r_[1., diagonal, 1.], np.r_[0., -g[1:]]],
                     [-1, 0, 1], format="csr")

    initial = np.linspace(*j.u0, j.mesh.n_vertices)
    with solver_trial(linear_solver):
        u, count, _, change = _newton(initial, residual, jacobian, max_iterations, linear_solver)
        state = np.r_[u, np.zeros(2*len(u))]
        error = _norm(j.residual(state, 0.))
        if error > 1e-10:
            raise ConvergenceError(f"equilibrium residual {error:g}")
        return _point(j, 0., state, count, error, change)


@dataclass(frozen=True)
class ScanStep:
    bias: float
    point: OperatingPoint | None
    auxiliary: bool = False
    message: str = ""
    retries: tuple[str, ...] = ()


def solve_bias(junction, previous, bias, *, max_iterations=50, linear_solver: LinearSolver | None = None):
    """Predict the applied voltage drop without changing carrier densities."""
    j = junction
    initial = previous.state.copy()
    u, a, b = initial.reshape(3, -1)
    delta = (bias - previous.bias) / VT
    # Approximate where the potential changes from the last converged profile.
    fraction = (u[-1]-u)/(u[-1]-u[0]) if u[-1] != u[0] else np.linspace(1., 0., len(u))
    fraction = np.clip(fraction, 0., 1.)
    u += fraction*delta
    a -= fraction*delta
    b += (fraction - 1.)*delta
    initial.reshape(3, -1)[:, [0, -1]] = j.contacts(bias)
    with solver_trial(linear_solver):
        result = _newton(initial, lambda x: j.residual(x, bias),
                         lambda x: j.assemble(x, bias)[1], max_iterations, linear_solver)
        return _point(j, bias, *result)


def sweep(junction, *, max_iterations=50, linear_solver: LinearSolver | None = None):
    """Follow two arms from equilibrium. Only accepted states seed new solves."""
    if type(max_iterations) is not int or max_iterations < 0:
        raise ValueError("max_iterations must be a non-negative integer")
    failures = (ConvergenceError, FloatingPointError, OverflowError)
    try:
        zero = equilibrium(junction, max_iterations=max_iterations, linear_solver=linear_solver)
        rows = [ScanStep(0., zero)]
    except failures as exc:
        zero = None
        rows = [ScanStep(0., None, message=str(exc))]
    for direction, count in ((-1, 4), (1, 8)):
        last = zero
        for k in range(1, count+1):
            target = direction*k/20
            if last is None:
                rows.append(ScanStep(target, None, message="skipped after failed bias"))
                continue
            candidate = target
            retries = []
            while last.bias != target:
                try:
                    point = solve_bias(junction, last, candidate, max_iterations=max_iterations,
                                       linear_solver=linear_solver)
                except failures as exc:
                    retries.append(f"{candidate:g} V: {exc}")
                    candidate = (candidate + last.bias)*.5
                    if abs(candidate - last.bias) < .0001:
                        rows.append(ScanStep(target, None, message="minimum bias step reached",
                                             retries=tuple(retries)))
                        last = None
                        break
                    continue
                rows.append(ScanStep(candidate, point, candidate != target, retries=tuple(retries)))
                retries = []
                last = point
                candidate = target
    return tuple(rows)

"""Damped steady-state solves for the one-dimensional PN junction."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve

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


def _newton(initial, residual, jacobian, limit):
    state = initial.copy()
    update = 0.
    for k in range(limit+1):
        r = residual(state)
        err = _norm(r)
        if err <= 1e-10 and update <= 1e-8:
            return state, k, err, update
        if k == limit:
            break
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                step = spsolve(jacobian(state), -r)
            except MatrixRankWarning as exc:
                raise ConvergenceError("singular Jacobian") from exc
        if not np.isfinite(step).all():
            raise ConvergenceError("non-finite Newton step")
        if err <= 1e-10 and _norm(step) <= 1e-8:
            return state, k, err, _norm(step)
        for backtrack in range(25):
            delta = step * (0.5**backtrack)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    trial = state + delta
                    error = _norm(residual(trial))
            except (OverflowError, FloatingPointError):
                continue
            if error < err:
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


def equilibrium(junction, *, max_iterations=50):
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
    u, count, _, change = _newton(initial, residual, jacobian, max_iterations)
    state = np.r_[u, np.zeros(2*len(u))]
    error = _norm(j.residual(state, 0.))
    if error > 1e-10:
        raise ConvergenceError(f"equilibrium residual {error:g}")
    return _point(j, 0., state, count, error, change)

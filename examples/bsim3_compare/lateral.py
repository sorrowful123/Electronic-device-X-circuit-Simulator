"""Screened charge sheet. Offline reference for docs/compact-lateral.md."""
from dataclasses import dataclass
from math import exp, expm1

import numpy as np
from scipy.integrate import solve_bvp
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from . import gradual, separated as sep


def _inputs(vg, vd, vb, vs, length):
    hs, hd, delta, k, nu, uc = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)
    y = 2*(k-hs)/((sep.GAMMA**2+4*(k-hs))**.5+sep.GAMMA)
    drop = (delta + sep._d(hs-hd))/nu
    r = gradual.EPS_SI/(sep.COX*length*sep.GAMMA**.5)
    return hs, hd, y, drop, nu, uc, r


def _physical(u, args):
    hs, hd, ys, drop, nu, uc, r = args
    phi, flux, a, _ = u
    y = np.sqrt(ys**2 + drop*phi)
    h = (1-a)*hs+a*hd
    return y, h, flux/(r*y)


def _rhs(u, args):
    _, _, ys, drop, nu, uc, r = args
    phi, flux, a, j = u
    y, h, slope = _physical(u, args)
    e = drop*slope/uc
    return np.array([slope, ((1+sep.GAMMA/(ys+y))*phi-nu*a)/r,
                     (j-h*slope/np.sqrt(1+e*e))/(nu*sep.UT), 0.*j])


def _drain(inputs, shift):
    if shift is None:
        return 1., 1.
    _, hd, _, drop, nu, _, _ = inputs
    if not float(drop) > 0.:
        raise ValueError("Drain perturbation requires positive surface potential drop")
    x = shift/sep.UT
    change = expm1(float(x))
    dh = hd*(change+(1+change)*sep._d(x))
    return 1+shift/drop, 1-dh/(nu*drop)


def _mid(u, f, dt):
    return .5*(u[:, 1:]+u[:, :-1]) + dt/8*(f[:, :-1]-f[:, 1:])


def _residual(t, u, args):
    # Same cubic Lobatto collocation as solve_bvp. No adaptive steps here.
    dt = np.diff(t)
    f = _rhs(u, args)
    fm = _rhs(_mid(u, f, dt), args)
    return np.diff(u, axis=1) - dt/6*(f[:, :-1]+4*fm+f[:, 1:])


def _outputs(t, u, args, length):
    _, _, _, drop, _, uc, r = args
    dt = np.diff(t)
    y, h, _ = _physical(u, args)
    ym, hm, _ = _physical(_mid(u, _rhs(u, args), dt), args)

    def integral(a, mid):
        return (dt @ (a[:-1]+4*mid+a[1:]))/6

    area = length*sep.WIDTH*sep.COX
    mobile = area*integral(h, hm)
    drain = area*integral(t*h, (.5*(t[:-1]+t[1:]))*hm)
    qb = -area*sep.GAMMA*integral(y, ym)
    # Lateral displacement flux is separate from Ward–Dutton mobile charge.
    qd = -drain + area*r*drop*u[1, -1]
    qs = drain-mobile - area*r*drop*u[1, 0]
    current = u[3, 0]*drop/uc*(sep.WIDTH*sep.COX*sep.VSAT)
    return np.array([current, -(qd+qs+qb), qd, qb, qs, mobile])


def _tangents(t, u, args, length):
    """Implicit first derivatives on the converged mesh.

    Complex steps differentiate only the analytic residual and charge
    integrals. Each interval depends on two nodes, so even and odd columns
    of a given state variable can be seeded in two passes.
    """
    n = len(t)
    step = 1e-24
    blocks = np.empty((n-1, 4, 8))
    for variable in range(4):
        for parity in (0, 1):
            z = u.astype(complex)
            z[variable, parity::2] += 1j*step
            d = _residual(t, z, args).imag.T/step
            blocks[parity::2, :, variable] = d[parity::2]
            blocks[1-parity::2, :, variable+4] = d[1-parity::2]
    rows = np.repeat(np.arange(4*(n-1)), 8)
    cols = np.repeat(4*np.arange(n-1), 4)[:, None]+np.arange(8)
    # Last four equations fix normalized potential and charge at S and D.
    matrix = coo_matrix((np.r_[blocks.ravel(), np.ones(4)],
                         (np.r_[rows, 4*n-4:4*n], np.r_[cols.ravel(), 0, 2, 4*n-4, 4*n-2])),
                        shape=(4*n, 4*n)).tocsc()
    # Differentiate six electrical inputs and two drain boundary values.
    count = len(args)-1  # geometry r stays fixed
    seeds = np.zeros((count+2, len(args)), dtype=complex)
    seeds[:count, :count] = 1j*step*np.eye(count)
    rhs = np.zeros((4*n, len(seeds)))
    rhs[-2:, -2:] = np.eye(2)
    for i, seed in enumerate(seeds[:-2]):
        rhs[:-4, i] = -_residual(t, u, args+seed).imag.T.ravel()/step
    du = splu(matrix).solve(rhs).T.reshape(-1, n, 4)
    return np.array([_outputs(t, u+1j*step*change.T, args+seed, length).imag/step
                     for change, seed in zip(du, seeds)]).T


@dataclass(frozen=True)
class Solution:
    current: object
    charges: tuple
    mobile: object
    length: float
    args: np.ndarray
    curve: object
    drain_h: float

    def sample(self, t):
        """Surface potential, h and signed potential gradient at x/L."""
        t = np.asarray(t, dtype=float)
        if not np.all((0 <= t) & (t <= 1)):
            raise ValueError("Require positions within the physical channel")
        y, h, slope = _physical(self.curve(t), self.args)
        # Evaluating the last cubic can round a to 1+ulp. Use the exact
        # prescribed contact values rather than losing subthreshold charge.
        h = np.where(t == 0., self.args[0], np.where(t == 1., self.drain_h, h))
        return y*y, h, self.args[3]*slope/self.length


def solve(vg, vd, vb, vs, *, length, tol=1e-6, drain_shift=None):
    """Keep the original contact conditions unless probing the drain.

    drain_shift is a small potential perturbation in volts at fixed drain
    quasi-Fermi voltage and fixed mobility. Use only around a forward bias.
    """
    inputs = _inputs(vg, vd, vb, vs, length)
    drain = _drain(inputs, drain_shift)

    def contacts(s, d):
        return np.array([s[0], s[2], d[0]-float(drain[0]), d[2]-float(drain[1])])

    args = np.array([float(x) for x in inputs])
    hs, hd, ys, drop, nu, uc, r = args
    t = np.linspace(0., 1., 65)
    y = np.sqrt(ys*ys+drop*t)
    initial = np.array([t, r*y, t, np.full_like(t, (hs+hd)/2+nu*sep.UT)])
    result = solve_bvp(lambda t, u: _rhs(u, args), contacts, t, initial,
                       tol=tol, max_nodes=6000)
    if not result.success:
        raise ArithmeticError(result.message)
    out = _outputs(result.x, result.y, args, length)
    params = inputs[:-1]+drain
    if any(hasattr(x, "getDeriv") for x in params):
        jac = _tangents(result.x, result.y, args, length)
        out = [float(v)+sum(float(c)*sep._d(x) for c, x in zip(row, params))
               for v, row in zip(out, jac)]
    drain_h = hd if drain_shift is None else hd*exp(float(drain_shift)/sep.UT)
    return Solution(out[0], tuple(out[1:5]), out[5], length, args, result.sol, drain_h)

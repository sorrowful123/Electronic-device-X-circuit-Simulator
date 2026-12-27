"""Separated drift/diffusion research example, SI units, terminal order G,D,B,S.

See docs/compact-saturation.md (353–356). Fixed parameters, uniform body,
secant slope and D-Avg. No empirical output multiplier. Scalar floats or
first-order project dual numbers only. This is separate from model.dc.
"""
from dataclasses import dataclass
from math import asinh, exp, expm1, hypot, isfinite, log1p, sqrt, tanh

import numpy as np

from . import body
from .compare import COX, UT
from .reference import WIDTH

PSI = .90
N = 1.3327610371
GAMMA = 2*(N-1)*sqrt(PSI)
VSAT = 67543.486


@dataclass(frozen=True)
class Transport:
    """The primal p values from the final current step are reused for charges."""

    id: object
    j: object
    hs: object
    hd: object
    b: object
    k: object
    length: float
    iterations: int
    ps: float
    pd: float


def _d(x):
    """Zero primal, unchanged first derivatives for implicit differentiation."""
    return x - float(x)


def _end(y, h, k, v, ut=UT):
    n = 1 + GAMMA/(2*y)
    den = h + n*ut
    dy = (ut*_d(k) + h*_d(v))/(2*y*den)
    dh = (h/den)*(_d(k) - n*_d(v))
    return y + dy, h + dh


def _average(k, ys, yd, ut=UT):
    # Three Gauss points integrate the polynomial in sqrt(psi) exactly.
    num = den = 0.
    for t, weight in ((.5-sqrt(.15), 5), (.5, 8), (.5+sqrt(.15), 5)):
        y = (1-t)*ys + t*yd
        h = k - y*(y + GAMMA)
        jac = weight*(2*y*(h + ut) + GAMMA*ut)
        num += jac*(GAMMA*y + .5*h)
        den += jac
    return num/den


def _p(h, b, j):
    """Solve (353) from its upper bound, keeping p positive at zero field."""
    p = h + b
    for _ in range(32):
        r = hypot(p, j)
        residual = p - b - h*(p/r)
        if abs(residual) <= 1e-14*p:
            return p, r
        p -= residual/(1 - (h/r)*(j/r)**2)
    raise ArithmeticError("Local transport did not converge")


def _area(hs, hd, delta, b, j):
    """Integral of p dh and its j and b partials at fixed endpoint charges."""
    ps, rs = _p(hs, b, j)
    pd, rd = _p(hd, b, j)
    # Rationalized differences in (355) also work for sub-ulp drain bias.
    dp = .5*delta*(ps/rs + pd/rd)/(
        1 - .5*(hs+hd)*j*j*(ps+pd)/(rs*rd*(ps*rd + pd*rs)))
    dr = dp*(ps + pd)/(rs + rd)
    log_ratio = log1p((dp + dr)/(pd + rd))
    a = asinh(j*dr/(ps*pd))
    area = .5*(dp*rs + pd*dr - j*j*log_ratio) + b*j*a
    return area, b*a - j*log_ratio, dr + j*a, ps, pd


def _current(hs, hd, delta, b, u):
    """Solve (354) on the positive half, then lift (356) to either AD mode."""
    if delta < 0:
        j, count, pd, ps = _current(hd, hs, -delta, b, u)
        return -j, count, ps, pd
    s, d, thermal, scale = map(float, (hs, hd, b, u))
    lo = 0.
    hi = j = delta*(.5*(s+d) + thermal)/scale
    previous = float("inf")
    for count in range(1, 65):
        area, aj, ab, ps, pd = _area(s, d, delta, thermal, j)
        res = area - scale*j
        if abs(res) <= 4e-14*max(abs(area), scale*j):
            dj = (ps*_d(hs) - pd*_d(hd) + ab*_d(b) - j*_d(u))/(scale - aj)
            return j + dj, count, ps, pd
        if res > 0:
            lo = j
        else:
            hi = j
        step = j + res/(scale - aj)
        if not lo < step < hi or abs(res) > .5*previous:
            step = .5*(lo + hi)
        previous = abs(res)
        j = step
    raise ArithmeticError("Channel current did not converge")


def _inputs(vg, vd, vb, vs, length, vsat, *, ut=UT, mobility=.0662325092,
            reference=.8405846781, dibl=1.):
    """Common electrostatics, signed charge difference and D-Avg for both slopes."""
    if not (0 < length < float("inf") and 0 < vsat < float("inf")):
        raise ValueError("Require finite positive length and saturation velocity")
    if not all(isfinite(float(x)) for x in (vg, vd, vb, vs)):
        raise ValueError("Require finite terminal voltages")
    length_um = length*1e6
    rho = exp(-.5*length_um/.085292860567)
    vds = vd - vs
    w = vds*vds/((vds*vds + .025**2)**.5 + .025)
    gate = (vg - vb - reference - .0822180697*(1/length_um - 1)
            + (rho + 2*rho*rho)*(.3965381452 + .0732483490*dibl*w))
    k = gate + PSI + GAMMA*sqrt(PSI) + N*ut
    v = np.array([float(vs - vb), float(vd - vb)])
    y, h, z = body._ends(float(k), v, PSI, GAMMA, ut, N*ut)
    ys, hs = _end(float(y[0]), float(h[0]), k, vs - vb, ut)
    yd, hd = _end(float(y[1]), float(h[1]), k, vd - vb, ut)
    nu = 1 + GAMMA/(ys + yd)
    uc = vsat*length*(1 + .7048746518*_average(k, ys, yd, ut))/mobility
    # Logarithmic mean for the primal hs-hd only. The derivative uses (356).
    x = .5*float(z[0] - z[1])
    lm = .5*float(h.sum())*(tanh(x)/x if x else 1.)
    delta = float(vds)*lm/(ut + lm/float(nu))
    return hs, hd, delta, k, nu, uc


def transport(vg, vd, vb, vs, *, length=4.7e-6, vsat=VSAT):
    """Return the current and the channel state required by the charge model."""
    hs, hd, delta, k, nu, uc = _inputs(vg, vd, vb, vs, length, vsat)
    b = nu*UT
    j, count, ps, pd = _current(hs, hd, delta, b, nu*uc)
    return Transport(WIDTH*COX*vsat*j, j, hs, hd, b, k, length, count, ps, pd)


def _quadrature(order):
    """Gauss weights and the integral of the interpolant up to each node."""
    from numpy.polynomial.legendre import leggauss, legvander

    x, weights = leggauss(order)
    t = (x + 1)/2
    leg = legvander(x, order)
    # The column weights are already included in the local masses below.
    prefix = t[:, None] + .5*(leg[:, 2:] - leg[:, :-2]) @ leg[:, 1:order].T
    return list(zip(t.tolist(), (weights/2).tolist())), prefix


_RULE = _quadrature(24)


def _log_p(h, b, j, p):
    """Use (402) for the implicit first differential of ell = log(p/b)."""
    h0, b0, j0 = map(float, (h, b, j))
    r = hypot(p, j0)
    ell = log1p(h0*p/(b0*r))
    w = (p**3 + b0*j0*j0)/r
    return ell + (p/w)*(_d(h) - (h0/r**2)*((p*p/b0)*_d(b) + j0*_d(j)))


def _drain_moment(mass, mobile, prefix):
    # mobile.T @ prefix @ mass. Apply the product rule so only two matrix
    # products of floats are needed, even when the inputs carry derivatives.
    x = prefix @ np.asarray(mass, dtype=float)
    y = prefix.T @ np.asarray(mobile, dtype=float)
    return sum(float(a)*m + float(c)*_d(w)
               for a, m, c, w in zip(x, mobile, y, mass))


def charges(state):
    """Intrinsic quasi-static (Qg, Qd, Qb, Qs) in C, including depletion."""
    b, j = state.b, state.j
    start = _log_p(state.hs, b, j, state.ps)
    end = _log_p(state.hd, b, j, state.pd)
    nodes, prefix = _RULE
    mass, mobile = [], []
    bulk = 0.
    for t, weight in nodes:
        ell = (1-t)*start + t*end
        z = expm1(float(ell)) + exp(float(ell))*_d(ell)
        p = b*(1 + z)
        r = (p*p + j*j)**.5
        h = r*z/(1 + z)
        a = state.k - h
        y = 2*a/((GAMMA**2 + 4*a)**.5 + GAMMA)
        m = weight*(p*p*p + b*j*j)/r
        mass.append(m)
        mobile.append(m*h)
        bulk += m*GAMMA*y

    norm = sum(mass)
    scale = -state.length*WIDTH*COX/norm
    qd = scale*_drain_moment(mass, mobile, prefix)/norm
    qs = scale*sum(mobile) - qd
    qb = scale*bulk
    return -(qd + qb + qs), qd, qb, qs

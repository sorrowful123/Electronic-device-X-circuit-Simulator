"""Local depletion slope reference for the isolated separated-transport study.

Integrate along the inversion charge, including its effect on the position
used by Ward–Dutton. Same endpoints, D-Avg, temperature and F=1 as separated.
See docs/compact-local-slope.md and docs/compact-quadrature.md. SI units,
first-order terminal derivatives.
"""
from functools import lru_cache

import numpy as np

from . import separated as sep


@lru_cache(maxsize=8)
def _rule(order):
    nodes, prefix = sep._quadrature(order)
    t, a = np.asarray(nodes).T
    return t, a, prefix


def _weights(h, n, j):
    """Vectorized (353) and partials of w=p/n with respect to h, n and j."""
    b = n*sep.UT
    p = h + b
    for _ in range(32):
        r = np.hypot(p, j)
        residual = p - b - h*(p/r)
        dp = 1 - (h/r)*(j/r)**2
        if np.all(abs(residual) <= 1e-14*p):
            w = p/n
            wh = (p/r)/(n*dp)
            wn = (sep.UT/dp - w)/n
            wj = -wh*(h/r)*(j/r)
            return w, wh, wn, wj
        p -= residual/dp
    raise ArithmeticError("Local transport did not converge")


def _solve(h, n, delta, uc, a):
    """Signed current with the linear-drift bound and a safeguarded Newton step."""
    j = delta*(a @ (sep.UT + h/n))/uc
    lo, hi = min(0., j), max(0., j)
    previous = np.inf
    for count in range(1, 65):
        w, wh, wn, wj = _weights(h, n, j)
        area = delta*(a @ w)
        res = area - uc*j
        den = uc - delta*(a @ wj)
        if abs(res) <= 4e-14*max(abs(area), abs(uc*j)):
            return j, den, count, w, wh, wn, wj
        if res > 0:
            lo = j
        else:
            hi = j
        step = j + res/den
        j = step if lo < step < hi and abs(res) <= .5*previous else .5*(lo + hi)
        previous = abs(res)
    raise ArithmeticError("Local-slope current did not converge")


def _coupled(h, n, delta, uc, a, j, p):
    """Eliminate the diagonal p block of a simultaneous Newton step.

    The secant prediction seeds the iteration. Reject a nonpositive local
    derivative or a nonphysical step and restart on the same grid with _solve.
    """
    b = n*sep.UT
    for count in range(1, 9):
        r = np.hypot(p, j)
        pr = p/r
        f = p - b - h*pr
        dp = 1 - (h/r)*(j/r)**2
        if np.min(dp) <= 0:
            break
        w = p/n
        wh = pr/(n*dp)
        wj = -wh*(h/r)*(j/r)
        den = uc - delta*(a @ wj)
        area = delta*(a @ w)
        res = area - uc*j
        if abs(res) <= 4e-14*max(abs(area), abs(uc*j)) and np.all(abs(f) <= 1e-14*p):
            wn = (sep.UT/dp - w)/n
            return j, den, count, w, wh, wn, wj
        # For fixed j the correction is -f/dp. A change in j contributes
        # n*wj*dj, so elimination only needs a single scalar division.
        correction = f/dp
        dj = (res - delta*(a @ (correction/n)))/den
        p = p - correction + (n*wj)*dj
        j += dj
        if np.min(p) <= 0 or j*delta < 0:
            break

    j, den, extra, *weights = _solve(h, n, delta, uc, a)
    return j, den, count+extra, *weights


def evaluate(vg, vd, vb, vs, *, length=4.7e-6, order=96, secant=False):
    """Return I, (Qg, Qd, Qb, Qs) and the number of current residual evaluations.

    secant=True is a control using the same quadrature with n held at nu.
    """
    return _evaluate(vg, vd, vb, vs, length, order, secant, mapped=False, dc_only=False)


def reduced(vg, vd, vb, vs, *, length=4.7e-6, order=32):
    """Return I, (Qg, Qd, Qb, Qs) and local iterations, excluding the predictor."""
    return _evaluate(vg, vd, vb, vs, length, order, False, mapped=True, dc_only=False)


def dc(vg, vd, vb, vs, *, length=4.7e-6, order=None, mapped=True):
    """Local current only, including slopes when passed terminal duals.

    Use the 32-node mapped rule, or the original 96-node rule for comparison.
    """
    if order is None:
        order = 32 if mapped else 96
    return _evaluate(vg, vd, vb, vs, length, order, False, mapped=mapped, dc_only=True)


def _map(t, a, hs, hd, delta, nu, uc):
    """Logarithmic coordinate from the secant solution, with a positive Jacobian."""
    b = nu*sep.UT
    j0, _, ps, pd = sep._current(hs, hd, delta, b, nu*uc)
    start = sep._log_p(hs, b, j0, ps)
    end = sep._log_p(hd, b, j0, pd)
    ell = (1-t)*start + t*end
    p = b*np.exp(ell)
    r = np.hypot(p, j0)
    h = -r*np.expm1(-ell)
    # dh/dell is positive. Normalize before using the physical weight p/n.
    weights = a*(p*p + (b/p)*j0*j0)/r
    return h, weights/weights.sum(), j0, p


def _evaluate(vg, vd, vb, vs, length, order, secant, *, mapped, dc_only):
    hs, hd, delta, k, nu, uc = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)
    t, a, prefix = _rule(order)
    if mapped:
        h, a, j0, p0 = _map(t, a, float(hs), float(hd), delta, float(nu), float(uc))
    else:
        h = (1-t)*float(hs) + t*float(hd)
    v = float(k) - h
    y = 2*v/(np.sqrt(sep.GAMMA**2 + 4*v) + sep.GAMMA)
    n = np.full_like(h, float(nu)) if secant else 1 + sep.GAMMA/(2*y)
    if mapped:
        result = _coupled(h, n, delta, float(uc), a, j0, p0)
    else:
        result = _solve(h, n, delta, float(uc), a)
    j, den, count, w, wh, wn, wj = result
    factor = sep.WIDTH*sep.COX*sep.VSAT
    if dc_only and all(isinstance(x, (int, float, np.floating)) for x in (vg, vd, vb, vs)):
        return float(factor*j)
    if mapped:
        # Differentiate (405) at fixed fractional h before quadrature.
        # Recover that coordinate by integrating normalized dh.
        t = prefix @ a

    # The secant control takes nu from the same endpoint duals as separated.
    # Holding j fixed first avoids differentiating through the Newton steps.
    inputs = (hs, hd, k, uc, nu)
    ds, dd, dk, du, dnu = np.eye(len(inputs))
    dh = (1-t[:, None])*ds + t[:, None]*dd
    dy = (dk - dh)/(2*y + sep.GAMMA)[:, None]
    dn = dnu if secant else (-.5*sep.GAMMA/y**2)[:, None]*dy
    dw = wh[:, None]*dh + wn[:, None]*dn
    norm = a @ w
    dj = (norm*(ds - dd) + delta*(a @ dw) - j*du)/den

    def lift(value, grad):
        return float(value) + sum(float(c)*sep._d(z) for c, z in zip(grad, inputs))

    current = factor*lift(j, dj)
    if dc_only:
        return current
    dw += wj[:, None]*dj

    # Normalized masses integrate d(x/L), even when the two endpoints coincide.
    mass = a*w/norm
    dm = (a[:, None]*dw - mass[:, None]*(a @ dw))/norm
    x = prefix @ mass
    dx = prefix @ dm
    mobile = mass*h
    dmobile = dm*h[:, None] + mass[:, None]*dh

    scale = -length*sep.WIDTH*sep.COX
    qd = scale*lift(x @ mobile, x @ dmobile + mobile @ dx)
    qs = scale*lift(mobile.sum(), dmobile.sum(axis=0)) - qd
    qb = scale*sep.GAMMA*lift(mass @ y, mass @ dy + y @ dm)
    return current, (-(qd + qb + qs), qd, qb, qs), count

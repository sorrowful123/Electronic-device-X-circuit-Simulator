"""Local depletion slope reference for the isolated separated-transport study.

Integrate along the inversion charge, including its effect on the position
used by Ward–Dutton. Same endpoints, D-Avg, temperature and F=1 as separated.
See docs/compact-local-slope.md. SI units, first-order terminal derivatives.
"""
from functools import lru_cache

import numpy as np

from . import separated as sep


@lru_cache(maxsize=4)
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


def evaluate(vg, vd, vb, vs, *, length=4.7e-6, order=96, secant=False):
    """Return I, (Qg, Qd, Qb, Qs) and the number of current residual evaluations.

    secant=True is a control using the same quadrature with n held at nu.
    """
    hs, hd, delta, k, nu, uc = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)
    t, a, prefix = _rule(order)
    h = (1-t)*float(hs) + t*float(hd)
    v = float(k) - h
    y = 2*v/(np.sqrt(sep.GAMMA**2 + 4*v) + sep.GAMMA)
    n = np.full_like(h, float(nu)) if secant else 1 + sep.GAMMA/(2*y)
    j, den, count, w, wh, wn, wj = _solve(h, n, delta, float(uc), a)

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
    dw += wj[:, None]*dj

    # Normalized masses integrate d(x/L), even when the two endpoints coincide.
    mass = a*w/norm
    dm = (a[:, None]*dw - mass[:, None]*(a @ dw))/norm
    x = prefix @ mass
    dx = prefix @ dm
    mobile = mass*h
    dmobile = dm*h[:, None] + mass[:, None]*dh

    def lift(value, grad):
        # Apply the chain rule to the endpoint and mobility duals.
        return float(value) + sum(float(c)*sep._d(z) for c, z in zip(grad, inputs))

    current = sep.WIDTH*sep.COX*sep.VSAT*lift(j, dj)
    scale = -length*sep.WIDTH*sep.COX
    qd = scale*lift(x @ mobile, x @ dmobile + mobile @ dx)
    qs = scale*lift(mobile.sum(), dmobile.sum(axis=0)) - qd
    qb = scale*sep.GAMMA*lift(mass @ y, mass @ dy + y @ dm)
    return current, (-(qd + qb + qs), qd, qb, qs), count

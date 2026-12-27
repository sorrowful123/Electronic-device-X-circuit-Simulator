"""Local depletion slope reference for the isolated separated-transport study.

Integrate along the inversion charge, including its effect on the position
used by Ward–Dutton. Same endpoints, D-Avg, temperature and F=1 as separated.
See docs/compact-local-slope.md and docs/compact-quadrature.md. SI units,
first-order terminal derivatives. The optional rho_d is D(infinity)/D(0)
in the sensitivity experiment (359). See docs/compact-diffusion.md.
"""
from functools import lru_cache

import numpy as np

from . import separated as sep


@lru_cache(maxsize=8)
def _rule(order):
    nodes, prefix = sep._quadrature(order)
    t, a = np.asarray(nodes).T
    return t, a, prefix


def _transport_terms(h, n, rho_d):
    """(359) shifts the transport law only. h is still the physical charge."""
    b = n*sep.UT
    if rho_d == 1.:
        return h, b
    return h + (1-rho_d)*b, rho_d*b


def _w_n(w, pr, dp, n, rho_d):
    # Both shifted terms depend on the depletion slope n at fixed h and j.
    thermal = sep.UT if rho_d == 1. else sep.UT*(rho_d + (1-rho_d)*pr)
    return (thermal/dp - w)/n


def _weights(h, n, j, rho_d=1.):
    """Vectorized (353) and partials of w=p/n with respect to h, n and j."""
    h, b = _transport_terms(h, n, rho_d)
    p = h + b
    for _ in range(32):
        r = np.hypot(p, j)
        residual = p - b - h*(p/r)
        dp = 1 - (h/r)*(j/r)**2
        if np.all(abs(residual) <= 1e-14*p):
            w = p/n
            wh = (p/r)/(n*dp)
            wn = _w_n(w, p/r, dp, n, rho_d)
            wj = -wh*(h/r)*(j/r)
            return w, wh, wn, wj
        p -= residual/dp
    raise ArithmeticError("Local transport did not converge")


def _solve(h, n, delta, uc, a, rho_d=1.):
    """Signed current with the linear-drift bound and a safeguarded Newton step."""
    j = delta*(a @ (sep.UT + h/n))/uc
    lo, hi = min(0., j), max(0., j)
    previous = np.inf
    for count in range(1, 65):
        w, wh, wn, wj = _weights(h, n, j, rho_d)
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


def _coupled(h, n, delta, uc, a, j, p, rho_d=1.):
    """Eliminate the diagonal p block of a simultaneous Newton step.

    The secant prediction seeds the iteration. Reject a nonpositive local
    derivative or a nonphysical step and restart on the same grid with _solve.
    """
    transport_h, b = _transport_terms(h, n, rho_d)
    for count in range(1, 9):
        r = np.hypot(p, j)
        pr = p/r
        f = p - b - transport_h*pr
        dp = 1 - (transport_h/r)*(j/r)**2
        if np.min(dp) <= 0:
            break
        w = p/n
        wh = pr/(n*dp)
        wj = -wh*(transport_h/r)*(j/r)
        den = uc - delta*(a @ wj)
        area = delta*(a @ w)
        res = area - uc*j
        if abs(res) <= 4e-14*max(abs(area), abs(uc*j)) and np.all(abs(f) <= 1e-14*p):
            wn = _w_n(w, pr, dp, n, rho_d)
            return j, den, count, w, wh, wn, wj
        # For fixed j the correction is -f/dp. A change in j contributes
        # n*wj*dj, so elimination only needs a single scalar division.
        correction = f/dp
        dj = (res - delta*(a @ (correction/n)))/den
        p = p - correction + (n*wj)*dj
        j += dj
        if np.min(p) <= 0 or j*delta < 0:
            break

    j, den, extra, *weights = _solve(h, n, delta, uc, a, rho_d)
    return j, den, count+extra, *weights


def evaluate(vg, vd, vb, vs, *, length=4.7e-6, order=None, secant=False, rho_d=1.):
    """Return I, (Qg, Qd, Qb, Qs) and the number of current residual evaluations.

    secant=True is a control using the same quadrature with n held at nu.
    Defaults to 96 nodes at rho_d=1 and 384 for field-dependent diffusion.
    """
    return _evaluate(vg, vd, vb, vs, length, order, secant, rho_d, mapped=False, dc_only=False)


def reduced(vg, vd, vb, vs, *, length=4.7e-6, order=None, rho_d=1.):
    """Return I, (Qg, Qd, Qb, Qs) and local iterations, excluding the predictor.

    Defaults to 32 nodes at rho_d=1 and 48 for field-dependent diffusion.
    """
    return _evaluate(vg, vd, vb, vs, length, order, False, rho_d, mapped=True, dc_only=False)


def dc(vg, vd, vb, vs, *, length=4.7e-6, order=None, mapped=True, rho_d=1.):
    """Local current only, including slopes when passed terminal duals.

    Uses the same quadrature as reduced or, for mapped=False, evaluate.
    """
    return _evaluate(vg, vd, vb, vs, length, order, False, rho_d, mapped=mapped, dc_only=True)


def _map(t, a, hs, hd, delta, nu, uc, rho_d=1.):
    """Return the *transport* charge and normalized weights of the secant map."""
    hs, b = _transport_terms(hs, nu, rho_d)
    hd, _ = _transport_terms(hd, nu, rho_d)
    j0, _, ps, pd = sep._current(hs, hd, delta, b, nu*uc)
    start = sep._log_p(hs, b, j0, ps)
    end = sep._log_p(hd, b, j0, pd)
    ell = (1-t)*start + t*end
    p = b*np.exp(ell)
    r = np.hypot(p, j0)
    transport_h = -r*np.expm1(-ell)
    # dh/dell is positive. Normalize before using the physical weight p/n.
    weights = a*(p*p + (b/p)*j0*j0)/r
    return transport_h, weights/weights.sum(), j0, p


def _evaluate(vg, vd, vb, vs, length, order, secant, rho_d, *, mapped, dc_only):
    if not 0 < rho_d <= 1:
        raise ValueError("Require 0 < rho_d <= 1 for monotone field transport")
    if order is None:
        # Fixed per experiment, never switched by bias during Newton.
        orders = (32, 96) if rho_d == 1. else (48, 384)
        order = orders[0] if mapped else orders[1]
    inputs = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)
    return _channel(inputs, length, order, secant, rho_d, mapped=mapped, dc_only=dc_only)


def _channel(inputs, length, order, secant, rho_d, *, mapped, dc_only, thermal_ratio=1.):
    """Solve one active interval with the supplied electrostatics and E_c L."""
    hs, hd, delta, k, nu, uc = inputs
    # On the direct grid, replacing n by n*T/T0 keeps n*UT physical.
    # The weights p/n and Uc must both acquire the inverse factor.
    if thermal_ratio != 1.:
        if mapped:
            raise ValueError("Temperature scaling requires the direct charge grid")
        uc = uc/thermal_ratio
    t, a, prefix = _rule(order)
    if mapped:
        transport_h, a, j0, p0 = _map(t, a, float(hs), float(hd), delta,
                                       float(nu), float(uc), rho_d)
        if rho_d == 1.:
            h = transport_h
        else:
            # The shift in (359) belongs only to transport. Subtracting it
            # from the inverse map can erase weak-inversion charge entirely.
            t = prefix @ a
            h = (1-t)*float(hs) + t*float(hd)
    else:
        h = (1-t)*float(hs) + t*float(hd)
    v = float(k) - h
    y = 2*v/(np.sqrt(sep.GAMMA**2 + 4*v) + sep.GAMMA)
    n = np.full_like(h, float(nu)) if secant else 1 + sep.GAMMA/(2*y)
    n *= thermal_ratio
    if mapped:
        result = _coupled(h, n, delta, float(uc), a, j0, p0, rho_d)
    else:
        result = _solve(h, n, delta, float(uc), a, rho_d)
    j, den, count, w, wh, wn, wj = result
    factor = sep.WIDTH*sep.COX*sep.VSAT
    if dc_only and all(isinstance(x, (int, float, np.floating)) for x in inputs):
        return float(factor*j)
    if mapped and rho_d == 1.:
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
    dw = wh[:, None]*dh + wn[:, None]*(thermal_ratio*dn)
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

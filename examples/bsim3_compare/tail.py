"""Offline matched collection region, SI, G,D,B,S. See docs/compact-tail.md.

The caller supplies the fractional length. This is a local experiment, not a
law for switching regions or an extra output multiplier in the fast model.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import brentq

from ADEngine import ADContext
from . import clm, gradual, local_slope as local, separated as sep


@dataclass(frozen=True)
class Result:
    current: object
    charges: tuple
    hx: object
    field: object  # d(psi)/dx at X, in the conducting orientation
    pivot: float  # derivative of the matching residual with respect to hx


def _root_y(k, h):
    z = k-h
    return 2*z/((sep.GAMMA**2+4*z)**.5+sep.GAMMA)


def _integrals(args, curvature, rule, charges):
    """Integrate backwards from the drain. No exponent grows as exp(B)."""
    z, hd, k, uc, j, g, u = args
    t, weights, _ = rule
    y = _root_y(k, hd+z)
    yd = _root_y(k, hd)
    # psi_X - psi_d0, including arbitrarily small shifts.
    shift = -z/(1+sep.GAMMA/(y+yd))
    drop = u*(g+.5*curvature*u)
    scale = j*uc*u/sep.UT

    def primitive(t):
        # Integral of g*beta/UT using a rationalized difference of roots.
        end = g+curvature*u*t
        return (u*t*(g+end)/sep.UT
                /(np.sqrt(1+(g/uc)**2)+np.sqrt(1+(end/uc)**2)))

    b = primitive(t)
    exponent = (shift+drop)/sep.UT-primitive(1.)
    # Scale the equation by 2/(1+exp(exponent)). The common real shift
    # cancels algebraically, including in the complex-step derivatives.
    shift_exp = .5*abs(exponent.real)
    lo = np.exp(-.5*exponent-shift_exp)
    hi = np.exp(.5*exponent-shift_exp)
    residual = (2*lo/(lo+hi)*(z-scale*(weights @ np.exp(-b)))
                - 2*hd*np.tanh(.5*exponent))
    if not charges:
        return np.array([residual])

    # The second Gauss rule runs from each tail point to the drain.
    nodes = t[:, None]+(1-t[:, None])*t
    back = (1-t)*(np.exp(b[:, None]-primitive(nodes)) @ weights)
    h = np.exp(np.log(hd)+exponent+b)+scale*back
    psi = y*y+u*t*(g+.5*curvature*u*t)
    qg = u*(weights @ (k-psi))
    qb = -u*sep.GAMMA*(weights @ np.sqrt(psi))
    qs = -u*u*(weights @ ((1-t)*h))
    return np.array([residual, qg, qb, qs])


def _tail(args, curvature, rule, charges):
    """Complex-step partials of the smooth tail integrals, not of the root finder."""
    a = np.array(list(map(float, args)))
    out = _integrals(a, curvature, rule, charges)
    values = list(map(float, out))
    for i, arg in enumerate(args):
        if hasattr(arg, "getDeriv"):
            seed = a.astype(complex)
            seed[i] += 1j*1e-24
            partial = _integrals(seed, curvature, rule, charges).imag/1e-24
            values = [v+float(d)*sep._d(arg) for v, d in zip(values, partial)]
    return values


def probe(vg, vd, vb, vs, *, length, fraction, curvature=gradual.CURVATURE,
          order=128, tail_order=24):
    """Prescribe a short tail at the higher-potential end of an NMOS.

    curvature is the trial d²psi/dx² in V/m². Require a forward-current
    bracket and a regular local root. At zero bias only zero length is used.
    """
    reverse = float(vd) < float(vs)
    if reverse:
        vd, vs = vs, vd
    u = float(fraction)
    if not 0. <= u < 1. or not isfinite(curvature) or curvature < 0.:
        raise ValueError("Require 0 <= fraction < 1 and finite nonnegative curvature")
    inputs = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)
    base = tuple(map(float, inputs))
    a = curvature*length**2
    if any(not isinstance(n, (int, np.integer)) or n < 2 for n in (order, tail_order)):
        raise ValueError("Require at least two Gauss points in each interval")
    rule = local._rule(tail_order)

    def state(z, params, part, charges=False):
        hs, hd, delta, k, nu, uc = params
        hx = hd+z
        core = (hs, hx, delta-float(z), k, nu, uc*(1-part))
        result = local._channel(core, length*(1-part), order, False, 1.,
                                mapped=False, dc_only=not charges)
        i = result[0] if charges else result
        j = i/(sep.WIDTH*sep.COX*sep.VSAT)
        n = 1+sep.GAMMA/(2*_root_y(k, hx))
        g = clm._field(hx, n, j, uc)
        moments = _tail((z, hd, k, uc, j, g, part), a, rule, charges)
        if not charges:
            return moments[0]
        _, qg, qb, qs = moments
        _, (gate, drain, body, source), _ = result
        scale = length*sep.WIDTH*sep.COX
        gate += scale*qg
        body += scale*qb
        source += part*drain+scale*qs
        # Assign the integrated lateral flux imbalance to the collecting end.
        drain = -(gate+body+source)
        if reverse:
            i, drain, source = -i, source, drain
        return Result(i, (gate, drain, body, source), hx, g/length, pivot)

    # Solve for hx - hd, avoiding cancellation in hs - hx near equilibrium.
    z = 0.
    if u:
        hi = base[2]
        if hi <= 0. or state(hi, base, u) <= 0.:
            raise ValueError("No forward-current bracket for this trial tail")
        z = brentq(state, 0., hi, args=(base, u), xtol=1e-300, rtol=2e-15)
    seed = ADContext("dense", 1).Var(z, 0)
    pivot = state(seed, base, u).getDeriv(0)
    if not isfinite(pivot) or pivot <= 0.:
        raise ArithmeticError("Nonpositive or invalid local matching derivative")
    dz = -sep._d(state(z, inputs, fraction))/pivot
    return state(z+dz, inputs, fraction, charges=True)

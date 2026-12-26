"""Differential CLM and extra gate-equivalent lowering, docs/compact-clm.md.

The extension is a first-order probe about zero shortening. It is not a
finite high-field transport law. All quantities are in SI units.
"""
from math import isfinite

from . import local_slope as local, separated as sep


def _field(h, n, j, ec):
    """Signed reference field at the specified endpoint, including its tangent."""
    b = n*sep.UT
    p, r = sep._p(float(h), float(b), float(j))
    e = float(j)/p
    de = (sep._d(j) - e*((p/r)*sep._d(h) + sep._d(b)))/(float(h)*(p/r)**3 + float(b))
    return ec*(e + de)


def probe(vg, vd, vb, vs, *, length, shortening=0., lowering=0., at_source=False,
          tail_field=0., mapped=True, order=32):
    """Return I, (Qg, Qd, Qb, Qs), and the reference endpoint field.

    shortening is a fraction of L. A positive lowering raises the effective
    gate voltage. Specify the end explicitly, independent of Newton iterates.
    tail_field is signed d(psi)/dx at that end (x from S to D). A nonzero
    field is for a tangent at zero shortening only.
    """
    a = 1 - shortening
    if not 0 < float(a) < float("inf") or not isfinite(tail_field):
        raise ValueError("Require a positive finite active fraction and a finite field")
    if tail_field and float(shortening) != 0.:
        raise ValueError("Use a tail field only at zero shortening")
    # Keep lithographic L in the static shift, DIBL and mobility calculation.
    hs, hd, delta, k, nu, uc = sep._inputs(vg+lowering, vd, vb, vs, length, sep.VSAT)
    h = hs if at_source else hd
    y = 2*(k-h)/((sep.GAMMA**2+4*(k-h))**.5+sep.GAMMA)
    n = 1 + sep.GAMMA/(2*y)
    # Moving the boundary changes h by -n E dx. The primal delta is unchanged.
    dh = n*tail_field*length*shortening
    if at_source:
        hs -= dh
    else:
        hd += dh
    inputs = hs, hd, delta, k, nu, uc*a
    i, (_, qd, qb, qs), _ = local._channel(inputs, length*a, order, False, 1.,
                                            mapped=mapped, dc_only=False)

    # Map active Ward–Dutton positions back to the *whole* device. The
    # infinitesimal strip retains the original endpoint sheet densities.
    scale = -sep.WIDTH*sep.COX*length*shortening
    tail = scale*h
    mobile = qd + qs + tail
    if at_source:
        qs = a*qs + (1-.5*shortening)*tail
        qd = mobile - qs
    else:
        qd = a*qd + (1-.5*shortening)*tail
        qs = mobile - qd
    qb += scale*sep.GAMMA*y
    j = i/(sep.WIDTH*sep.COX*sep.VSAT)
    return i, (-(mobile+qb), qd, qb, qs), _field(h, n, j, uc/length)

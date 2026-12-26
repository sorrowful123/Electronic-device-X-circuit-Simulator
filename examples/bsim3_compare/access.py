"""DC controls for docs/compact-lateral.md, using the unmodified local law."""
from math import isfinite

from scipy.optimize import brentq

from ADEngine import ADContext
from . import local_slope as local, separated as sep


def _core(g, d, b, s, length, mobility_body):
    if mobility_body is None:
        return local.dc(g, d, b, s, length=length)
    # Replace only the average mobility. The electrical body still sets
    # the real endpoint charges and the depletion slope along the channel.
    args = sep._inputs(g, d, b, s, length, sep.VSAT)
    uc = sep._inputs(g, d, mobility_body, s, length, sep.VSAT)[-1]
    return local._channel((*args[:-1], uc), length, 32, False, 1., mapped=True, dc_only=True)


def dc(vg, vd, vb, vs, *, length, resistance=0., mobility_body=None):
    """Current with equal series resistance (ohms per contact).

    mobility_body optionally supplies a separate body voltage for D-Avg
    alone. Holding this input fixed is a diagnostic, not a fifth terminal.
    """
    if not isfinite(resistance) or resistance < 0.:
        raise ValueError("Require finite nonnegative contact resistance")
    if not resistance:
        return _core(vg, vd, vb, vs, length, mobility_body)

    g, d, b, s = map(float, (vg, vd, vb, vs))
    mb = None if mobility_body is None else float(mobility_body)

    def at_drop(drop):
        return _core(g, d-drop, b, s+drop, length, mb)

    # Bound the per-contact drop by the point where the two ends coincide.
    half = .5*(d-s)
    drop = brentq(lambda x: x-resistance*at_drop(x), min(0., half), max(0., half),
                  xtol=1e-40) if half else 0.
    current = _core(vg, vd-drop, vb, vs+drop, length, mobility_body)
    if not hasattr(current, "getDeriv"):
        return current
    slope = at_drop(ADContext("dense", 1).Var(drop, 0)).getDeriv(0)
    den = 1-resistance*slope
    if not den > 0.:
        raise ArithmeticError("Nonpositive differential resistance")
    return float(current) + sep._d(current)/den

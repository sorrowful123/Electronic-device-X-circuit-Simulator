"""Four-terminal DC conductance for the planar nMOS, per metre of width."""

import numpy as np
from scipy.sparse.linalg import splu

from .nmos import TransistorPoint, _bias
from .pn import VT
from .pn_solver import ConvergenceError


TERMINALS = ("D", "S", "B", "G")


def _sensitivity(d, fields, adjoint):
    """Eliminate the interior state z from F(z,V)=0 and I(z,V)."""
    J, (nu, na, pu, pb), cn, ra = d._linearization(fields)

    # Four columns at fixed stored z. The body is the internal voltage datum.
    drain, source, body, gate = np.eye(4)/VT
    U = np.zeros((len(d.stack.points), 4))
    U[d.gate] = gate-body
    du = U[d.offset:]
    du[d.drain] = drain-body
    du[d.source] = source-body
    # Physical electron variable = stored a - shift. On the back contact the
    # two derivatives cancel. Hole bias changes only at the side contacts.
    da = np.where(d._right[:, None], body-drain, body-source)
    da[d.body] = 0.
    db = du
    dj_n = nu@du + na@da
    dj_p = pu@du + pb@db
    f = d.free
    potential = d._K @ U
    potential[-len(f):] += cn @ da[f]
    srh = ra @ da[f]
    FV = np.vstack((potential/d.charge_scale,
                    (d._flux_rows@dj_n-srh)/d.current_scale,
                    (d._flux_rows@dj_p+srh)/d.current_scale))

    # Sum directed edge fluxes at each contact, including the small body current.
    contacts = np.vstack([np.asarray(d._div[c].sum(axis=0)) for c in d.contacts])
    IV = contacts @ (dj_n+dj_p)
    Iz = np.hstack((np.zeros((3, len(d.pot)-len(f))), (contacts@(nu+pu))[:, f],
                    (contacts@na)[:, f], (contacts@pb)[:, f]))
    lu = splu(J.tocsc())
    if adjoint:
        G = IV - lu.solve(Iz.T, trans="T").T @ FV
    else:
        G = IV - Iz @ lu.solve(FV)
    # The ideal oxide carries no conduction current at DC.
    return np.vstack((G, np.zeros(4)))


def _sample(point, step, polynomial):
    """Re-solve each side from exactly the same accepted operating point."""
    bias = np.array([point.drain, point.source, point.body, point.gate], dtype=float)
    radius = 2 if polynomial else 1
    offsets = np.arange(-radius, radius+1)
    with np.errstate(over="ignore"):
        probes = bias + step*offsets[:, None]
    if not np.isfinite(probes).all() or np.any(probes[1:] <= probes[:-1]):
        raise ValueError("expected a positive resolvable step in V")

    def currents(v):
        drain, source, body, gate = v
        return point.device.solve(point, gate, drain, source=source, body=body).currents

    columns = []
    for direction in np.eye(4)*step:
        if polynomial:
            # Fit in units of the sample spacing to avoid a poorly scaled cubic.
            y = [currents(bias+k*direction) if k else point.currents for k in offsets]
            slope = np.polynomial.polynomial.polyfit(offsets, y, 3)[1]/step
        else:
            slope = np.subtract(currents(bias+direction), currents(bias-direction))/(2*step)
        columns.append(slope)
    return np.column_stack(columns)


def conductance(point, *, method="direct", step=None):
    """Return dI_i/dV_j in S/m, rows and columns D, S, B, G, inward positive.

    Use a converged TransistorPoint. Direct and adjoint each factor the state
    Jacobian once. Central differences and a five-point local cubic require a
    positive step in volts and 8 or 16 additional nonlinear solves respectively.
    Check step convergence. Very small steps amplify roundoff and solve error.
    """
    if not isinstance(point, TransistorPoint):
        raise TypeError("expected an nMOS operating point")
    d = point.device
    fields = d._fields(point.state, point.gate, point.drain,
                       source=point.source, body=point.body)
    _, currents, _, _ = d._check_fields(fields)
    if currents != point.currents:
        raise ConvergenceError("stored currents do not match the nMOS operating point")
    if method in ("direct", "adjoint") and step is None:
        result = _sensitivity(d, fields, method == "adjoint")
    elif method in ("central", "polynomial"):
        step, = _bias(step)
        result = _sample(point, step, method == "polynomial")
    else:
        raise ValueError("use direct/adjoint without step or central/polynomial with step")
    if not np.isfinite(result).all():
        raise ConvergenceError("non-finite nMOS conductance")
    return result

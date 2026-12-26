"""Quasi-static gate-edge study, SI units. See docs/compact-junction.md.

An offline finite-volume reference, not a change to the fast DC evaluator.
t is physical position x/L. coupling=None keeps the old surface potentials.
"""
from dataclasses import dataclass

import numpy as np

from . import gradual, separated as sep


@dataclass(frozen=True)
class Solution:
    """Charges are ordered G, D, B, S. Only current, terminal charges,
    total mobile magnitude and (source, drain) surface values carry AD.
    """
    current: object
    charges: tuple
    mobile: object
    t: np.ndarray
    psi: np.ndarray
    h: np.ndarray
    iterations: int
    surface: tuple


def _inputs(vg, vd, vb, vs, length):
    hs, hd, _, k, _, uc = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)

    # Retain D-Avg from the original ends even when contacts are coupled.
    def potential(h):
        z = k-h
        return (2*z/((sep.GAMMA**2+4*z)**.5+sep.GAMMA))**2

    return k, uc, (vs+vd)*.5-vb, vd-vs, potential(hs), potential(hd)


def _prefix(a):
    return np.concatenate((np.zeros_like(a[:1]), np.cumsum(a, axis=0)))


def _ends(a):
    # Accumulate both ways. Total minus prefix loses the drain tail.
    return _prefix(a), _prefix(a[::-1])[::-1]


def _transport(psi, dt, uc, mid, vds, jac):
    # Integrate the inverse conductivity analytically in each linear cell.
    b = (psi-sep.PSI-mid)/sep.UT
    dp = np.diff(psi)
    e = dp/(uc*dt)
    q = dp/(2*sep.UT)
    sinhc = np.divide(np.sinh(q), q, out=np.ones_like(q), where=q != 0)
    a = dt*np.sqrt(1+e*e)*np.exp(-.5*(b[:-1]+b[1:]))*sinhc
    left, right = _ends(a)
    total = left[-1]
    x = .5*vds/sep.UT
    src, drn = np.exp(x), np.exp(-x)
    blend = src*right+drn*left
    h0 = sep.N*sep.UT
    h = h0*np.exp(b)*blend/total
    j = (2*h0*sep.UT/uc)*np.sinh(x)/total
    if not jac:
        return j, h, None

    # d log(sinh(q)/q)/dq has a removable singularity at q=0.
    z = q.copy()
    large = abs(q) > .001
    z[large] = 1/np.tanh(q[large])-1/q[large]
    z[~large] = q[~large]*(1/3-q[~large]**2/45)
    slope = dp/((uc*dt)**2+dp**2) + z/(2*sep.UT)
    da = np.zeros((len(dt), len(psi)))
    i = np.arange(len(dt))
    da[i, i] = a*(-.5/sep.UT-slope)
    da[i, i+1] = a*(-.5/sep.UT+slope)
    dl, dr = _ends(da)
    dh = h[:, None]*((src*dr+drn*dl)/blend[:, None]-dl[-1]/total)
    i = np.arange(len(psi))
    dh[i, i] += h/sep.UT
    return j, h, dh


def _system(psi, inputs, mesh, jac=False):
    k, uc, mid, vds, ps, pd = inputs
    t, dt, mass, length, c, built_in = mesh
    j, h, dh = _transport(psi, dt, uc, mid, vds, jac)
    y = np.sqrt(psi)
    r2 = (gradual.EPS_SI/(sep.COX*length))**2/sep.GAMMA
    flux = (2*r2/3)*np.diff(psi*y)/dt
    # Integrated gate balance. At a fixed endpoint the unused equation
    # gives the outward flux, including the endpoint's half-cell charge.
    balance = mass*(psi+sep.GAMMA*y+h-k)
    balance[:-1] -= flux
    balance[1:] += flux
    if c is None:
        contact = balance[[0, -1]]
        balance[0], balance[-1] = psi[0]-ps, psi[-1]-pd
    else:
        contact = c*(built_in+mid+np.array([-.5*vds, .5*vds])-psi[[0, -1]])
        balance[[0, -1]] -= contact

    scale = sep.WIDTH*sep.COX*length
    mobile = scale*(mass @ h)
    qb = -scale*sep.GAMMA*(mass @ y)
    qd = scale*(contact[1]-mass @ (t*h))
    qs = scale*(contact[0]-mass @ ((1-t)*h))
    out = np.array([sep.WIDTH*sep.COX*sep.VSAT*j, -(qd+qs+qb), qd, qb, qs, mobile])
    if not jac:
        return balance, out, h

    mat = mass[:, None]*dh
    i = np.arange(len(psi))
    mat[i, i] += mass*(1+.5*sep.GAMMA/y)
    i = i[:-1]
    for col, sign in ((i, 1.), (i+1, -1.)):
        df = sign*r2*y[col]/dt
        mat[i, col] += df
        mat[i+1, col] -= df
    if c is None:
        mat[[0, -1]] = 0.
        mat[0, 0] = mat[-1, -1] = 1.
    else:
        mat[0, 0] += c
        mat[-1, -1] += c
    return balance, out, h, mat


def _lift(psi, args, mesh, mat, out, params):
    """Differentiate the converged equations only, never the line search."""
    values = np.r_[out, psi[0], psi[-1]]
    if not any(hasattr(p, "getDeriv") for p in params):
        return values
    # Complex-step partials on the smooth residual. Solve all tangents at once.
    eps = 1e-24
    seeds = 1j*eps*np.eye(len(args))
    dr = np.column_stack([_system(psi, args+z, mesh)[0].imag/eps for z in seeds])
    dpsi = np.linalg.solve(mat, -dr)
    dout = np.column_stack([_system(psi+1j*eps*dp, args+z, mesh)[1].imag/eps
                            for dp, z in zip(dpsi.T, seeds)])
    jac = np.vstack((dout, dpsi[[0, -1]]))
    return [float(v)+sum(float(s)*sep._d(p) for s, p in zip(row, params))
            for v, row in zip(values, jac)]


def solve(vg, vd, vb, vs, *, length, coupling, built_in=1., cells=128):
    """Solve in the depletion/inversion range of the 0–3.3 V NMOS study.

    Inputs are G, D, B, S in V, length in m. Coupling is the edge capacitance
    per width divided by silicon permittivity. built_in is a trial offset (V).
    """
    if coupling is not None and not 0. < coupling < float("inf"):
        raise ValueError("Require positive finite coupling or None for fixed contacts")
    if not 0. < built_in < float("inf"):
        raise ValueError("Require positive finite built-in potential")
    if not isinstance(cells, (int, np.integer)) or cells < 2:
        raise ValueError("Require at least two cells")
    params = _inputs(vg, vd, vb, vs, length)
    args = np.array([float(x) for x in params])
    t = np.sin(np.linspace(0., np.pi/2, cells+1))**2
    dt = np.diff(t)
    mass = .5*(np.r_[0., dt]+np.r_[dt, 0.])
    c = None if coupling is None else coupling*gradual.EPS_SI/(sep.COX*length)
    mesh = t, dt, mass, length, c, built_in
    psi = (1-t)*args[-2]+t*args[-1]
    # At an interior maximum the gate balance bounds psi by k.
    # At either edge the higher reservoir potential can also bound it.
    upper = max(args[0], built_in+args[2]+.5*abs(args[3]))
    for count in range(1, 61):
        f, out, h, mat = _system(psi, args, mesh, jac=True)
        norm = np.linalg.norm(f, 1)
        if norm < 1e-11:
            break
        step = np.linalg.solve(mat, f)
        # On fine meshes, roundoff in the two adjacent fluxes can exceed
        # the absolute residual tolerance even at a machine-size step.
        ulp = np.finfo(float).eps*max(1., np.max(psi))
        if np.max(abs(step)) <= 8*ulp and norm <= 8*ulp*np.sum(abs(mat)):
            break
        for power in range(24):
            candidate = psi-step*2.**(-power)
            if np.min(candidate) <= 0. or np.max(candidate) > upper:
                continue
            trial = _system(candidate, args, mesh)[0]
            if np.linalg.norm(trial, 1) < norm:
                psi = candidate
                break
        else:
            raise ArithmeticError("Gate-edge line search failed")
    else:
        raise ArithmeticError("Gate-edge iteration did not converge")
    vals = _lift(psi, args, mesh, mat, out, params)
    return Solution(vals[0], tuple(vals[1:5]), vals[5], t, psi, h, count, tuple(vals[6:]))

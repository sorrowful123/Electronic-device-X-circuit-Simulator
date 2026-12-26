"""Poisson residual of the isolated gradual-channel approximation, SI units.

For postprocessing only. The input is a charge coordinate, not x/L.
See docs/compact-gradual.md for the depletion profile and flux identity.
"""
from dataclasses import dataclass

import numpy as np

from . import local_slope as local, separated as sep

EPS_SI = 1.03594e-10
# Vertical potential curvature q N_A / eps implied by the fitted body factor.
CURVATURE = .5*(sep.GAMMA*sep.COX/EPS_SI)**2


@dataclass(frozen=True)
class Profile:
    """Surface potential, signed d(psi)/dx, depletion width, dx/dt, and ratios.

    surface and edge are the omitted lateral curvature divided by the
    vertical curvature, just inside the two sides of the depletion layer.
    """
    psi: np.ndarray
    field: np.ndarray
    depth: np.ndarray
    dx_dt: np.ndarray
    surface: np.ndarray
    edge: np.ndarray

    @property
    def mean(self):
        """Depth average at this cross section."""
        return .5*(self.surface+self.edge)


def profile(vg, vd, vb, vs, *, length, t, rho_d=1.):
    """Sample the local DC solution at h=(1-t)h_s + t h_d.

    Terminals are scalar voltages. t can be a scalar or an array. Use
    dx_dt to integrate in position, including at zero drain bias.
    """
    t = np.asarray(t, dtype=float)
    if not np.all((0 <= t) & (t <= 1)):
        raise ValueError("Require 0 <= t <= 1")
    current = local.dc(vg, vd, vb, vs, length=length, rho_d=rho_d)
    j = current/(sep.WIDTH*sep.COX*sep.VSAT)
    hs, hd, delta, k, _, uc = sep._inputs(vg, vd, vb, vs, length, sep.VSAT)
    h = (1-t)*hs + t*hd
    y = 2*(k-h)/(np.sqrt(sep.GAMMA**2 + 4*(k-h)) + sep.GAMMA)
    psi = y*y
    n = 1 + sep.GAMMA/(2*y)
    w = local._weights(h, n, j, rho_d)[0]
    p = n*w
    field = (uc/length)*(j/p)
    depth = np.sqrt(2*psi/CURVATURE)
    # Delta is cancellation-safe even when hs and hd round to the same value.
    dx_dt = length*w/(uc*j/delta) if delta else np.full_like(t, length)

    # Differentiate j at constant current rather than differencing spatial samples.
    beta = p/np.hypot(p, j)
    f = rho_d + (1-rho_d)*beta
    b = n*sep.UT
    dj_de = (h+(1-rho_d)*b)*beta**3 + rho_d*b
    dn_dpsi = -sep.GAMMA/(4*y**3)
    scale = field**2/CURVATURE
    surface = scale*(n*beta-sep.UT*dn_dpsi*f)/dj_de
    edge = scale/(2*psi)
    return Profile(psi, field, depth, dx_dt, surface, edge)

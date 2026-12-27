"""1D silicon drift diffusion. All inputs and fields in SI, per unit area."""

from math import isfinite
from numbers import Integral

import numpy as np
from scipy.constants import Boltzmann, elementary_charge as Q, epsilon_0

from ADEngine import ADContext, DenseADVar as ad
from ADEngine._numerics import bernoulli
from assembly import Assembly
from .dof import DofMap
from .field import Field
from .mesh import Mesh1D, is_real_scalar

TEMP = 300.
VT = Boltzmann * TEMP / Q
NI = 1e16
EPS = 11.7 * epsilon_0
MU_N, MU_P = .135, .048
TAU = 1e-6
LENGTH = 4e-6


class _Arrays:
    """Value-only operations for line search and plotting."""
    exp = staticmethod(np.exp)
    expm1 = staticmethod(np.expm1)

    @staticmethod
    def bernoulli(d):
        return np.fromiter((bernoulli(float(z))[0] for z in d), float, count=len(d))


def edge_flux(local, v, h, ops=ad):
    """Left-to-right displacement, electron and hole current densities.

    At fixed terminal bias v = V/VT, use b' = b - v for hole transport.
    Majority-carrier quasi-Fermi differences are then taken near zero at
    either contact, even when the applied voltage dwarfs the reverse drop.
    """
    u, a, b, ur, ar, br = local
    d = ur - u
    n = NI * ops.exp(u + a)
    p = NI * ops.exp(b + v - u)
    jn, jp = _sg_currents(d, n, p, ar-a, br-b, h, ops)
    return (-EPS * VT / h) * d, jn, jp


def _sg_currents(d, n, p, da, db, h, ops, *, mu_n=MU_N, vt=VT):
    """Oriented SG flux with separately evaluated quasi-Fermi differences."""
    jn = (Q * mu_n * vt / h) * n * ops.bernoulli(-d) * ops.expm1(da)
    jp = (-Q * MU_P * vt / h) * p * ops.bernoulli(d) * ops.expm1(db)
    return jn, jp


def _carriers(u, a, b, v, srh, ops):
    n = NI * ops.exp(u + a)
    p = NI * ops.exp(b + v - u)
    rate = NI**2 * ops.expm1(a + b + v) / (TAU * (n + p + 2*NI)) if srh else a * 0.
    return n, p, rate


class Junction:
    """Abrupt P-left / N-right junction with ideal neutral contacts."""

    def __init__(self, segments=200, na=1e21, nd=1e21, srh=False):
        if (not is_real_scalar(segments) or not isinstance(segments, Integral)
                or segments < 2):
            raise ValueError("segments must be an integer >= 2")
        if not all(is_real_scalar(z) and isfinite(z) and z > 0 for z in (na, nd)):
            raise ValueError("na and nd must be positive finite concentrations in m^-3")
        if not isinstance(srh, bool):
            raise TypeError("srh must be a boolean")
        self.na, self.nd, self.srh = float(na), float(nd), srh
        x = np.linspace(0., LENGTH, int(segments)+1)
        mid = (x[1:]+x[:-1])*.5
        self.mesh = Mesh1D(x, regions=tuple("P" if z < LENGTH/2 else "N" for z in mid),
                           contacts=("anode", "cathode"))
        self.h = np.array(self.mesh.edge_lengths)
        self.dx = np.array(self.mesh.control_lengths)
        # Measure control-volume overlap in grid units. This is exact for
        # both odd and even uniform meshes, including the 50/50 centre.
        fraction = np.clip((int(segments)+1)*.5 - np.arange(len(x)), 0., 1.)
        self.doping = (1.-fraction)*self.nd - fraction*self.na
        self.u0 = np.arcsinh(np.array([-self.na, self.nd])/(2*NI))
        self.dofs = DofMap(Field(self.mesh, name, location="vertex", role="unknown",
                                 unit="1", values=np.zeros_like(x)) for name in ("u", "a", "b"))
        scale = max(NI, self.na, self.nd)
        self.charge_scale = Q * scale * LENGTH
        self.current_scale = Q * max(MU_N, MU_P) * VT * scale / LENGTH

    def contacts(self, bias):
        v = bias / VT
        return np.array([[self.u0[0] + v, self.u0[1]], [-v, 0.], [0., -v]])

    def fields(self, state, bias):
        u, a, b = state.reshape(3, -1)
        v = bias / VT
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            n, p, rate = _carriers(u, a, b, v, self.srh, _Arrays)
            local = (u[:-1], a[:-1], b[:-1], u[1:], a[1:], b[1:])
            disp, jn, jp = edge_flux(local, v, self.h, _Arrays)
        return n, p, rate, disp, jn, jp

    def residual(self, state, bias):
        """Scaled residual only. Used to evaluate damping candidates."""
        n, p, rate, disp, jn, jp = self.fields(state, bias)
        r = np.empty((3, len(n)))
        r[:, [0, -1]] = state.reshape(3, -1)[:, [0, -1]] - self.contacts(bias)
        charge = Q * self.dx[1:-1]
        r[0, 1:-1] = (np.diff(disp) - charge*(p-n+self.doping)[1:-1])/self.charge_scale
        r[1, 1:-1] = (np.diff(jn) - charge*rate[1:-1])/self.current_scale
        r[2, 1:-1] = (np.diff(jp) + charge*rate[1:-1])/self.current_scale
        return r.ravel()

    def assemble(self, state, bias):
        """Return dimensionless residual and its field-major sparse Jacobian."""
        ctx = ADContext("dense", 6)
        system = Assembly(self.dofs.size)
        v = bias / VT
        contact = self.contacts(bias)
        indices = [self.dofs.local((name, i) for name in ("u", "a", "b"))
                   for i in range(self.mesh.n_vertices)]
        # Omit contact balance rows. Interior equations retain contact columns.
        for i, h in enumerate(self.mesh.edge_lengths):
            left, right = indices[i:i+2]
            cols = left + right
            local = [ctx.Var(state[k], j) for j, k in enumerate(cols)]
            disp, jn, jp = edge_flux(local, v, h)
            flux = (disp / self.charge_scale, jn / self.current_scale, jp / self.current_scale)
            if i:
                n, p, rate = _carriers(*local[:3], v, self.srh, ad)
                qdx = Q * self.mesh.control_lengths[i]
                source = qdx / self.current_scale * rate
                terms = (flux[0] - qdx / self.charge_scale * (p - n + float(self.doping[i])),
                         flux[1] - source, flux[2] + source)
                system.add_block(left, cols, map(float, terms), [e.getDeriv() for e in terms])
            if i+1 < self.mesh.n_edges:
                system.add_block(right, cols, [-float(e) for e in flux],
                                 [-e.getDeriv() for e in flux])
        for end in (0, -1):
            rows = indices[end]
            system.add_block(rows, rows, state[list(rows)]-contact[:, end], np.eye(3))
        return system.finish()

"""Low-drain-bias planar nMOS. SI, per metre out of plane, DC only."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.sparse import bmat, diags, eye

from assembly import solver_trial
from .dd2d import _SiliconBox, _check_limit
from .mesh import is_real_scalar
from .mos import EPS_OX, NA, PHI_F, TOX
from .plane import Mesh2D
from .pn import EPS, MU_N, MU_P, NI, Q, TAU, VT, _Arrays, _carriers, _sg_currents
from .pn_solver import ConvergenceError, _newton, _norm

ND = 1e24       # net donor density, m^-3
DEPTH = 80e-9   # abrupt junction depth
BULK = -PHI_F/VT


@dataclass(frozen=True)
class TransistorPoint:
    device: "NMOS"
    gate: float
    drain: float
    state: np.ndarray
    iterations: int
    residual: float
    update: float
    psi: np.ndarray       # V on full stack, relative to neutral substrate
    n: np.ndarray         # m^-3 on silicon mesh including interface
    p: np.ndarray
    jn: np.ndarray        # A/m² on oriented silicon edges
    jp: np.ndarray
    currents: tuple       # D, S, B, G in A/m, positive into device
    imbalance: float      # sum of absolute free-node current defects, A/m
    back_right: float     # part of B at x > 0, A/m


def _grid(length_um, s):
    """Mirror at x=0. Refine on both sides of the gate ends and n+/p junction."""
    w = int(500*length_um)
    r = np.expm1(np.linspace(0., 2.5, 8*s+1))/np.expm1(2.5)
    half = np.r_[np.linspace(0., w-100, (w-100)*s//25+1)[:-1],
                 w-100*r[:0:-1], w+100*r[:-1], np.linspace(w+100, w+250, 3*s+1)]
    x = np.r_[-half[:0:-1], half]*1e-9
    shallow = DEPTH*(1-np.cos(np.linspace(0., np.pi, 16*s+1)))/2
    deep = np.expm1(np.linspace(0., 5.5, 18*s+1))/np.expm1(5.5)
    y = np.r_[np.linspace(-TOX, 0., 2*s+1)[:-1], shallow,
              DEPTH+(2e-6-DEPTH)*deep[1:]]
    return x, y


def _bias(*values):
    if any(not is_real_scalar(x) or not isfinite(x) for x in values):
        raise ValueError("expected finite voltages in V")


class NMOS(_SiliconBox):
    """Explicit oxide and p substrate, grounded source/body, ideal side contacts.

    Potential DOFs precede two blocks of silicon quasi-Fermi variables. Silicon
    indices start at zero on the shared interface. Add offset for stack indices.
    """

    def __init__(self, length_um=.5, level=1):
        if (not is_real_scalar(length_um) or length_um not in (.5, 1.)
                or type(level) is not int or level < 1):
            raise ValueError("expected gate length 0.5 or 1 um and positive mesh level")
        self.length_um, self.level = length_um, level
        self.x, self.y = x, y = _grid(length_um, level)
        nx, m = len(x), 2*level
        self.interface, self.offset, self.center = m, m*nx, nx//2
        margin = 11*level
        self.gate = np.arange(margin, nx-margin)
        self.source = nx*np.arange(8*level+1)
        self.drain = self.source+nx-1
        self.body = np.arange(nx*(len(y)-m-1), nx*(len(y)-m))
        self.contacts = (self.drain, self.source, self.body)
        channel = ["n+"]*margin + ["p"]*(nx-1-2*margin) + ["n+"]*margin
        rows = [channel]*(16*level) + [["p"]*(nx-1)]*(18*level)
        si = Mesh2D.rectangles(x, y[m:], rows)
        super().__init__(si, {"p": -NA, "n+": ND}, self.contacts)
        self.stack = Mesh2D.rectangles(x, y, [["oxide"]*(nx-1)]*m+rows)
        self._right = (np.asarray(si.points)[:, 0] > 0.).astype(float)
        self._ramp = np.clip(np.asarray(si.points)[:, 0]/(length_um*1e-6)+.5, 0., 1.)
        # Only the oxide-only vertices precede the free silicon vertices.
        self.pot = np.r_[np.setdiff1d(np.arange(self.offset), self.gate),
                         self.offset+self.free]
        self._P = eye(len(self.free), len(self.pot), k=len(self.pot)-len(self.free),
                      format="csr")
        self._K = self.stack.stiffness({"n+": EPS*VT, "p": EPS*VT,
                                        "oxide": EPS_OX*VT})[self.pot]
        self._Kff = self._K[:, self.pot]

    def _potential(self, z, gate, drain):
        u = np.empty(len(self.stack.points))
        u[self.pot] = z
        u[self.gate] = BULK+gate/VT
        si = u[self.offset:]
        for nodes in self.contacts:
            si[nodes] = self._neutral[nodes]
        si[self.drain] += drain/VT
        return u

    def _fields(self, state, gate, drain):
        nphi = len(self.pot)
        u = self._potential(state[:nphi], gate, drain)
        a, b = np.zeros((2, len(self.doping)))
        a[self.free], b[self.free] = state[nphi:].reshape(2, -1)
        # Store a = log(n/ni)-u + shift. Subtract shifts AFTER differencing
        # to resolve tiny quasi-Fermi drops in both conducting extensions.
        shift = self._right*(drain/VT)
        # The entire back contact is grounded, including its right half.
        # Its physical electron quasi-Fermi variable a-shift must vanish.
        a[self.body] = shift[self.body]
        b[self.drain] = drain/VT
        v = u[self.offset:]
        i, j = self.edges.T
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            n, p, rate = _carriers(v, a-shift, b, 0., True, _Arrays)
            da = (a[j]-a[i])-(shift[j]-shift[i])
            jn, jp = _sg_currents(v[j]-v[i], n[i], p[i], da, b[j]-b[i],
                                  self.lengths, _Arrays)
        return u, a, b, shift, n, p, rate, jn, jp

    def _poisson(self, u, n, p):
        r = self._K @ (u-BULK)
        r[-len(self.free):] -= self._vol_q*(p-n+self.doping)[self.free]
        return r/self.charge_scale

    def _balance(self, fields):
        u, _, _, _, n, p, rate, jn, jp = fields
        source = self._vol_q*rate[self.free]
        return np.concatenate((self._poisson(u, n, p),
                               (self._flux_rows@jn-source)/self.current_scale,
                               (self._flux_rows@jp+source)/self.current_scale))

    def residual(self, state, gate, drain):
        return self._balance(self._fields(state, gate, drain))

    def jacobian(self, state, gate, drain):
        u, a, b, shift, n, p, rate, jn, jp = self._fields(state, gate, drain)
        v = u[self.offset:]
        nu, na = self._transport_blocks(v, a, n, jn, 1, MU_N, shift)
        pu, pb = self._transport_blocks(v, b, p, jp, -1, MU_P)
        n, p, rate = (f[self.free] for f in (n, p, rate))
        q, P = self._vol_q, self._P
        cn, cp = diags(q*n), diags(q*p)
        denom = n+p+2*NI
        ru = diags(q*rate*(p-n)/denom)
        ra = diags(q*(n*p/TAU-rate*n)/denom)
        rb = diags(q*(n*p/TAU-rate*p)/denom)
        c, s = self.charge_scale, self.current_scale
        return bmat([[(self._Kff+P.T@(cn+cp)@P)/c, P.T@cn/c, -P.T@cp/c],
                     [(nu-ru)@P/s, (na-ra)/s, -rb/s],
                     [(pu+ru)@P/s, ra/s, (pb+rb)/s]], format="csr")

    def _point(self, state, gate, drain, iterations, update):
        fields = self._fields(state, gate, drain)
        u, _, _, _, n, p, _, jn, jp = fields
        err = _norm(self._balance(fields))
        if (not all(np.isfinite(x).all() for x in fields) or not err <= 1e-10
                or min(n.min(), p.min()) <= 0):
            raise ConvergenceError("nMOS carrier or residual check failed")
        flow = self._div @ (jn+jp)
        currents = tuple(float(flow[c].sum()) for c in self.contacts)+(0.,)
        defect = float(abs(flow[self.free]).sum())
        tol = 2e-14 + 1e-6*max(map(abs, currents))
        if (not all(map(isfinite, (*currents, defect)))
                or max(abs(sum(currents)), defect) > tol):
            raise ConvergenceError(f"unbalanced nMOS currents ({defect:g} > {tol:g} A/m)")
        right = float(self._right[self.body] @ flow[self.body])
        return TransistorPoint(self, gate, drain, state, iterations, err, update,
                               VT*(u-BULK), n, p, jn, jp, currents, defect, right)

    def equilibrium(self, gate, *, max_iterations=60, linear_solver=None):
        """At Vd=0 the quasi-Fermi levels are constant even with a biased gate."""
        _bias(gate)
        _check_limit(max_iterations)

        def residual(z):
            u = self._potential(z, gate, 0.)
            si = u[self.offset:]
            return self._poisson(u, NI*np.exp(si), NI*np.exp(-si))

        def jacobian(z):
            screen = 2*NI*self._vol_q*np.cosh(z[-len(self.free):])
            return (self._Kff+self._P.T@diags(screen)@self._P)/self.charge_scale

        initial = np.full(len(self.pot), BULK)
        initial[-len(self.free):] = self._neutral[self.free]
        with solver_trial(linear_solver):
            z, count, _, update = _newton(initial, residual, jacobian, max_iterations,
                                           linear_solver, require_step=True)
            return self._point(np.r_[z, np.zeros(2*len(self.free))], gate, 0., count, update)

    def solve(self, previous, gate, drain, *, max_iterations=60, linear_solver=None):
        """One full three-field Newton solve. Never mutate the accepted point."""
        if not isinstance(previous, TransistorPoint) or previous.device is not self:
            raise ValueError("previous point must belong to this transistor")
        _bias(gate, drain)
        _check_limit(max_iterations)
        # A change of the right-side reference alone would impose a jump in
        # the physical electron quasi-Fermi level at the middle of the channel.
        # Predict a linear drop under the gate, constant in the extensions.
        initial = previous.state.copy()
        a = initial[len(self.pot):len(self.pot)+len(self.free)]
        a += (self._right-self._ramp)[self.free]*((drain-previous.drain)/VT)
        with solver_trial(linear_solver):
            state, count, _, update = _newton(
                initial, lambda z: self.residual(z, gate, drain),
                lambda z: self.jacobian(z, gate, drain), max_iterations, linear_solver,
                require_step=(gate, drain) != (previous.gate, previous.drain))
            return self._point(state, gate, drain, count, update)

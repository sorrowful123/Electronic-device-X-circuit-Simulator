"""Low-drain-bias planar nMOS. SI, per metre out of plane, DC only."""

from dataclasses import dataclass
from math import asinh, isfinite

import numpy as np
from scipy.sparse import bmat, diags, eye

from assembly import solver_trial
from .dd2d import _SiliconBox, _check_limit
from .mesh import is_real_scalar
from .mos import EPS_OX, NA, TOX
from .plane import Mesh2D
from .pn import EPS, MU_N, MU_P, NI, Q, TAU, VT, _Arrays, _carriers, _sg_currents
from .pn_solver import ConvergenceError, _newton, _norm

ND = 1e24       # net donor density, m^-3
DEPTH = 80e-9   # abrupt junction depth


@dataclass(frozen=True)
class NMOSParameters:
    """Isothermal SI data. Thermal voltage sets kT/q, not a model of ni(T)."""

    oxide_thickness: float = TOX
    oxide_permittivity: float = EPS_OX
    acceptors: float = NA
    electron_mobility: float = MU_N
    thermal_voltage: float = VT
    flat_band: float = 0.
    srh: bool = True

    def __post_init__(self):
        for x in (self.oxide_thickness, self.oxide_permittivity, self.acceptors,
                  self.electron_mobility, self.thermal_voltage):
            if not is_real_scalar(x) or not isfinite(x) or x <= 0.:
                raise ValueError("expected positive finite nMOS process values in SI")
        if not is_real_scalar(self.flat_band) or not isfinite(self.flat_band):
            raise ValueError("expected a finite flat-band voltage")
        if not isinstance(self.srh, bool):
            raise ValueError("srh must be boolean")


@dataclass(frozen=True)
class TransistorPoint:
    device: "NMOS"
    gate: float
    drain: float
    state: np.ndarray
    iterations: int
    residual: float
    update: float
    psi: np.ndarray       # V on full stack, referenced to a grounded neutral substrate
    n: np.ndarray         # m^-3 on silicon mesh including interface
    p: np.ndarray
    jn: np.ndarray        # A/m² on oriented silicon edges
    jp: np.ndarray
    currents: tuple       # D, S, B, G in A/m, positive into device
    imbalance: float      # sum of absolute free-node current defects, A/m
    back_right: float     # part of B at x > 0, A/m
    source: float = 0.
    body: float = 0.


def _grid(length_um, s, tox):
    """Mirror at x=0. Refine on both sides of the gate ends and n+/p junction."""
    w = int(500*length_um)
    r = np.expm1(np.linspace(0., 2.5, 8*s+1))/np.expm1(2.5)
    # Keep the junction refinement and use a coarser long-channel interior.
    pitch = 100 if length_um == 5. else 25
    half = np.r_[np.linspace(0., w-100, (w-100)*s//pitch+1)[:-1],
                 w-100*r[:0:-1], w+100*r[:-1], np.linspace(w+100, w+250, 3*s+1)]
    x = np.r_[-half[:0:-1], half]*1e-9
    shallow = DEPTH*(1-np.cos(np.linspace(0., np.pi, 16*s+1)))/2
    deep = np.expm1(np.linspace(0., 5.5, 18*s+1))/np.expm1(5.5)
    y = np.r_[np.linspace(-tox, 0., 2*s+1)[:-1], shallow,
              DEPTH+(2e-6-DEPTH)*deep[1:]]
    return x, y


def _bias(*values):
    if any(not is_real_scalar(x) or not isfinite(x) for x in values):
        raise ValueError("expected finite voltages in V")
    # Subtract contacts and construct both quasi-Fermi shifts in float64 even
    # when the caller supplies single-precision terminal voltages.
    return tuple(map(float, values))


class NMOS(_SiliconBox):
    """Explicit oxide and p substrate, ideal side contacts, four DC voltages.

    Potential DOFs precede two blocks of silicon quasi-Fermi variables. Silicon
    indices start at zero on the shared interface. Add offset for stack indices.
    """

    def __init__(self, length_um=.5, level=1, *, parameters=NMOSParameters()):
        if not isinstance(parameters, NMOSParameters):
            raise TypeError("expected NMOSParameters")
        if (not is_real_scalar(length_um) or length_um not in (.5, 1., 5.)
                or type(level) is not int or level < 1):
            raise ValueError("expected gate length 0.5, 1 or 5 um and positive mesh level")
        self.length_um, self.level = length_um, level
        self.parameters = parameters
        self._bulk = -asinh(parameters.acceptors/(2*NI))
        self.x, self.y = x, y = _grid(length_um, level, parameters.oxide_thickness)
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
        super().__init__(si, {"p": -parameters.acceptors, "n+": ND}, self.contacts,
                         vt=parameters.thermal_voltage, mu_n=parameters.electron_mobility)
        self.stack = Mesh2D.rectangles(x, y, [["oxide"]*(nx-1)]*m+rows)
        matrix = self.stack.stiffness({"n+": EPS*self.vt, "p": EPS*self.vt,
                                       "oxide": parameters.oxide_permittivity*self.vt})
        self._init_poisson(matrix)

    def _init_poisson(self, matrix):
        """Potential DOFs on an oxide-first stack with one shared interface."""
        self._right = (np.asarray(self.mesh.points)[:, 0] > 0.).astype(float)
        self._ramp = np.clip(np.asarray(self.mesh.points)[:, 0]/(self.length_um*1e-6)+.5, 0., 1.)
        # Only the oxide-only vertices precede the free silicon vertices.
        self.pot = np.r_[np.setdiff1d(np.arange(self.offset), self.gate),
                         self.offset+self.free]
        self._P = eye(len(self.free), len(self.pot), k=len(self.pot)-len(self.free),
                      format="csr")
        self._K = matrix[self.pot]
        self._Kff = self._K[:, self.pot]

    def _potential(self, z, gate, drain, source=0.):
        """Internal potentials and biases are relative to the back contact."""
        u = np.empty(len(self.stack.points))
        u[self.pot] = z
        u[self.gate] = self._bulk+(gate-self.parameters.flat_band)/self.vt
        si = u[self.offset:]
        for nodes in self.contacts:
            si[nodes] = self._neutral[nodes]
        si[self.drain] += drain/self.vt
        si[self.source] += source/self.vt
        return u

    def _fields(self, state, gate, drain, *, source=0., body=0.):
        gate, drain, source, body = _bias(gate, drain, source, body)
        gate, drain, source = gate-body, drain-body, source-body
        nphi = len(self.pot)
        u = self._potential(state[:nphi], gate, drain, source)
        a, b = np.zeros((2, len(self.doping)))
        a[self.free], b[self.free] = state[nphi:].reshape(2, -1)
        # Store a = log(n/ni)-u + shift. Subtract shifts AFTER differencing
        # to resolve tiny quasi-Fermi drops in both conducting extensions.
        shift = np.where(self._right, drain/self.vt, source/self.vt)
        # The entire back contact is at zero in this reference frame.
        # Its physical electron quasi-Fermi variable a-shift must vanish.
        a[self.body] = shift[self.body]
        b[self.drain] = drain/self.vt
        b[self.source] = source/self.vt
        v = u[self.offset:]
        i, j = self.edges.T
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            n, p, rate = _carriers(v, a-shift, b, 0., self.parameters.srh, _Arrays)
            da = (a[j]-a[i])-(shift[j]-shift[i])
            jn, jp = _sg_currents(v[j]-v[i], n[i], p[i], da, b[j]-b[i],
                                  self.lengths, _Arrays, mu_n=self.parameters.electron_mobility,
                                  vt=self.vt)
        return u, a, b, shift, n, p, rate, jn, jp

    def _poisson(self, u, n, p):
        r = self._K @ (u-self._bulk)
        r[-len(self.free):] -= self._vol_q*(p-n+self.doping)[self.free]
        return r/self.charge_scale

    def _balance(self, fields):
        u, _, _, _, n, p, rate, jn, jp = fields
        source = self._vol_q*rate[self.free]
        return np.concatenate((self._poisson(u, n, p),
                               (self._flux_rows@jn-source)/self.current_scale,
                               (self._flux_rows@jp+source)/self.current_scale))

    def residual(self, state, gate, drain, *, source=0., body=0.):
        return self._balance(self._fields(state, gate, drain, source=source, body=body))

    def jacobian(self, state, gate, drain, *, source=0., body=0.):
        fields = self._fields(state, gate, drain, source=source, body=body)
        return self._linearization(fields)[0]

    def _linearization(self, fields):
        """Newton matrix, edge partials and integrated charge/SRH slopes in a."""
        u, a, b, shift, n, p, rate, jn, jp = fields
        v = u[self.offset:]
        mu_n = self.parameters.electron_mobility
        edges = (*self._transport_derivatives(v, a, n, jn, 1, mu_n, shift),
                 *self._transport_derivatives(v, b, p, jp, -1, MU_P))
        nu, na, pu, pb = (self._flux_rows @ block[:, self.free] for block in edges)
        n, p, rate = (f[self.free] for f in (n, p, rate))
        q, P = self._vol_q, self._P
        cn, cp = diags(q*n), diags(q*p)
        denom = n+p+2*NI
        ru = diags(q*rate*(p-n)/denom)
        generation = n*p/TAU if self.parameters.srh else 0.
        ra = diags(q*(generation-rate*n)/denom)
        rb = diags(q*(generation-rate*p)/denom)
        c, s = self.charge_scale, self.current_scale
        matrix = bmat([[(self._Kff+P.T@(cn+cp)@P)/c, P.T@cn/c, -P.T@cp/c],
                       [(nu-ru)@P/s, (na-ra)/s, -rb/s],
                       [(pu+ru)@P/s, ra/s, (pb+rb)/s]], format="csr")
        return matrix, edges, cn, ra

    def _check_fields(self, fields):
        _, _, _, _, n, p, _, jn, jp = fields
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
        return err, currents, defect, right

    def _point(self, state, gate, drain, iterations, update, *, source=0., body=0.):
        fields = self._fields(state, gate, drain, source=source, body=body)
        err, currents, defect, right = self._check_fields(fields)
        u, _, _, _, n, p, _, jn, jp = fields
        return TransistorPoint(self, gate, drain, state, iterations, err, update,
                               self.vt*(u-self._bulk)+body, n, p, jn, jp, currents, defect, right,
                               source, body)

    def equilibrium(self, gate, *, max_iterations=60, linear_solver=None):
        """At Vd=0 the quasi-Fermi levels are constant even with a biased gate."""
        gate, = _bias(gate)
        _check_limit(max_iterations)

        def residual(z):
            u = self._potential(z, gate, 0.)
            si = u[self.offset:]
            return self._poisson(u, NI*np.exp(si), NI*np.exp(-si))

        def jacobian(z):
            screen = 2*NI*self._vol_q*np.cosh(z[-len(self.free):])
            return (self._Kff+self._P.T@diags(screen)@self._P)/self.charge_scale

        initial = np.full(len(self.pot), self._bulk)
        initial[-len(self.free):] = self._neutral[self.free]
        with solver_trial(linear_solver):
            z, count, _, update = _newton(initial, residual, jacobian, max_iterations,
                                           linear_solver, require_step=True)
            return self._point(np.r_[z, np.zeros(2*len(self.free))], gate, 0., count, update)

    def solve(self, previous, gate, drain, *, source=0., body=0., max_iterations=60,
              linear_solver=None):
        """One full three-field Newton solve at absolute terminal voltages (V).

        Source and body default to ground on every call. Never mutate previous.
        """
        if not isinstance(previous, TransistorPoint) or previous.device is not self:
            raise ValueError("previous point must belong to this transistor")
        gate, drain, source, body = _bias(gate, drain, source, body)
        _check_limit(max_iterations)
        # A change of the two piecewise references alone would impose a jump in
        # the physical electron quasi-Fermi level at the middle of the channel.
        # Predict a linear drop under the gate, constant in the extensions.
        initial = previous.state.copy()
        a = initial[len(self.pot):len(self.pot)+len(self.free)]
        delta = (drain-source)-(previous.drain-previous.source)
        a += (self._right-self._ramp)[self.free]*(delta/self.vt)
        changed = (gate, drain, source, body) != (
            previous.gate, previous.drain, previous.source, previous.body)
        return self._solve_initial(initial, gate, drain, source, body, max_iterations,
                                   linear_solver, changed)

    def _solve_initial(self, initial, gate, drain, source, body, max_iterations,
                       linear_solver, changed):
        with solver_trial(linear_solver):
            state, count, _, update = _newton(
                initial, lambda z: self.residual(z, gate, drain, source=source, body=body),
                lambda z: self.jacobian(z, gate, drain, source=source, body=body),
                max_iterations, linear_solver, require_step=changed)
            return self._point(state, gate, drain, count, update, source=source, body=body)

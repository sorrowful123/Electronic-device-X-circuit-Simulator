"""Steady 2D silicon drift diffusion on an orthogonal vertex-centred Box mesh.

SI throughout. Currents across an edge's dual face are per metre of depth.
The two contact voltages are (bias, 0). Uncontacted boundaries are insulating.
"""

from dataclasses import dataclass
from itertools import pairwise
from math import dist, isfinite

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags

from ADEngine import ADContext, SparseADVar
from ADEngine._numerics import bernoulli
from assembly import Assembly, solver_trial
from assembly.ad import ADAdapter
from .mesh import is_real_scalar
from .plane import Mesh2D, _indices
from .pn import EPS, MU_N, MU_P, NI, Q, TAU, VT, _Arrays, _carriers, edge_flux
from .pn_solver import ConvergenceError, _newton, _norm


@dataclass(frozen=True)
class Point2D:
    device: "Silicon2D"
    bias: float
    iterations: int
    residual: float
    update: float
    state: np.ndarray            # (u, a, b') in field-major order, free vertices only
    psi: np.ndarray              # V, all vertices
    n: np.ndarray                # m^-3
    p: np.ndarray
    recombination: np.ndarray    # m^-3 s^-1
    field: np.ndarray            # V/m along each directed edge
    jn: np.ndarray               # A/m² in that same direction
    jp: np.ndarray
    currents: tuple[float, float]  # A/m, positive into the device
    imbalance: float             # A/m, sum of absolute interior current imbalances


def _check_limit(limit):
    if type(limit) is not int or limit < 0:
        raise ValueError("max_iterations must be a non-negative integer")


def _contact(mesh, chain):
    nodes = _indices(chain, len(mesh.points))
    if len(nodes) < 2 or len(set(nodes)) != len(nodes):
        raise ValueError("an ohmic contact needs a chain of distinct vertices")
    for i, j in pairwise(nodes):
        if None not in mesh.sides.get(tuple(sorted((i, j))), ()):
            raise ValueError("contacts must follow exterior edges")
    return np.asarray(nodes)


class _SiliconBox:
    """Silicon-only dual areas, integrated doping and oriented transport faces."""

    def __init__(self, mesh, doping, contacts, *, vt=VT, mu_n=MU_N):
        if set(doping) != set(mesh.regions) or not all(
                is_real_scalar(v) and isfinite(v) for v in doping.values()):
            raise ValueError("supply finite net doping for every silicon region")
        count = len(mesh.points)
        # Add the two material-side contributions before evaluating the flux.
        # A right triangle contributes zero across its hypotenuse.
        weights = dict.fromkeys(mesh.sides, 0.)
        integral = np.zeros(count)
        for nodes, region, factors in zip(mesh.cells, mesh.regions, mesh.weights):
            for i, j, w in zip(nodes, nodes[1:]+nodes[:1], factors):
                weights[tuple(sorted((i, j)))] += w
                part = w * dist(mesh.points[i], mesh.points[j])**2 / 4
                integral[[i, j]] += float(doping[region])*part
        self._init_transport(mesh, integral/mesh.areas, weights, contacts, vt, mu_n)

    def _init_transport(self, mesh, doping, weights, contacts, vt, mu_n):
        """Connect integrated silicon geometry to the same oriented SG flux rows."""
        self.mesh = mesh
        count = len(mesh.points)
        self.free = np.setdiff1d(np.arange(count), np.concatenate(contacts))
        if not len(self.free):
            raise ValueError("at least one free vertex is required")

        self.doping = doping
        self._neutral = np.arcsinh(self.doping/(2*NI))
        self.edges = np.array([e for e, w in weights.items() if w > 0])
        self.lengths = np.array([dist(mesh.points[i], mesh.points[j]) for i, j in self.edges])
        self.faces = self.lengths * np.array([w for w in weights.values() if w > 0])
        i, j = self.edges.T
        ids = np.arange(len(i))
        self._div = csr_matrix((np.r_[self.faces, -self.faces], (np.r_[i, j], np.r_[ids, ids])),
                               shape=(count, len(ids)))
        self._flux_rows = self._div[self.free]
        self._vol_q = Q*mesh.areas[self.free]
        scale = Q*max(NI, _norm(self.doping))
        self.charge_scale = scale*mesh.areas.sum()
        self.vt = vt
        self.current_scale = scale*max(mu_n, MU_P)*vt

    def _transport_blocks(self, u, potential, density, current, sign, mobility, shift=None):
        edges = self._transport_derivatives(u, potential, density, current, sign, mobility, shift)
        return tuple(self._flux_rows @ block[:, self.free] for block in edges)

    def _transport_derivatives(self, u, potential, density, current, sign, mobility, shift=None):
        """Edge partials on all vertices, including Dirichlet contacts."""
        # SG current = k B(t) expm1(delta), t = sign * (u_i - u_j).
        # Differentiate both endpoint factors before taking the divergence.
        i, j = self.edges.T
        t = sign*(u[i]-u[j])
        B, slope = np.array([bernoulli(float(x)) for x in t]).T
        k = sign*Q*mobility*self.vt*density[i]/self.lengths
        delta = potential[j]-potential[i]
        if shift is not None:
            delta -= shift[j]-shift[i]
        correction = k*slope*np.expm1(delta)

        def block(left, right):
            rows = np.arange(len(i))
            return csr_matrix((np.r_[left, right], (np.r_[rows, rows], np.r_[i, j])),
                              shape=(len(i), len(u)))

        return (block(sign*(current+correction), -sign*correction),
                block(-k*B, k*B*np.exp(delta)))


class Silicon2D(_SiliconBox):
    """Isothermal, fully ionized, two-terminal silicon with constant mobilities.

    Pass signed net doping (ND - NA in m^-3) per mesh region and two disjoint
    chains of exterior vertex indices. The first chain receives the bias.
    """

    def __init__(self, mesh: Mesh2D, doping, anode, cathode, *, srh=False):
        if not isinstance(srh, bool):
            raise ValueError("srh must be a boolean")
        self.srh = srh
        self.anode, self.cathode = _contact(mesh, anode), _contact(mesh, cathode)
        if np.intersect1d(self.anode, self.cathode).size:
            raise ValueError("contacts cannot share vertices")
        super().__init__(mesh, doping, (self.anode, self.cathode))
        self._K = mesh.stiffness(dict.fromkeys(mesh.regions, EPS*VT))[self.free][:, self.free]

    def _full(self, state, bias):
        if not is_real_scalar(bias) or not isfinite(bias):
            raise ValueError("expected a finite bias in V")
        v = bias/VT
        fields = np.zeros((3, len(self.doping)))
        fields[:, self.free] = state.reshape(3, len(self.free))
        fields[0, self.anode] = self._neutral[self.anode]+v
        fields[0, self.cathode] = self._neutral[self.cathode]
        fields[1, self.anode] = -v
        fields[2, self.cathode] = -v
        return fields

    def _fields(self, state, bias):
        u, a, b = self._full(state, bias)
        i, j = self.edges.T
        v = bias/VT
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            n, p, rate = _carriers(u, a, b, v, self.srh, _Arrays)
            local = (u[i], a[i], b[i], u[j], a[j], b[j])
            disp, jn, jp = edge_flux(local, v, self.lengths, _Arrays)
        return u, a, b, n, p, rate, disp, jn, jp

    def _balance(self, fields):
        _, _, _, n, p, rate, disp, jn, jp = fields
        source = self._vol_q*rate[self.free]
        charge = self._vol_q*(p-n+self.doping)[self.free]
        return np.concatenate(((self._flux_rows@disp - charge)/self.charge_scale,
                               (self._flux_rows@jn - source)/self.current_scale,
                               (self._flux_rows@jp + source)/self.current_scale))

    def residual(self, state, bias):
        return self._balance(self._fields(state, bias))

    def _assemble_ad(self, state, bias):
        """Independent edge-by-edge assembly. Contact fields are AD constants."""
        values = self._full(state, bias)
        ctx = ADContext("sparse")
        rows = np.full(values.shape, -1, dtype=int)
        rows[:, self.free] = np.arange(3*len(self.free)).reshape(3, -1)
        z = [tuple(ctx.Var(x, int(k)) for x, k in zip(column, ids))
             for column, ids in zip(values.T, rows.T)]
        system = Assembly(3*len(self.free))
        adapter = ADAdapter(system)
        c, s = self.charge_scale, self.current_scale
        v = bias/VT
        for (i, j), h, face in zip(self.edges, self.lengths, self.faces):
            flux = edge_flux(z[i]+z[j], v, float(h), SparseADVar)
            for left, right, value, scale in zip(rows[:, i], rows[:, j], flux, (c, s, s)):
                term = value*float(face/scale)
                if left >= 0:
                    adapter.add_ad(left, term)
                if right >= 0:
                    adapter.add_ad(right, -term)
        for i, q in zip(self.free, self._vol_q):
            n, p, rate = _carriers(*z[i], v, self.srh, SparseADVar)
            adapter.add_ad(rows[0, i], (n-p-float(self.doping[i]))*float(q/c))
            source = rate*float(q/s)
            adapter.add_ad(rows[1, i], -source)
            adapter.add_ad(rows[2, i], source)
        return system.finish()

    def assemble(self, state, bias, *, mode="analytic"):
        """Dimensionless residual and Jacobian by analytic blocks or sparse AD."""
        if mode == "sparse":
            return self._assemble_ad(state, bias)
        if mode != "analytic":
            raise ValueError("expected analytic or sparse")
        fields = self._fields(state, bias)
        u, a, b, n, p, rate, _, jn, jp = fields
        nu, na = self._transport_blocks(u, a, n, jn, 1, MU_N)
        pu, pb = self._transport_blocks(u, b, p, jp, -1, MU_P)
        n, p, rate = n[self.free], p[self.free], rate[self.free]
        q = self._vol_q
        cn, cp = diags(q*n), diags(q*p)
        # SRH derivatives in the shifted quasi-Fermi variables.
        denom = n+p+2*NI
        base = n*p/TAU if self.srh else 0.
        ru = diags(q*rate*(p-n)/denom)
        ra = diags(q*(base-rate*n)/denom)
        rb = diags(q*(base-rate*p)/denom)
        c, s = self.charge_scale, self.current_scale
        jac = bmat([[(self._K+cn+cp)/c, cn/c, -cp/c],
                    [(nu-ru)/s, (na-ra)/s, -rb/s],
                    [(pu+ru)/s, ra/s, (pb+rb)/s]], format="csr")
        return self._balance(fields), jac

    def _point(self, bias, state, iterations, update):
        fields = self._fields(state, bias)
        u, _, _, n, p, rate, disp, jn, jp = fields
        error = _norm(self._balance(fields))
        if (not all(np.isfinite(x).all() for x in fields) or min(n.min(), p.min()) <= 0
                or not isfinite(error) or error > 1e-10):
            raise ConvergenceError("invalid fields or unconverged 2D balance")
        flow = self._div @ (jn+jp)
        currents = tuple(float(flow[c].sum()) for c in (self.anode, self.cathode))
        imbalance = float(np.sum(abs(flow[self.free])))
        tol = 1e-7*np.sqrt(self.mesh.areas.sum()) + 1e-5*max(map(abs, currents))
        if (not all(map(isfinite, (*currents, imbalance, tol))) or
                max(imbalance, abs(sum(currents))) > tol):
            raise ConvergenceError(f"2D current imbalance exceeds {tol:g} A/m")
        return Point2D(self, bias, iterations, error, update, state, VT*u, n, p, rate,
                       disp/EPS, jn, jp, currents, imbalance)

    def equilibrium(self, *, max_iterations=50, linear_solver=None):
        """Zero quasi-Fermi differences. Verify all three equations after Poisson."""
        _check_limit(max_iterations)
        zeros = np.zeros(2*len(self.free))

        def residual(u):
            return self.residual(np.r_[u, zeros], 0.)[:len(u)]

        def jacobian(u):
            screening = 2*NI*self._vol_q*np.cosh(u)
            return (self._K + diags(screening))/self.charge_scale

        with solver_trial(linear_solver):
            initial = self._neutral[self.free]
            u, count, _, update = _newton(initial, residual, jacobian, max_iterations, linear_solver)
            return self._point(0., np.r_[u, zeros], count, update)

    def solve_bias(self, previous, bias, *, max_iterations=50, linear_solver=None,
                   mode="analytic"):
        """One damped coupled Newton solve seeded from a point on this device."""
        _check_limit(max_iterations)
        if mode not in ("analytic", "sparse"):
            raise ValueError("expected analytic or sparse")
        if not isinstance(previous, Point2D) or previous.device is not self:
            raise ValueError("previous point must belong to the same device")
        if not is_real_scalar(bias) or not isfinite(bias):
            raise ValueError("expected a finite bias in V")
        initial = previous.state.copy()
        u, a, b = initial.reshape(3, -1)
        delta = (bias-previous.bias)/VT
        left = self._neutral[self.anode].mean()+previous.bias/VT
        right = self._neutral[self.cathode].mean()
        fraction = np.clip((right-u)/(right-left), 0., 1.) if left != right else .5
        u += fraction*delta
        a -= fraction*delta
        b += (fraction-1.)*delta
        with solver_trial(linear_solver):
            state, count, _, update = _newton(
                initial, lambda z: self.residual(z, bias),
                lambda z: self.assemble(z, bias, mode=mode)[1],
                max_iterations, linear_solver, require_step=bias != previous.bias)
            return self._point(bias, state, count, update)

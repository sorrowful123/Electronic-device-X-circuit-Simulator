"""Long-channel nMOS, SI units. Intrinsic quasistatic terminal order G,D,B,S."""
from dataclasses import dataclass
from math import exp, expm1, hypot, isfinite, sqrt, ulp
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .mesh import is_real_scalar
from .mos import _remainder
from .pn import EPS, Q


@dataclass(frozen=True)
class Sheet:
    """Body-referenced surface potential (V), signed excess charges (C/m²), n_s (m⁻³)."""
    surface: object
    electrons: object
    bulk: object
    density: object


@dataclass(frozen=True)
class Response:
    currents: tuple
    charges: tuple
    shortening: object


@dataclass(frozen=True)
class PBChannel:
    """Uniform p-Si, fixed temperature. Defaults match the 27 °C TCAD sweep."""
    extrinsic = None  # Intrinsic device interface used by compact-ml Bench.

    cox: float = 3.453133e-11/9e-9
    flat_band: float = -.7101173014308552
    acceptors: float = 1.7e23
    intrinsic: float = 1.4500002953252312e16
    thermal_voltage: float = .0258641866305
    length: float = 5e-6
    width: float = 20e-6
    mobility: float = .067
    theta: float = 0.
    clm: float = 0.
    slope_factor: float = 1.3310228733805205  # Only in the CLM activation law.

    def __post_init__(self):
        positive = (self.cox, self.acceptors, self.intrinsic, self.thermal_voltage,
                    self.length, self.width, self.mobility, self.slope_factor)
        params = (*positive, self.flat_band, self.theta, self.clm)
        if (not all(is_real_scalar(a) and isfinite(a) for a in params)
                or min(positive) <= 0 or min(self.theta, self.clm) < 0):
            raise ValueError("invalid PB material, geometry or transport parameter")

    def _background(self, v):
        p = self.acceptors/2 + hypot(self.acceptors/2, self.intrinsic)
        if not -100. < v/self.thermal_voltage < 100.:
            raise ValueError("invalid quasi-Fermi voltage")
        n = self.intrinsic**2/p*exp(-v/self.thermal_voltage)
        if n > 1e-6*p:
            raise ValueError("PB channel requires low injection in the neutral bulk")
        return p, n

    def sheet(self, vgb, vn=0.):
        """One vertical slice. Both gate and electron quasi-Fermi voltages refer to B.

        Use the low-injection neutral background of the gradual-channel model.
        Differentiate the converged gate balance, never the root finder.
        """
        gate, v = float(vgb), float(vn)
        ut, cox = self.thermal_voltage, self.cox
        if not isfinite(gate):
            raise ValueError("expected a finite gate voltage")
        p, n = self._background(v)
        drive = gate-self.flat_band

        def balance(u):
            h = _field(u, p, n, ut)[0]
            return ut*u + u*h/cox - drive

        edge = min(100., max(-100., drive/ut))
        u = brentq(balance, min(0., edge), max(0., edge), xtol=ulp(0.))
        psi = u*ut
        h, frac = _field(u, p, n, ut)
        # D = u H, frac is the electron contribution to H². The H form
        # keeps both the value and its derivative regular through flat band.
        slope = EPS*Q*(p*_ratio(-u) + n*_ratio(u))/h
        dv = vn-v
        dpsi = (cox*(vgb-gate) + u*h*frac/(2*ut)*dv)/(cox+slope)
        dg = slope*dpsi - u*h*frac/(2*ut)*dv
        # Integrate excess electrons in potential space. Use the fundamental
        # theorem at the moving upper bound and differentiate n/H at fixed psi.
        integral = partial = 0.
        for t, w in _depth():
            z = t*u
            field, fn = _field(z, p, n, ut)
            piece = w*_ratio(z)/field
            integral += piece
            partial += piece*(1-.5*fn)
        e = -EPS*Q*n*(psi*integral + (_ratio(u)/h)*dpsi - u*partial*dv)
        density = n*exp(u)*(1+(dpsi-dv)/ut)
        return Sheet(psi+dpsi, e, -(u*h+dg)-e, density)

    def evaluate(self, vg, vd, vb, vs):
        """Return G,D,B,S currents (A) and charges (C), also for project duals.

        Low-field long channel. Integrate in the electron quasi-Fermi voltage,
        with the same current determining physical position for Ward–Dutton.
        """
        gate, v, start = vg-vb, vd-vs, vs-vb
        if not all(isfinite(float(x)) for x in (gate, v, start)):
            raise ValueError("expected finite terminal voltages")
        zero = 0.*gate + 0.*v + 0.*start
        area = self.width*self.length
        self._background(float(start))
        self._background(float(vd-vb))
        if float(gate) <= self.flat_band:
            # In accumulation a deficit of minority electrons is not a
            # conducting inversion layer. Assign all silicon charge to B.
            q = self.sheet(gate, start+.5*v)
            qb = area*(q.electrons+q.bulk)
            return Response((zero,)*4, (-qb, zero, qb, zero), zero)

        nodes, prefix = _channel_rule()
        sections = [self.sheet(gate, start+t*v) for t, _ in nodes]
        weights = [-w*q.electrons for (_, w), q in zip(nodes, sections)]
        avg = sum(weights)
        mass = [w/avg for w in weights]  # normalized increments of x/L_active
        mobile = [w*q.electrons for w, q in zip(mass, sections)]
        qm = sum(mobile)
        qb = sum(w*q.bulk for w, q in zip(mass, sections))
        qd = _moment(prefix, mass, mobile)
        mu = self.mobility/(1-self.theta*(qb+.5*qm)/self.cox)

        # Keep physical area when shortening the conducting interval.
        current = self.width*mu*v*avg/self.length
        u = zero
        if self.clm:
            left, right = self.sheet(gate, start), self.sheet(gate, vd-vb)
            ut = self.thermal_voltage
            delta = v-(right.surface-left.surface)
            drive = delta**2/((delta**2+(4*ut)**2)**.5+4*ut)
            h = -(left.electrons+right.electrons)/self.cox
            loss = self.clm*drive*h/(h + 4*self.slope_factor*ut)
            active = self.length/(self.length+loss)
            u = loss/(self.length+loss)
            current = current/active
            drain = .5*u*(1+v/(v*v+ut*ut)**.5)
            source = u-drain
            qd = (active*(source*qm+active*qd) + .5*source**2*left.electrons
                  + drain*(1-.5*drain)*right.electrons)
            qm = active*qm + source*left.electrons + drain*right.electrons
            qb = active*qb + source*left.bulk + drain*right.bulk
        charges = tuple(area*q for q in (-qm-qb, qd, qb, qm-qd))
        return Response((zero, current, zero, -current), charges, u)


def _ratio(u):
    return expm1(u)/u if u else 1.


def _field(u, p, n, ut):
    """Signed displacement divided by u, and the n fraction of its square."""
    if abs(u) < 1e-8:
        holes, electrons = p*(.5-u/6), n*(.5+u/6)
    else:
        holes = p*_remainder(-u)/(u*u)
        electrons = n*_remainder(u)/(u*u)
    total = holes+electrons
    return sqrt(2*EPS*Q*ut*total), electrons/total


@lru_cache(maxsize=1)
def _depth():
    x, w = np.polynomial.legendre.leggauss(64)
    return tuple(zip(((x+1)/2).tolist(), (w/2).tolist()))


@lru_cache(maxsize=1)
def _channel_rule():
    """Gaussian weights and integrated Lagrange basis up to each node."""
    order = 24
    x, weights = np.polynomial.legendre.leggauss(order)
    t = (x+1)/2
    leg = np.polynomial.legendre.legvander(x, order)
    # The quadrature weight of each column is already in its mass.
    prefix = t[:, None] + .5*(leg[:, 2:]-leg[:, :-2]) @ leg[:, 1:order].T
    return tuple(zip(t.tolist(), (weights/2).tolist())), prefix


def _moment(prefix, mass, mobile):
    """First spatial moment plus its product rule, including movement of x."""
    x = prefix @ np.asarray(mass, dtype=float)
    d = prefix.T @ np.asarray(mobile, dtype=float)
    return sum(float(a)*q + float(b)*(w-float(w))
               for a, q, b, w in zip(x, mobile, d, mass))

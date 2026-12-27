"""Four-terminal, quasi-static MOS study in SI. See docs/compact-v1.md.

Currents enter the device. Charges are signed terminal charges. Voltages can
be floats or first-order project duals. Geometry and temperature are scalar.
"""
from dataclasses import dataclass
from math import exp, expm1, isfinite

from . import local_slope as local, separated as sep
from .reference import TEMP, TOX


@dataclass(frozen=True)
class Response:
    currents: tuple
    charges: tuple
    shortening: object


def _activation(scale, voltage):
    # exp(-scale/voltage) and all its derivatives vanish as voltage -> 0+.
    value = float(voltage)
    if value <= scale/740:
        return 0.*voltage
    return exp(-scale/value)*(1+(scale/value**2)*sep._d(voltage))


def _diode(bias, ut):
    x = bias/ut
    v = min(40., float(x))
    return expm1(v)+exp(v)*(x-v)


def _junction_charge(v, potential):
    # Depletion grading m=1/2. Match C and dC/dV at forward bias phi/2.
    if float(v) <= .5*potential:
        return 2*v/(1+(1-v/potential)**.5)
    dv = v-.5*potential
    return potential/(1+.5**.5)+2**.5*dv*(1+.5*dv/potential)


@dataclass(frozen=True)
class Extrinsic:
    """Demo parameters. R (ohm m), C (F/m) and Is (A/m) scale by width."""

    resistance: float = 100e-6
    overlap: float = 2e-10
    junction: float = 5e-10
    potential: float = .8
    isat: float = 5e-10
    gate_a: float = 5e-7       # A/V² for E in V/m
    gate_b: float = 2.6e10     # V/m
    impact: float = .001
    impact_v: float = 3.       # V

    def __post_init__(self):
        if not all(0 <= x < float("inf") for x in vars(self).values()):
            raise ValueError("Invalid parasitic coefficient")
        if min(self.potential, self.gate_b, self.impact_v) <= 0:
            raise ValueError("Require positive potential and activation scales")

    def add(self, m, v, currents, charges, drive, orientation):
        # Work in NMOS coordinates. A branch updates both endpoints.
        g, d, b, s = v
        ut = sep.UT*m.temperature/TEMP
        ratio = m.temperature/TEMP
        isat = self.isat*m.width*ratio**3*exp(1.12*(1/sep.UT-1/ut))
        impact = self.impact*currents[1]*orientation*_activation(self.impact_v, drive)
        i, q = list(currents), list(charges)
        for pin, x, weight in ((1, d, .5*(1+orientation)), (3, s, .5*(1-orientation))):
            # Body diode and impact-ionization current have opposite signs.
            ib = isat*_diode(b-x, ut)-weight*impact
            qb = m.width*self.junction*_junction_charge(b-x, self.potential)
            field = (g-x)/TOX
            magnitude = field if float(field) >= 0. else -field
            ig = .5*m.width*m.length*self.gate_a*field*magnitude*_activation(self.gate_b, magnitude)
            qg = self.overlap*m.width*(g-x)
            i[0] += ig
            i[2] += ib
            i[pin] -= ig+ib
            q[0] += qg
            q[2] += qb
            q[pin] -= qg+qb
        return i, q


@dataclass(frozen=True)
class MOS:
    """Example card. clm is a length per volt, dibl scales the original shift.

    D and S are intrinsic pins. With an Extrinsic card, Bench places the
    resistors between these pins and the corresponding external nodes.
    """

    kind: str = "n"
    length: float = 1e-6
    width: float = sep.WIDTH
    temperature: float = TEMP
    clm: float = 50e-9
    dibl: float = 1.
    mobility: float | None = None
    vsat: float | None = None
    reference: float = .8405846781
    extrinsic: Extrinsic | None = None

    def __post_init__(self):
        if self.kind not in ("n", "p"):
            raise ValueError("Use n or p")
        for x in (self.length, self.width, self.temperature, self.mu0, self.speed):
            if not isfinite(x) or x <= 0:
                raise ValueError("Require finite positive geometry, T, mobility and speed")
        if not isfinite(self.reference) or not all(0 <= x < float("inf")
                                                    for x in (self.clm, self.dibl)):
            raise ValueError("Invalid gate reference, CLM or DIBL coefficient")

    @property
    def mu0(self):
        if self.mobility is not None:
            return self.mobility
        return .0662325092 if self.kind == "n" else .0331162546

    @property
    def speed(self):
        if self.vsat is not None:
            return self.vsat
        return sep.VSAT if self.kind == "n" else .8*sep.VSAT

    def evaluate(self, vg, vd, vb, vs):
        """Order G,D,B,S. Biases must admit a positive depletion potential."""
        polarity = 1 if self.kind == "n" else -1
        g, d, b, s = (polarity*x for x in (vg, vd, vb, vs))
        ratio = self.temperature/TEMP
        ut = sep.UT*ratio
        speed = self.speed/ratio**.5
        hs, hd, delta, k, nu, uc = sep._inputs(
            g, d, b, s, self.length, speed, ut=ut, mobility=self.mu0*ratio**-1.5,
            reference=self.reference-.0015*(self.temperature-TEMP), dibl=self.dibl)

        # The mismatch between quasi-Fermi and surface potential drops
        # measures loss of inversion at the collecting end. Keep physical L
        # in the DIBL and D-Avg equations and in the terminal charge weights.
        vds = d-s
        dh = delta+sep._d(hs)-sep._d(hd)
        drop = vds-dh/nu
        drive = drop*drop/((drop*drop+(4*ut)**2)**.5+4*ut)
        strength = (hs+hd)/(hs+hd+4*sep.N*ut)
        loss = self.clm*drive*strength
        active = self.length/(self.length+loss)
        u = loss/(self.length+loss)
        orientation = vds/(vds*vds+ut*ut)**.5
        drain = .5*u*(1+orientation)
        source = u-drain
        i, (_, qd, qb, qs), _ = local._channel(
            (hs, hd, delta, k, nu, uc*active), self.length, 96,
            False, 1., mapped=False, dc_only=False, thermal_ratio=ratio)

        # Map the main channel to x/L = source + active*xi. Each end
        # extension holds its endpoint sheet density over its own width.
        def depletion(h):
            z = k-h
            return 2*sep.GAMMA*z/((sep.GAMMA**2+4*z)**.5+sep.GAMMA)

        area = sep.WIDTH*self.length*sep.COX
        mobile = active*(qd+qs)-area*(source*hs+drain*hd)
        qd = (active*(source*(qd+qs)+active*qd)
              -area*(.5*source**2*hs+drain*(1-.5*drain)*hd))
        qb = active*qb-area*(source*depletion(hs)+drain*depletion(hd))
        scale = self.width/sep.WIDTH
        q = tuple(scale*x for x in (-mobile-qb, qd, qb, mobile-qd))
        current = scale*(speed/sep.VSAT)*i
        zero = 0.*current
        currents = (zero, current, zero, -current)
        if self.extrinsic is not None:
            currents, q = self.extrinsic.add(self, (g, d, b, s), currents, q, drive, orientation)
        return Response(tuple(polarity*x for x in currents), tuple(polarity*x for x in q), u)

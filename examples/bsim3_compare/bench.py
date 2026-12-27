"""Local DC, AC and backward Euler validation of compact-device stamps.

This bench has prescribed voltages and free KCL nodes. It is intentionally
independent of the shared solver, netlist and GUI. SI units throughout.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ADEngine import ADContext
from .compact import Extrinsic, MOS


@dataclass(frozen=True)
class Point:
    bench: object
    v: np.ndarray
    i: np.ndarray
    q: np.ndarray
    g: np.ndarray
    c: np.ndarray
    iterations: int

    @property
    def voltage(self):
        return dict(zip(self.bench.nodes, self.v))


class Bench:
    """Device tuples are (model, gate, drain, body, source). Repeated pins add."""

    def __init__(self, driven, devices, *, resistors=(), capacitors=()):
        self.nodes = list(driven)
        self.count = len(self.nodes)
        if not self.count or len(set(self.nodes)) != self.count:
            raise ValueError("Specify distinct voltage-driven nodes")
        self.devices = []
        self.internal_pins = []
        links = []

        def node(name):
            if not isinstance(name, str) or not name:
                raise ValueError("Use nonempty string node names")
            if name not in self.nodes:
                self.nodes.append(name)
            return self.nodes.index(name)

        for idx, (m, gate, drain, body, source) in enumerate(devices):
            pins = [node(x) for x in (gate, drain, body, source)]
            if m.extrinsic and m.extrinsic.resistance:
                for k in (1, 3):
                    internal = len(self.nodes)
                    self.nodes.append((idx, k))
                    self.internal_pins.append((internal, pins[k]))
                    links.append((internal, pins[k], m.width/m.extrinsic.resistance, 0.))
                    pins[k] = internal
            self.devices.append((m, np.array(pins)))
        for elements, resistor in ((resistors, True), (capacitors, False)):
            for a, b, x in elements:
                if not isfinite(x) or x <= 0. or a == b:
                    raise ValueError("Expected a positive R or C across two nodes")
                links.append((node(a), node(b), 1./x if resistor else 0., 0. if resistor else x))
        self.nodes = tuple(self.nodes)
        self.g = np.zeros((len(self.nodes),)*2)
        self.c = np.zeros_like(self.g)
        for a, b, g, c in links:
            for matrix, weight in ((self.g, g), (self.c, c)):
                matrix[a, a] += weight
                matrix[b, b] += weight
                matrix[a, b] -= weight
                matrix[b, a] -= weight

    def _stamp(self, v, iteration):
        g, c = self.g.copy(), self.c.copy()
        i, q = g @ v, c @ v
        ctx = ADContext("dense", 4)
        for model, pins in self.devices:
            r = model.evaluate(*(ctx.Var(v[p], k) for k, p in enumerate(pins)))
            for values, vector, matrix in ((r.currents, i, g), (r.charges, q, c)):
                for row, val in zip(pins, values):
                    vector[row] += float(val)
                    np.add.at(matrix[row], pins, val.getDeriv())
        return Point(self, v.copy(), i, q, g, c, iteration)

    def _solve(self, given, previous, rate):
        n = self.count
        if set(given) != set(self.nodes[:n]) or not all(map(isfinite, given.values())):
            raise ValueError("Supply all driven voltages and no free voltages")
        if previous is not None and previous.bench is not self:
            raise ValueError("History must belong to this bench")
        v = np.zeros(len(self.nodes)) if previous is None else previous.v.copy()
        v[:n] = [given[name] for name in self.nodes[:n]]
        if previous is None:
            v[n:] = .5*(v[:n].min()+v[:n].max())
            for internal, external in self.internal_pins:
                v[internal] = v[external]
        for iteration in range(61):
            point = self._stamp(v, iteration)
            residual = point.i[n:].copy()
            if rate:
                residual += rate*(point.q[n:]-previous.q[n:])
            # A small current alone can hide an unconstrained or high-Z node.
            try:
                step = np.linalg.solve((point.g+rate*point.c)[n:, n:], residual)
            except np.linalg.LinAlgError as error:
                raise ArithmeticError("Singular incremental KCL system") from error
            change = np.max(abs(step), initial=0.)
            if change <= 1e-9 and np.max(abs(residual), initial=0.) <= 1e-12:
                return point
            v[n:] -= step/max(1., change/.25)
        raise ArithmeticError("KCL did not converge within 60 Newton steps")

    def dc(self, given, initial=None):
        return self._solve(given, initial, 0.)

    def step(self, given, dt, previous):
        """Backward Euler. History changes only if the caller accepts the result."""
        if not 0. < dt < float("inf") or previous is None:
            raise ValueError("Need a positive time step and an accepted point")
        return self._solve(given, previous, 1./dt)

    def ac(self, point, drive, hz):
        """Small-signal voltages. Unspecified driven nodes have zero AC drive."""
        n = self.count
        if (point.bench is not self or not 0. <= hz < float("inf") or
                not set(drive).issubset(self.nodes[:n]) or not np.isfinite(list(drive.values())).all()):
            raise ValueError("Invalid AC inputs")
        y = point.g+2j*np.pi*hz*point.c
        v = np.array([drive.get(name, 0.) for name in self.nodes], dtype=complex)
        v[n:] = np.linalg.solve(y[n:, n:], -y[n:, :n] @ v[:n])
        return dict(zip(self.nodes, v))


def inverter(*, temperature=300.15, load=.5e-12, extrinsic=Extrinsic()):
    """One CMOS inverter with finite series R and an external load capacitance."""
    n = MOS("n", width=10e-6, temperature=temperature, extrinsic=extrinsic)
    p = MOS("p", width=20e-6, temperature=temperature, extrinsic=extrinsic)
    return Bench(("0", "in", "vdd"), ((n, "in", "out", "0", "0"),
                                      (p, "in", "out", "vdd", "vdd")),
                 capacitors=(("out", "0", load),))

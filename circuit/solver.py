"""Modified nodal analysis using the shared local residual/Jacobian assembler."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
import math
from numbers import Integral
from types import MappingProxyType
import warnings

import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from assembly import Assembly
from .elements import (Amplifier, Capacitor, CurrentSource, Diode, Inductor,
                       Resistor, VoltageSource, _real)


_AUXILIARY = (VoltageSource, Inductor, Amplifier)


class CircuitError(RuntimeError):
    """A circuit has no usable operating point or Newton failed to converge."""


@dataclass(frozen=True)
class Point:
    """One converged solution, with voltages in V and branch currents in A."""

    time: float
    voltage: Mapping[str, float]
    current: Mapping[str, float]
    iterations: int
    kcl_error: float
    voltage_error: float


def _samples(values, label):
    if isinstance(values, (Mapping, Set)):
        raise TypeError(f"{label} must be ordered")
    result = tuple(_real(value, label) for value in values)
    if not result:
        raise ValueError(f"empty {label}")
    return result


class Circuit:
    """MNA branches with a shared reference node '0'."""

    def __init__(self, *elements):
        nodes = {"0": 0}
        names = set()
        self._branches = []
        self._sources = {}
        for e in elements:
            if not isinstance(e, (*_AUXILIARY, CurrentSource, Resistor, Capacitor, Diode)):
                raise TypeError("unsupported element")
            if e.name in names:
                raise ValueError(f"duplicate element {e.name}")
            names.add(e.name)
            a = nodes.setdefault(e.p, len(nodes))
            b = nodes.setdefault(e.n, len(nodes))
            if isinstance(e, Amplifier):
                for node in (e.plus, e.minus):
                    nodes.setdefault(node, len(nodes))
            self._branches.append((e, a, b))
            if isinstance(e, (VoltageSource, CurrentSource)):
                self._sources[e.name] = e
        if not any(e.p == "0" or e.n == "0" for e in elements):
            raise ValueError("a circuit must include ground '0'")
        # Check ideal constraints before finite precision can mask singularity.
        connected = DisjointSet(nodes)
        for e in elements:
            if isinstance(e, _AUXILIARY) and not connected.merge(e.p, e.n):
                raise CircuitError(f"loop of ideal voltage constraints at {e.name}")
        for e in elements:
            if isinstance(e, (Resistor, Diode)):
                connected.merge(e.p, e.n)
        if connected.n_subsets > 1:
            floating = nodes.keys() - connected.subset("0")
            raise CircuitError(f"no DC path to ground from {sorted(floating)}")
        self._nodes = nodes
        aux = (e.name for e in elements if isinstance(e, _AUXILIARY))
        self._aux = {name: len(nodes) + k for k, name in enumerate(aux)}
        self._size = len(nodes) + len(self._aux)

    def dc(self, *, max_iterations=80) -> Point:
        """Operating point with sources sampled at t=0 and capacitors open."""
        return self._solve(0., max_iterations)[0]

    def dc_sweep(self, source: str, values, *, max_iterations=80) -> tuple[Point, ...]:
        """Override one independent source for each DC point in input order."""
        if source not in self._sources:
            raise ValueError(f"unknown source {source}")
        return tuple(self._solve(0., max_iterations, override={source: value})[0]
                     for value in _samples(values, "bias"))

    def transient(self, times, *, max_iterations=80) -> tuple[Point, ...]:
        """DC at the first time, then backward Euler on strictly increasing seconds."""
        times = _samples(times, "time")
        steps = [b - a for a, b in zip(times, times[1:])]
        if not steps or any(dt <= 0 or not math.isfinite(dt) for dt in steps):
            raise ValueError("expected at least two times with positive, finite intervals")
        point, state = self._solve(times[0], max_iterations)
        points = [point]
        for time, dt in zip(times[1:], steps):
            point, state = self._solve(time, max_iterations, previous=state, dt=dt)
            points.append(point)
        return tuple(points)

    def _assemble(self, x, sources, previous, dt):
        asm = Assembly(self._size)
        kcl = [[] for _ in self._nodes]
        currents = {}
        scale = np.zeros(self._size)
        for e, a, b in self._branches:
            v = float(x[a] - x[b])
            if isinstance(e, _AUXILIARY):
                k = self._aux[e.name]
                terms, g = (float(x[k]),), None
                asm.add_block([a, b], [k], [0., 0.], [[1], [-1]])
                columns, slopes = [a, b], [1., -1.]
                if isinstance(e, Amplifier):
                    u, w = self._nodes[e.plus], self._nodes[e.minus]
                    gain = float(e.gain)
                    target = gain * (x[u] - x[w])
                    columns.extend([u, w])
                    slopes.extend([-gain, gain])
                elif isinstance(e, Inductor):
                    factor = 0. if previous is None else float(e.inductance) / dt
                    target = 0. if previous is None else factor * (x[k] - previous[k])
                    columns.append(k)
                    slopes.append(-factor)
                else:
                    target = sources[e.name]
                asm.add_block([k], columns, [v - target], [slopes])
                scale[k] = abs(target)
            elif isinstance(e, Diode):
                terms, g = e._linearize(v)
            elif isinstance(e, Resistor):
                g = 1. / float(e.resistance)
                terms = (g * v,)
            elif isinstance(e, CurrentSource):
                terms, g = (sources[e.name],), None
            elif previous is None:  # DC capacitor
                terms, g = (0.,), None
            else:
                g = float(e.capacitance) / dt
                old_v = float(previous[a] - previous[b])
                terms = (g * (v - old_v),)
            if g is not None:
                asm.add_block([a, b], [a, b], [0., 0.], [[g, -g], [-g, g]])
            i = math.fsum(terms)
            kcl[a].extend(terms)
            kcl[b].extend(-term for term in terms)
            currents[e.name] = i
            scale[a] += abs(i)
            scale[b] += abs(i)
        # Accumulate once per node so small reverse currents survive cancellation.
        asm.add_block(range(len(kcl)), (), [math.fsum(row) for row in kcl], [()] * len(kcl))
        residual, jacobian = asm.finish()
        return residual, jacobian, scale, currents

    def _damping(self, x, step):
        # Bound the increase in forward junction bias, not the exponential itself.
        factor = 1.
        for e, a, b in self._branches:
            if isinstance(e, Diode):
                dv = step[a] - step[b]
                limit = max(0., x[b] - x[a]) + 4. * e.voltage_scale
                if dv > limit:
                    factor = min(factor, limit / dv)
        return factor

    def _solve(self, time, max_iterations, *, override=None, previous=None, dt=None):
        if (isinstance(max_iterations, (bool, np.timedelta64))
                or not isinstance(max_iterations, Integral) or max_iterations < 1):
            raise ValueError("max_iterations must be a positive integer")
        max_iterations = int(max_iterations)
        override = override or {}
        sources = {name: override[name] if name in override else e.at(time)
                   for name, e in self._sources.items()}
        x = np.zeros(self._size) if previous is None else previous.copy()
        n = len(self._nodes)
        # KCL rows have units of A, voltage-source equations have units of V.
        atol = np.full(self._size, 1e-12)
        atol[n:] = 1e-10
        step_atol = np.full(self._size, 1e-10)
        step_atol[n:] = 1e-12
        for iteration in range(max_iterations + 1):
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
                warnings.simplefilter("error", MatrixRankWarning)
                try:
                    r, j, scale, currents = self._assemble(x, sources, previous, dt)
                    # Keep ground in local stamps. Remove its row and column to fix V(0)=0.
                    step = np.zeros_like(x)
                    step[1:] = spsolve(j[1:, 1:], -r[1:])
                except MatrixRankWarning as exc:
                    raise CircuitError(f"singular circuit at t={time:g} s") from exc
                except (OverflowError, FloatingPointError, ValueError) as exc:
                    raise CircuitError(f"invalid circuit arithmetic at t={time:g} s: {exc}") from exc
                if not np.isfinite(step).all():
                    raise CircuitError(f"non-finite Newton correction at t={time:g} s")
                kcl = float(np.max(abs(r[1:n])))
                voltage_error = float(np.max(abs(r[n:]), initial=0.))
                # A small first correction can represent real charge injected on
                # every step. Discarding it repeatedly would freeze the voltage.
                if ((iteration or not step.any())
                        and np.all(abs(r[1:]) <= (atol + 1e-10 * scale)[1:])
                        and np.all(abs(step) <= step_atol + 1e-10 * abs(x))):
                    volts = {name: float(x[k]) for name, k in self._nodes.items()}
                    point = Point(time, MappingProxyType(volts), MappingProxyType(currents),
                                  iteration, kcl, voltage_error)
                    return point, x
                if iteration < max_iterations:
                    x += self._damping(x, step) * step
        raise CircuitError(f"Newton failed at t={time:g} s after {max_iterations} iterations "
                           f"(KCL {kcl:g} A, voltage {voltage_error:g} V)")

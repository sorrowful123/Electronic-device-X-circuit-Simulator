"""Modified nodal analysis using the shared local residual/Jacobian assembler."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
import math
from numbers import Integral
from types import MappingProxyType

import numpy as np
from scipy.cluster.hierarchy import DisjointSet

from assembly import Assembly, LinearSolveError, LinearSolver, solve_linear, solver_trial
from .elements import (Amplifier, Capacitor, CurrentSource, Diode, Inductor,
                       Resistor, VoltageSource, _real)


_AUXILIARY = (VoltageSource, Inductor, Amplifier)
_GAMMA = 1. - math.sqrt(.5)  # L-stable, stiffly accurate two-stage SDIRK
_METHODS = ("be", "trap", "bdf2", "sdirk2")


class CircuitError(RuntimeError):
    """A circuit has no usable operating point or Newton failed to converge."""


class _NewtonFailure(CircuitError):
    """An iteration limit can be retried with a shorter timestep."""


@dataclass(frozen=True)
class Point:
    """One converged solution, with voltages in V and branch currents in A."""

    time: float
    voltage: Mapping[str, float]
    current: Mapping[str, float]
    iterations: int
    kcl_error: float
    voltage_error: float
    method: str = "dc"
    extra_solves: int = 0

    @property
    def linear_solves(self):
        """Newton updates plus the final convergence check of each stage."""
        return self.extra_solves + self.iterations + (2 if self.method == "sdirk2" else 1)

    def _drop(self, element):
        return self.voltage[element.p] - self.voltage[element.n]


@dataclass(frozen=True)
class _Companion:
    """Current of a capacitor, or voltage of an inductor, at one stage."""

    slope: float
    old: float
    history: float

    def value(self, new, change=None):
        return self.slope * (new - self.old if change is None else change) + self.history


def _samples(values, label):
    if isinstance(values, (Mapping, Set)):
        raise TypeError(f"{label} must be ordered")
    result = tuple(_real(value, label) for value in values)
    if not result:
        raise ValueError(f"empty {label}")
    return result


class Circuit:
    """MNA branches with a shared reference node '0'."""

    def __init__(self, *elements, linear_solver: LinearSolver | None = None):
        self._linear_solver = linear_solver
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

    def vsvo(self, times, *, max_iterations=80, **options):
        """Adaptive BDF1/2 with requested output times and a separate trial log."""
        from .adaptive import integrate
        return integrate(self, times, max_iterations=max_iterations, **options)

    def transient(self, times, *, method="be", max_iterations=80, **options) -> tuple[Point, ...]:
        """DC at the first time, then be, trap, bdf2, sdirk2 or vsvo (seconds).

        BDF2 starts with BE, as does trap for ideal source/storage constraints.
        SDIRK2 also samples sources inside each interval.
        max_iterations is per stage. VSVO options apply only to adaptive runs.
        """
        if method == "vsvo":
            return self.vsvo(times, max_iterations=max_iterations, **options).points
        if options:
            raise TypeError("adaptive options require method='vsvo'")
        if not isinstance(method, str) or method not in _METHODS:
            raise ValueError(f"unknown transient method, choose from {_METHODS} or vsvo")
        times = _samples(times, "time")
        steps = [b - a for a, b in zip(times, times[1:])]
        if not steps or any(dt <= 0 or not math.isfinite(dt) for dt in steps):
            raise ValueError("expected at least two times with positive, finite intervals")
        start_be = method == "bdf2" or (method == "trap" and self._constrained_storage())
        point, state = self._solve(times[0], max_iterations)
        points = [point]
        for time, dt in zip(times[1:], steps):
            prev = points[-1]
            scheme = "be" if start_be and len(points) == 1 else method
            with solver_trial(self._linear_solver):
                extra_updates = 0
                if scheme == "sdirk2":
                    h = _GAMMA * dt
                    mid = prev.time + h
                    if not prev.time < mid < time:
                        raise ValueError("SDIRK2 stage time cannot be represented inside the interval")
                    stage, state = self._solve(mid, max_iterations, initial=state,
                                               companions=self._companions(prev, h))
                    extra_updates = stage.iterations
                    # y2 - yn = h k2 + (dt - h) k1. Stage 1 is only a Newton
                    # guess for stage 2. The reference state remains the step start.
                    models = self._companions(prev, h, derivative=stage, weight=(1 - _GAMMA) / _GAMMA)
                elif scheme == "bdf2":
                    models = self._companions(prev, dt, older=points[-2])
                elif scheme == "trap":
                    models = self._companions(prev, dt/2, derivative=prev, weight=1.)
                else:
                    models = self._companions(prev, dt)
                point, state = self._solve(time, max_iterations, initial=state, companions=models)
                points.append(replace(point, iterations=point.iterations + extra_updates, method=scheme))
        return tuple(points)

    def _constrained_storage(self):
        """Detect C/voltage-source loops and L/current-source cutsets.

        The DC derivative is zero but the ideal source can prescribe a
        nonzero initial slope. Trap would propagate that mismatch with
        alternating sign. Take one BE step to initialize the derivative.
        """
        nets = DisjointSet(self._nodes)
        for e, _, _ in self._branches:
            if isinstance(e, Capacitor):
                nets.merge(e.p, e.n)
        for e, _, _ in self._branches:
            if isinstance(e, (VoltageSource, Amplifier)) and not nets.merge(e.p, e.n):
                return True
        for e, _, _ in self._branches:
            if isinstance(e, (Resistor, Diode)):
                nets.merge(e.p, e.n)
        return any(isinstance(e, CurrentSource) and not nets.connected(e.p, e.n)
                   for e, _, _ in self._branches)

    def _companions(self, prev, h, *, older=None, derivative=None, weight=0.):
        """Freeze the history once per stage, outside the Newton iterations."""
        if h <= 0.:
            raise ValueError("stage interval is too small")
        if older is not None:
            # BDF2: (1+w) * new divided difference - w * old one.
            last = prev.time - older.time
            # Compute h / (last + h) without overflowing the sum.
            scale = max(last, h)
            weight = (h / scale) / (last / scale + h / scale)
        models = {}
        for e, _, _ in self._branches:
            if not isinstance(e, (Capacitor, Inductor)):
                continue
            cap = isinstance(e, Capacitor)
            size = float(e.capacitance if cap else e.inductance)
            old = prev._drop(e) if cap else prev.current[e.name]
            slope = size / h
            history = 0.
            if older is not None:
                earlier = older._drop(e) if cap else older.current[e.name]
                slope *= 1. + weight
                history = -weight * (size / last) * (old - earlier)
            elif derivative is not None:
                rate = derivative.current[e.name] if cap else derivative._drop(e)
                history = -weight * rate
            models[e.name] = _Companion(slope, old, history)
        return models

    def _assemble(self, x, sources, companions, increment=None):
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
                    model = companions[e.name] if companions is not None else None
                    di = increment[k] if increment is not None else None
                    target = model.value(x[k], di) if model else 0.
                    columns.append(k)
                    slopes.append(-model.slope if model else 0.)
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
            elif companions is None:  # DC capacitor
                terms, g = (0.,), None
            else:
                model = companions[e.name]
                dv = increment[a] - increment[b] if increment is not None else None
                terms, g = (model.value(v, dv),), model.slope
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

    def _solve(self, time, max_iterations, *, override=None, initial=None, companions=None,
               incremental=False):
        if (isinstance(max_iterations, (bool, np.timedelta64))
                or not isinstance(max_iterations, Integral) or max_iterations < 1):
            raise ValueError("max_iterations must be a positive integer")
        max_iterations = int(max_iterations)
        override = override or {}
        sources = {name: override[name] if name in override else e.at(time)
                   for name, e in self._sources.items()}
        x = np.zeros(self._size) if initial is None else initial.copy()
        # For short probes the change in a storage state can be smaller than
        # one ulp of its initial value. Accumulate it separately. In this mode
        # initial must be the state that defined the companion history.
        increment = np.zeros_like(x) if incremental else None
        n = len(self._nodes)
        # KCL rows have units of A, voltage-source equations have units of V.
        atol = np.full(self._size, 1e-12)
        atol[n:] = 1e-10
        step_atol = np.full(self._size, 1e-10)
        step_atol[n:] = 1e-12
        with solver_trial(self._linear_solver):
            for iteration in range(max_iterations + 1):
                with np.errstate(over="raise", invalid="raise"):
                    try:
                        r, j, scale, currents = self._assemble(x, sources, companions, increment)
                        # Keep ground in local stamps. Remove its row and column to fix V(0)=0.
                        step = np.zeros_like(x)
                        step[1:] = solve_linear(j[1:, 1:], -r[1:], solver=self._linear_solver)
                    except LinearSolveError as exc:
                        raise CircuitError(f"linear solve at t={time:g} s: {exc}") from exc
                    except (OverflowError, FloatingPointError, ValueError) as exc:
                        raise CircuitError(f"invalid circuit arithmetic at t={time:g} s: {exc}") from exc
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
                        update = self._damping(x, step) * step
                        if increment is None:
                            x += update
                        else:
                            increment += update
                            x = initial + increment
            raise _NewtonFailure(f"Newton failed at t={time:g} s after {max_iterations} iterations "
                                 f"(KCL {kcl:g} A, voltage {voltage_error:g} V)")

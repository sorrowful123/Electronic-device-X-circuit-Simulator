"""Adaptive BDF1/2 for the MNA solver. Times in seconds, states in V and A."""

from collections import deque
from dataclasses import dataclass, replace
import math
from numbers import Integral

from assembly import solver_trial
from .elements import Capacitor, Inductor, _real
from .solver import CircuitError, Point, _NewtonFailure, _samples


@dataclass(frozen=True)
class Attempt:
    start: float
    end: float
    order: int
    error: float | None
    reason: str
    linear_solves: int

    @property
    def accepted(self):
        return self.reason == "accepted"

    @property
    def step(self):
        return self.end - self.start


@dataclass(frozen=True)
class AdaptiveResult:
    points: tuple[Point, ...]
    attempts: tuple[Attempt, ...]
    kcl_error: float

    @property
    def accepted(self):
        return sum(a.accepted for a in self.attempts)

    @property
    def rejected(self):
        return len(self.attempts) - self.accepted

    @property
    def linear_solves(self):
        return sum(p.linear_solves for p in self.points)


def _errors(storage, history, trial, halves, rtol):
    """Weighted infinity norms of local state corrections for BDF1 and BDF2.

    On restart compare full BE against two half steps and check curvature.
    Subsequently use nonuniform second and third differences.
    """
    prev = history[-1]
    h = trial.time - prev.time
    first = second = 0.
    for element, atol in storage:
        def value(p):
            if isinstance(element, Capacitor):
                return p._drop(element)
            return p.current[element.name]

        y, old = value(trial), value(prev)
        scale = atol + rtol * max(abs(y), abs(old))
        if halves is not None:
            mid, refined = map(value, halves)
            # Both endpoint solves may already be at steady state when a
            # restart crosses a very fast transient. Check curvature as well.
            e1 = 2. * max(abs(y - refined), abs((mid - old) - (refined - mid)))
            e2 = 0.
        else:
            back, earlier = history[-2], history[-3]
            k, m = prev.time - back.time, back.time - earlier.time
            v = (old - value(back)) / k
            u = (value(back) - value(earlier)) / m
            delta = (y - old) - h * v
            w = h / (h + k)
            e1 = abs(w * delta)
            # h^2 (h+k) [y_n,y_{n-1},y_{n-2},y_{n-3}] / (1+w).
            e2 = abs((delta - (h+k) * (h/(k+m)) * (v-u)) * (h/(h+k+m)) / (1+w))
        if not all(map(math.isfinite, (e1, e2, scale))):
            raise CircuitError(f"non-finite VSVO error estimate at time {trial.time:g}")
        first = max(first, e1 / scale)
        second = max(second, e2 / scale)
    return first, second


def _factor(error, order):
    # Safety margin and bounded growth. For BDF2 the growth cap stays below
    # 1+sqrt(2), the constant-ratio parasitic-root threshold.
    return 2. if not error else min(2., max(.15, .85 * error ** (-1./(order+1))))


def _end_time(t, edge, h, lower, upper, carry):
    remaining = edge - t
    # Compensate repeated additions, including when the initial timestamp
    # is much larger than h. Commit the new carry only on acceptance.
    slack = min(.01*h, 2*max(math.ulp(t), math.ulp(t+h))) + 1e-12*h
    h += carry
    if remaining <= h + slack:
        end = edge
    else:
        if lower:
            # Reserve at least min_step for each interval still needed to
            # reach this edge, even if we can use max_step for all of them.
            count = math.ceil((remaining - h - slack) / upper)
            h = min(h, remaining - count * lower)
        if remaining < 1.1 * h and remaining / 2 >= lower:
            h = remaining / 2
        end = t + h
    if end - t < lower - slack:
        raise CircuitError(f"VSVO cannot reach {edge:g} s within min_step and max_step")
    if end <= t or end - t > upper + slack:
        raise CircuitError(f"VSVO cannot advance time within max_step at {t:g} s")
    return end, h - (end - t)


def integrate(net, times, *, rtol=1e-5, atol_v=1e-6, atol_i=1e-9,
              first_step=None, min_step=0., max_step=None, breakpoints=(),
              max_attempts=50000, max_iterations=80):
    """Return requested MNA points plus every attempted internal BDF step.

    rtol is dimensionless. atol_v and atol_i apply to capacitor voltages and
    inductor currents. Supply known interior waveform edges as breakpoints.
    Sources must be deterministic functions of time, including on retries.
    """
    times = _samples(times, "time")
    span = times[-1] - times[0]
    if not math.isfinite(span) or span <= 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("expected increasing times with a finite positive span")
    edges = tuple(_real(t, "breakpoint") for t in breakpoints) + (times[-1],)
    if any(b <= a for a, b in zip((times[0], *edges), edges)):
        raise ValueError("breakpoints must be increasing and interior to the time range")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, Integral) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    rtol = _real(rtol, "rtol", positive=True)
    atol_v = _real(atol_v, "atol_v", positive=True)
    atol_i = _real(atol_i, "atol_i", positive=True)
    lower = _real(min_step, "min_step")
    upper = span / 128 if max_step is None else _real(max_step, "max_step", positive=True)
    h = upper if first_step is None else _real(first_step, "first_step", positive=True)
    if lower < 0 or not lower <= h <= upper:
        raise ValueError("expected 0 <= min_step <= first_step <= max_step")

    storage = [(e, atol_v if isinstance(e, Capacitor) else atol_i)
               for e, _, _ in net._branches if isinstance(e, (Capacitor, Inductor))]
    initial, state = net._solve(times[0], max_iterations)
    history = deque([initial], maxlen=3)
    output, log = [initial], []
    peak_kcl = initial.kcl_error
    order, pending = 1, 0

    def advance(prev, guess, end, older=None, *, probe=False):
        models = net._companions(prev, end-prev.time, older=older)
        return net._solve(end, max_iterations, initial=guess, companions=models,
                          incremental=probe)

    for edge in edges:
        carry = 0.
        while history[-1].time < edge:
            prev = history[-1]
            t = prev.time
            if len(log) >= max_attempts:
                raise CircuitError(f"VSVO max_attempts exceeded at time {t:g} s")
            end, next_carry = _end_time(t, edge, h, lower, upper, carry)
            h = end - t
            older = history[-2] if order == 2 else None
            work = 0
            with solver_trial(net._linear_solver) as scope:
                try:
                    trial, candidate = advance(prev, state, end, older)
                    work += trial.linear_solves
                    halves = None
                    if storage and order == 1:
                        mid = t + .5 * h
                        if not t < mid < end:
                            raise CircuitError(f"VSVO cannot resolve half-step time at {t:g} s")
                        with solver_trial(net._linear_solver, temporary=True):
                            half, guess = advance(prev, state, mid)
                            work += half.linear_solves
                            refined, _ = advance(half, guess, end)
                            work += refined.linear_solves
                            halves = half, refined
                    e1, e2 = _errors(storage, history, trial, halves, rtol)
                    error = e1 if order == 1 else e2
                    reason = "accepted" if error <= 1. else "lte"
                except _NewtonFailure:
                    work += int(max_iterations) + 1
                    error, reason = None, "newton"
                log.append(Attempt(t, end, order, error, reason, work))
                if reason != "accepted":
                    scope.reject()
                    pending += work
                    if h <= lower * (1 + 1e-12):
                        raise CircuitError(f"VSVO {reason} rejection at min_step at time {t:g} s")
                    if error is None or error > 8.:
                        order = 1
                    shrink = .25 if error is None else min(.5, _factor(error, log[-1].order))
                    h = max(lower, h * shrink)
                    continue

                # Off-grid probes solve the same MNA constraints on a shorter
                # interval. Neither their solution nor their cost steers the driver.
                name = "be" if order == 1 else "bdf2"
                while times[len(output)] < end:
                    when = times[len(output)]
                    with solver_trial(net._linear_solver, temporary=True):
                        sample, _ = advance(prev, state, when, older, probe=True)
                    output.append(replace(sample, method=name, extra_solves=pending))
                    pending = 0
                    peak_kcl = max(peak_kcl, sample.kcl_error)
                pending += work
                if times[len(output)] == end:
                    output.append(replace(trial, method=name, extra_solves=pending-trial.linear_solves))
                    pending = 0
                peak_kcl = max(peak_kcl, trial.kcl_error)
                history.append(replace(trial, method=name))
                state = candidate
                carry = next_carry

            factor = _factor(error, order)
            if len(history) == 3:
                # Prefer second order unless the first-order estimate permits
                # a substantially larger step. Rebuild after a severe rejection.
                if order == 2 and _factor(e1, 1) > 1.5 * factor:
                    order = 1
                else:
                    order = 2
            h = min(upper, max(lower, h * factor))
        # An explicitly specified edge separates smooth pieces.
        history = deque([history[-1]], maxlen=3)
        order = 1
    return AdaptiveResult(tuple(output), tuple(log), peak_kcl)

"""Nested DC experiment with one free drain, a 50 mV supply and a series load.

The gate is fixed and both source and body are grounded. This reduction only
needs the absolute drain current and its drain derivative, in A and S.
"""

import argparse
from dataclasses import dataclass
from math import isfinite, ulp

from scipy.optimize import brentq

from circuit import Circuit, CircuitError, CurrentSource, Resistor, VoltageSource
from circuit.elements import _real
from device.nmos import NMOS
from device.nmos_dc import conductance

VDD = .05


@dataclass(frozen=True)
class Trial:
    drain: float          # V sent to the device
    current: float        # A into the drain
    gds: float            # S
    load_voltage: float   # V from MNA with the drain current held fixed
    kcl: float            # A at the trial voltage, not the MNA residual
    update: float         # V to add for the next trial
    mode: str


def solve_load(evaluate, resistance, *, initial=0., max_iterations=30):
    """Solve Vd = Vload(Id(Vd)) with a safeguarded scalar Newton iteration.

    evaluate(v) returns (Id, gds) for this fixed-gate experiment. Assume a
    continuous load residual with negative/positive signs at 0/VDD or an
    endpoint root. No assumption on the sign of gds alone is needed.
    """
    r = _real(resistance, "load resistance in ohms", positive=True)
    vd = _real(initial, "initial drain voltage")
    if not 0. <= vd <= VDD:
        raise ValueError("initial drain voltage must be within [0, 0.05] V")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("expected positive max_iterations")
    load = Circuit(VoltageSource("V", "supply", "0", VDD),
                   Resistor("R", "supply", "d", r),
                   CurrentSource("Id", "d", "0", 0.))
    trace = []
    lo, hi = 0., VDD
    for iteration in range(max_iterations+1):
        current, slope = evaluate(vd)
        current = _real(current, "drain current")
        slope = _real(slope, "drain conductance")
        point, = load.dc_sweep("Id", [current])
        vload = point.voltage["d"]
        # Vload = VDD - R*Id. This intermediate result may be outside [0,VDD].
        # Only the updated, safeguarded voltage goes back into the transistor.
        kcl = current - (VDD-vd)/r
        error = vd-vload
        tangent = 1.+r*slope
        if not all(map(isfinite, (kcl, error, tangent))):
            raise CircuitError("non-finite load residual or derivative")
        # A small residual alone can hide a large voltage error near R*gds=-1.
        # When the two slopes cancel to roundoff even a zero voltage residual
        # cannot certify the intersection. Still allow bisection away from it.
        unresolved = abs(tangent) <= 2*ulp(1.)
        if (abs(error) <= 1e-12 and abs(kcl)*r <= 16*ulp(VDD)+1e-10*abs(VDD-vd)
                and abs(error) <= 1e-11*abs(tangent)):
            if unresolved:
                raise CircuitError("load slope cancellation prevents resolving the voltage")
            trace.append(Trial(vd, current, slope, vload, kcl, 0., "converged"))
            return tuple(trace)
        if iteration == max_iterations:
            raise CircuitError(f"load Newton failed after {iteration} updates, KCL {kcl:g} A")
        if kcl > 0.:
            hi = vd
        else:
            lo = vd
        target = vd if unresolved else vd-error/tangent
        mode = "newton"
        if (not lo <= target <= hi or target == vd
                or any(t.drain == target for t in trace)):
            target = .5*(lo+hi)
            mode = "bisect"
        if target == vd:
            raise CircuitError(f"load step stagnated at {vd:g} V, KCL {kcl:g} A")
        trace.append(Trial(vd, current, slope, vload, kcl, target-vd, mode))
        vd = target


def load_line(current, resistance):
    """Independent current-only root on [0,VDD]. No circuit or slope input."""
    r = _real(resistance, "load resistance in ohms", positive=True)

    def residual(v):
        return _real(current(v), "drain current") - (VDD-v)/r

    return brentq(residual, 0., VDD, xtol=1e-15)


def tcad(equilibrium, width, resistance, *, method="direct", initial=0., seed="previous"):
    """Run one fixed-gate TCAD experiment. Width in metres, load in ohms.

    Choose continuation from the previous inner solve or restart every inner
    solve from thermal equilibrium. Do not silently switch after a failure.
    """
    width = _real(width, "width in metres", positive=True)
    if equilibrium.drain or equilibrium.source or equilibrium.body:
        raise ValueError("expected an equilibrium point with grounded D, S and B")
    if seed not in ("previous", "equilibrium"):
        raise ValueError("expected previous or equilibrium as the inner seed")
    previous = equilibrium

    def evaluate(v):
        nonlocal previous
        start = previous if seed == "previous" else equilibrium
        trial = start.device.solve(start, equilibrium.gate, v)
        slope = conductance(trial, method=method)[0, 0]
        previous = trial
        return width*trial.currents[0], width*slope

    return solve_load(evaluate, resistance, initial=initial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=float, default=.9, help="gate voltage in V")
    parser.add_argument("--width", type=float, default=1e-6, help="width in m")
    parser.add_argument("--length-um", type=float, default=.5, choices=(.5, 1.))
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--load", type=float, default=20e3, help="resistance in ohms")
    parser.add_argument("--method", choices=("direct", "adjoint"), default="direct")
    parser.add_argument("--seed", choices=("previous", "equilibrium"), default="previous")
    parser.add_argument("--initial", type=float, default=0., help="starting Vd in V")
    args = parser.parse_args()
    device = NMOS(args.length_um, args.level)
    eq = device.equilibrium(args.gate)
    trace = tcad(eq, args.width, args.load, method=args.method, initial=args.initial, seed=args.seed)
    print("k    Vd (V)        Id (A)       gds (S)      KCL (A)       update (V)    mode")
    for k, trial in enumerate(trace):
        print(f"{k:2} {trial.drain:12.6g} {trial.current:12.6g} {trial.gds:12.6g} "
              f"{trial.kcl:12.4g} {trial.update:12.4g}    {trial.mode}")

    def current(v):
        return args.width*device.solve(eq, eq.gate, v).currents[0]

    reference = load_line(current, args.load)
    delta = trace[-1].drain-reference
    print(f"Vd = {trace[-1].drain:.12g} V, load line {reference:.12g} V, delta {delta:g} V")
    if abs(delta) > 1e-11:
        raise CircuitError("load-line mismatch exceeds 10 pV")


if __name__ == "__main__":
    main()

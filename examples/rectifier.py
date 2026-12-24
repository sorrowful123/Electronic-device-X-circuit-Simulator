"""Half-wave rectifier. SI units except for the user-facing step in microseconds."""

import math

from circuit import Capacitor, Circuit, Diode, Resistor, VoltageSource


def rectifier(filtered=True):
    parts = [VoltageSource("V1", "in", "0", lambda t: 5 * math.sin(100 * math.pi * t)),
             Resistor("R1", "in", "anode", 100), Diode("D1", "anode", "out"),
             Resistor("R2", "out", "0", 1000)]
    if filtered:
        parts.append(Capacitor("C1", "out", "0", 47e-6))
    return Circuit(*parts)


def simulate(step_us=100, *, cycles=10, filtered=True, method="be"):
    """Run an integer number of 50 Hz periods, starting at the rising zero crossing."""
    if type(step_us) is not int or step_us <= 0 or 20000 % step_us:
        raise ValueError("step_us must divide 20000")
    if type(cycles) is not int or cycles < 1:
        raise ValueError("expected a positive cycle count")
    times = (us / 1e6 for us in range(0, 20000 * cycles + 1, step_us))
    return rectifier(filtered).transient(times, method=method)


def metrics(points):
    """Compare cycles. Only BE has a right-endpoint charge balance."""
    n = round(.02 / points[1].time)
    if len(points) <= 2*n:
        raise ValueError("need at least two full cycles")
    last = points[-n-1:]
    out = [p.voltage["out"] for p in last]
    mismatch = max(abs(v - p.voltage["out"]) for v, p in zip(out, points[-2*n-1:-n]))
    charge_error = None
    if all(p.method == "be" for p in last[1:]):
        charge = math.fsum((p.current["D1"] - p.current["R2"]) * (p.time - prev.time)
                           for prev, p in zip(last, last[1:]))
        stored = 47e-6 * (out[-1] - out[0]) if "C1" in last[0].current else 0.
        charge_error = abs(charge - stored)
    return dict(ripple=max(out) - min(out), peak=max(p.current["D1"] for p in last),
                period_error=mismatch, charge_error=charge_error,
                kcl=max(p.kcl_error for p in points))


if __name__ == "__main__":
    print("C      dt (us)  ripple (V)    peak (mA)   cycle Δ (V)   charge Δ (C)    KCL (A)")
    for cap, step in [(False, 50), (True, 200), (True, 100), (True, 50), (True, 25)]:
        m = metrics(simulate(step, filtered=cap))
        print(f"{'47uF' if cap else 'none':5} {step:7}  {m['ripple']:11.7f}  "
              f"{m['peak']*1000:11.7f}   {m['period_error']:.3e}     "
              f"{m['charge_error']:.3e}    {m['kcl']:.3e}")

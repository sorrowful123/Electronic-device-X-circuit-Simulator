"""Compare four MNA integrators at identical output times. Run as a module."""

import cmath
import math

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import solve_ivp
from scipy.special import wrightomega

from circuit import Capacitor, Circuit, Inductor, Resistor, VoltageSource
from .rectifier import simulate, metrics


METHODS = ("be", "trap", "bdf2", "sdirk2")
L, C = 1e-3, 1e-6
PERIOD = math.tau * math.sqrt(L * C)


def rc(method, steps=40):
    """Ramp from 0 to 1 V in one time constant. Exact endpoint exp(-1) V."""
    net = Circuit(VoltageSource("V", "in", "0", lambda t: t / .001),
                  Resistor("R", "in", "out", 1000.), Capacitor("C", "out", "0", 1e-6))
    return net.transient((.001 * k / steps for k in range(steps + 1)), method=method)


def tank():
    """One smooth excitation period followed by ten free oscillations."""
    def drive(t):
        return math.sin(math.pi * t / PERIOD)**2 if t < PERIOD else 0.

    return Circuit(VoltageSource("V", "in", "0", drive), Inductor("L", "in", "out", L),
                   Capacitor("C", "out", "0", C))


def lc(method, steps=40):
    return tank().transient((PERIOD * k / steps for k in range(11 * steps + 1)), method=method)


def lc_metrics(points):
    """Energy ratio and wrapped phase lag in degrees over the ten free cycles."""
    def phasor(p):
        return complex(p.voltage["out"], math.sqrt(L / C) * p.current["L"])

    relative = phasor(points[-1]) / phasor(points[(len(points) - 1) // 11])
    return dict(energy=abs(relative)**2, lag=math.degrees(cmath.phase(relative)))


def rectifier_reference(times):
    """Independent scalar ODE for the default 47 µF circuit, starting at zero.

    Eliminate the 100 ohm resistor and diode by solving
    I + Is = Is exp((Vin - Vout - R I)/a) with omega(z) = W(exp(z)).
    The reduced ODE has no algebraic nodes and can use explicit DOP853.
    """
    a = Boltzmann * 300. / elementary_charge
    saturation = 1e-12
    offset = math.log(100. * saturation / a)

    def current(t, v):
        bias = 5. * np.sin(100. * np.pi * t) - v + 100. * saturation
        return a / 100. * wrightomega(offset + bias / a) - saturation

    result = solve_ivp(lambda t, v: (current(t, v) - v / 1000.) / 47e-6,
                       (0., times[-1]), [0.], t_eval=times, method="DOP853",
                       rtol=1e-11, atol=1e-13, max_step=1e-4)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[0], current(result.t, result.y[0])


def compare():
    """Report solves including DC, internal stages and convergence checks."""
    reference_v, reference_i = rectifier_reference(np.arange(2001) / 1e4)
    print("RC ramp, 40 steps | LC, 40 steps/period | 47 uF rectifier, 10 periods, 100 us")
    print("method   RC err(mV)  LC energy(%) lag(deg)  ripple(V) peak(mA)  "
          "max dV(mV) max dI(mA)    solves RC/LC/rect")
    for method in METHODS:
        ramp = rc(method)
        tank = lc(method)
        wave = simulate(method=method)
        osc = lc_metrics(tank)
        data = metrics(wave)
        error = abs(ramp[-1].voltage["out"] - math.exp(-1))
        dv = max(abs(p.voltage["out"] - v) for p, v in zip(wave, reference_v))
        di = max(abs(p.current["D1"] - i) for p, i in zip(wave, reference_i))
        counts = [sum(p.linear_solves for p in run) for run in (ramp, tank, wave)]
        print(f"{method:7} {1000*error:10.6f} {100*osc['energy']:12.6f} {osc['lag']:8.3f}  "
              f"{data['ripple']:9.6f} {1000*data['peak']:8.4f} {1000*dv:11.6f} {1000*di:10.6f}"
              f"    {counts[0]}/{counts[1]}/{counts[2]}")


if __name__ == "__main__":
    compare()

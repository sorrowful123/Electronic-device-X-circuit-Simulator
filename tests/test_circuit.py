import math
import unittest

import numpy as np
from scipy.optimize import brentq

from circuit import (Capacitor, Circuit, CircuitError, CurrentSource, Diode,
                     Resistor, VoltageSource)


class OperatingPointTests(unittest.TestCase):
    def test_iteration_limit_uses_unbounded_integer_arithmetic(self):
        net = Circuit(VoltageSource("V", "a", "0", 1.))
        self.assertEqual(net.dc(max_iterations=np.int8(127)).voltage["a"], 1.)
        for limit in (0, -1, True, 1.5, np.timedelta64(1)):
            with self.assertRaises(ValueError):
                net.dc(max_iterations=limit)

    def test_divider_uses_source_branch_and_opens_capacitor(self):
        dc = Circuit(VoltageSource("V1", "in", "0", 1.),
                     Resistor("R1", "in", "out", 1e3),
                     Resistor("R2", "out", "0", 1e3),
                     Capacitor("C1", "out", "0", 1e-6)).dc()
        self.assertEqual(dc.voltage["0"], 0.)
        self.assertAlmostEqual(dc.voltage["out"], .5)
        self.assertAlmostEqual(dc.current["V1"], -5e-4)
        self.assertAlmostEqual(dc.current["R1"], 5e-4)
        self.assertEqual(dc.current["C1"], 0.)
        self.assertLess(dc.kcl_error, 1e-14)
        self.assertLess(dc.voltage_error, 1e-14)
        with self.assertRaises(TypeError):
            dc.voltage["out"] = 2.

    def test_ungrounded_voltage_source_and_current_source_directions(self):
        net = Circuit(VoltageSource("V", "a", "b", 3.),
                      Resistor("Rp", "a", "0", 1e3),
                      Resistor("Rn", "b", "0", 2e3),
                      CurrentSource("I", "0", "b", .003))
        dc = net.dc()
        self.assertAlmostEqual(dc.voltage["a"], 3.)
        self.assertAlmostEqual(dc.voltage["b"], 0.)
        self.assertAlmostEqual(dc.current["V"], -.003)
        points = net.dc_sweep("I", [0, .003])
        self.assertAlmostEqual(points[0].voltage["a"], 1.)
        self.assertAlmostEqual(points[0].voltage["b"], -2.)
        self.assertEqual(points[1].current, dc.current)
        self.assertEqual(net.dc().current, dc.current)

    def test_rejects_floating_nodes_even_with_zero_residual(self):
        for bad in [(Capacitor("C", "a", "0", 1.),),
                    (Resistor("R", "a", "b", 1234.),
                     CurrentSource("I", "a", "0", 0.)),
                    (VoltageSource("V", "a", "0", 1.),
                     VoltageSource("V2", "0", "a", -1.))]:
            with self.subTest(bad=bad), self.assertRaises(CircuitError):
                Circuit(*bad).dc()

    def test_consistent_voltage_loop_has_indeterminate_source_currents(self):
        with self.assertRaises(CircuitError):
            Circuit(Resistor("Ra", "a", "0", .3), Resistor("Rb", "b", "a", 5.),
                    VoltageSource("Vb", "b", "0", 2.), VoltageSource("Vab", "a", "b", -1.),
                    VoltageSource("Va", "0", "a", -1.)).dc()

    def test_parameter_and_topology_errors(self):
        for value in (0., -1., math.inf, math.nan, True, "2"):
            for kind in (Resistor, Capacitor, Diode):
                with self.subTest(value=value, kind=kind), self.assertRaises((TypeError, ValueError)):
                    Circuit(kind("e", "a", "0", value)).dc()
        for kind, args in [(VoltageSource, ("V", "n", "n", 1.)),
                           (Resistor, ("", "x", "0", 1.)), (Resistor, ("R", None, "0", 1.)),
                           (CurrentSource, ("I", "x", "0", math.nan))]:
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                kind(*args)
        for args in [(), (Resistor("R", "n", "0", 1.), Resistor("R", "n", "0", 2.)),
                     (Resistor("R", "x", "y", 2.),), (object(),)]:
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                Circuit(*args)
        net = Circuit(VoltageSource("V", "in", "0", 1.), Resistor("R", "in", "0", 1.))
        for name, values in [("V", []), ("R", [1.]), ("X", [2.]), ("V", [0., np.nan]),
                             ("V", [[1.]]), ("V", {0, 1})]:
            with self.subTest(name=name, values=values), self.assertRaises((TypeError, ValueError)):
                net.dc_sweep(name, values)


class DiodeTests(unittest.TestCase):
    def test_saturation_current_is_an_asymptote_not_a_finite_root(self):
        net = Circuit(Diode("D", "a", "0"), CurrentSource("I", "a", "0", 1e-12))
        with self.assertRaises(CircuitError):
            net.dc()

    def test_reverse_tail_sets_bias_when_saturation_currents_cancel(self):
        net = Circuit(VoltageSource("hi", "h", "0", 5.), VoltageSource("lo", "l", "0", 1.),
                      Diode("D1", "0", "x"), Diode("D2", "l", "x"),
                      Diode("D3", "x", "h", 2e-12))
        # 2 exp((x-5)/VT) = exp(-x/VT) + exp((1-x)/VT).
        self.assertAlmostEqual(net.dc().voltage["x"], 2.9910403796181, delta=1e-9)

    def test_sweep_series_diode_against_scalar_root_including_large_step(self):
        net = Circuit(VoltageSource("V", "in", "0", 0.),
                      Resistor("R", "in", "out", 1e3), Diode("D", "out", "0", 1e-12))
        biases = [-2., 0., .4, .7, 5., 24., -1.]
        for v, point in zip(biases, net.dc_sweep("V", biases), strict=True):
            with self.subTest(v=v):
                def balance(u):
                    return (u - v) / 1e3 + 1e-12 * math.expm1(u / .025851999786435535)
                root = brentq(balance, -3., .9, xtol=1e-15)
                self.assertAlmostEqual(point.voltage["out"], root, delta=1e-10)
                self.assertAlmostEqual(point.current["D"], (v-root) / 1e3, delta=1e-12)
                self.assertAlmostEqual(point.current["R"], -point.current["V"], delta=1e-12)
                self.assertLess(point.kcl_error, 1e-12)

    def test_current_driven_diode_uses_temperature_ideality_and_accurate_slope(self):
        d = Diode("D", "a", "0", 2e-10, ideality=1.5, temperature_k=320.)
        dc = Circuit(d, CurrentSource("I", "0", "a", .001)).dc()
        u = dc.voltage["a"]
        vt = 1.5 * 320. * 8.617333262145179e-5
        self.assertAlmostEqual(u, vt * math.log1p(.001 / 2e-10), delta=1e-10)
        h = 1e-6
        slope = (d.iv(u+h)[0] - d.iv(u-h)[0]) / (2*h)
        self.assertAlmostEqual(d.iv(u)[1], slope, delta=1e-10)
        self.assertGreater(d.iv(1e-19)[0], 0.)

    def test_impossible_bias_and_iteration_exhaustion_are_failures(self):
        d = Diode("D", "a", "0", 1e-12)
        with self.assertRaises(CircuitError):
            Circuit(d, CurrentSource("I", "a", "0", .01)).dc()
        with self.assertRaises(CircuitError):
            Circuit(d, CurrentSource("I", "0", "a", .01)).dc(max_iterations=1)
        for kw in (dict(temperature_k=0), dict(ideality=-1)):
            with self.assertRaises(ValueError):
                Diode("D", "a", "0", **kw)


class TransientTests(unittest.TestCase):
    def test_small_increments_do_not_disappear_below_newton_tolerance(self):
        net = Circuit(CurrentSource("I", "0", "a", lambda t: 5e-13 if t else 0.),
                      Resistor("R", "a", "0", 1e9), Capacitor("C", "a", "0", 1e-10))
        end = net.transient(np.linspace(0., 1e-6, 101))[-1]
        expected = 5e-4 * -math.expm1(-100 * math.log1p(1e-7))
        self.assertAlmostEqual(end.voltage["a"], expected, delta=1e-19)

    def test_step_charge_and_discharge_use_actual_interval_and_last_accepted_bias(self):
        net = Circuit(VoltageSource("Vs", "in", "0", lambda t: float(0 < t < .003)),
                      Resistor("R", "in", "out", 1e3), Capacitor("C", "out", "0", 1e-6))
        # tau=1 ms. Starting from 0, dt/tau = 1, 1/2, 3/2.
        points = net.transient([0., .001, .0015, .003])
        for p, v, i in zip(points, [0., .5, 2/3, 4/15], [0., .5, 1/3, -4/15], strict=True):
            self.assertAlmostEqual(p.voltage["out"], v, delta=1e-12)
            self.assertAlmostEqual(p.current["C"], i * 1e-3, delta=1e-14)
            self.assertAlmostEqual(p.current["Vs"], -p.current["C"], delta=1e-14)
        self.assertEqual(points[-1].time, .003)

    def test_both_capacitor_terminals_move_from_nonzero_dc_bias(self):
        # At t=0, V(a)=2 and V(b)=0. At t=1 ms the lower plate rises to 1 V.
        net = Circuit(CurrentSource("I", "0", "a", .002),
                      Resistor("R", "a", "0", 1e3), Capacitor("C", "a", "b", 1e-6),
                      VoltageSource("V", "b", "0", lambda t: float(t > 0.)))
        start, end = net.transient([0., .001])
        self.assertAlmostEqual(start.voltage["a"], 2.)
        self.assertAlmostEqual(start.current["C"], 0.)
        self.assertAlmostEqual(end.voltage["a"], 2.5)
        self.assertAlmostEqual(end.current["C"], -.0005)

    def test_rc_agrees_with_exponential_at_first_order(self):
        net = Circuit(VoltageSource("V", "in", "0", lambda t: float(t > 0.)),
                      Resistor("R", "in", "out", 1e3), Capacitor("C", "out", "0", 1e-6))
        errors = []
        for count in [10, 20, 40]:
            point = net.transient(np.linspace(0, .001, count+1))[-1]
            errors.append(abs(point.voltage["out"] - (1. - math.exp(-1.))))
        for e, f in zip(errors, errors[1:]):
            self.assertTrue(1.9 < e/f < 2.05)
        self.assertLess(errors[-1], .005)

    def test_nonlinear_clamp_keeps_history_fixed_during_newton(self):
        calls = []

        def pulse(t):
            calls.append(t)
            return 5. if 0. < t < .001 else 0.

        net = Circuit(VoltageSource("V", "a", "0", pulse), Resistor("R", "a", "b", 1e3),
                      Diode("D", "b", "0"), Capacitor("C", "b", "0", 1e-6))
        times = [0., .0002, .0004, .0008, .001, .002]
        points = net.transient(times)
        self.assertEqual(calls, times)
        self.assertGreater(points[1].iterations, 2)
        self.assertTrue(.53 < points[1].voltage["b"] < .58)
        self.assertLess(points[-1].voltage["b"], .3)
        for prev, p in zip(points, points[1:]):
            with self.subTest(t=p.time):
                cap = 1e-6 * (p.voltage["b"] - prev.voltage["b"]) / (p.time - prev.time)
                self.assertAlmostEqual(p.current["C"], cap, delta=1e-14)
                self.assertAlmostEqual(p.current["R"], p.current["D"] + cap, delta=2e-12)

    def test_rejects_bad_times_or_waveform_and_reports_failure_time(self):
        net = Circuit(VoltageSource("V", "a", "0", 1.))
        for times in [[], [1.], [0., .5, .5], [0., -1.], [0., math.inf], [0., True],
                      [0., .001, .0001], {1., 2.}]:
            with self.subTest(times=times), self.assertRaises((TypeError, ValueError)):
                net.transient(times)
        net = Circuit(VoltageSource("V", "a", "0", lambda t: math.nan if t > 0 else 0.))
        with self.assertRaises(ValueError):
            net.transient([0., .001])
        net = Circuit(CurrentSource("I", "0", "a", lambda t: t), Diode("D", "a", "0"))
        with self.assertRaisesRegex(CircuitError, "0.001"):
            net.transient([0., .001], max_iterations=1)
        self.assertAlmostEqual(net.dc().voltage["a"], 0.)

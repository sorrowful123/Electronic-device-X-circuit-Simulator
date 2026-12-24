import math
import unittest

from circuit import (Capacitor, Circuit, CircuitError, CurrentSource, Diode, Inductor,
                     Resistor, VoltageSource)


def ramp(storage, source=lambda t: t):
    return Circuit(VoltageSource("V", "in", "0", source), Resistor("R", "in", "b", 1.),
                   storage("X", "b", "0", 1.))


class TransientMethods(unittest.TestCase):
    def test_bdf2_weights_are_invariant_to_time_scale(self):
        for s in (1., 1e308):
            net = Circuit(VoltageSource("V", "in", "0", lambda t: t/s + 1),
                          Resistor("R", "in", "out", 1.), Capacitor("C", "out", "0", s))
            y = net.transient([-s, 0., s], method="bdf2")[-1].voltage["out"]
            self.assertAlmostEqual(y, 1.2)

    def test_trap_starts_constrained_storage_without_alternating_dc_error(self):
        omega = 100 * math.pi
        for source, kind in ((VoltageSource, Capacitor), (CurrentSource, Inductor)):
            with self.subTest(kind=kind):
                net = Circuit(source("S", "a", "0", lambda t: math.sin(omega*t)),
                              kind("X", "a", "0", 1e-6))
                points = net.transient([k/5000 for k in range(101)], method="trap")
                for p in points[1:]:
                    y = p.current["X"] if kind is Capacitor else -p.voltage["a"]
                    self.assertAlmostEqual(y, 1e-6*omega*math.cos(omega*p.time), delta=5e-7)
                self.assertEqual([p.method for p in points[:3]], ["dc", "be", "trap"])
        self.assertEqual(ramp(Capacitor).transient([0, 1], method="trap")[1].method, "trap")

    def test_default_and_bad_method(self):
        c = ramp(Capacitor)
        times = (0., 1., 3.)
        self.assertEqual(c.transient(times), c.transient(times, method="be"))
        for bad in ("", "auto", "rk4", [], None, True):
            with self.subTest(method=bad), self.assertRaisesRegex(ValueError, "method"):
                c.transient(times, method=bad)

    def test_nonuniform_steps_and_history(self):
        # v_C and i_L both obey y' = t - y. First interval 1, next 2.
        for kind in (Capacitor, Inductor):
            for method, first, last in (("be", .5, 13/6), ("trap", 1/3, 2.),
                                        ("bdf2", .5, 45/22)):
                with self.subTest(kind=kind, method=method):
                    points = ramp(kind).transient([0., 1., 3.], method=method)
                    for p, y in zip(points, (0., first, last)):
                        value = p.voltage["b"] if kind is Capacitor else p.current["X"]
                        self.assertAlmostEqual(value, y)
                        self.assertAlmostEqual(p.current["X"], p.current["R"])

    def test_sdirk_stages_and_linear_solve_count(self):
        gamma = 1 - math.sqrt(.5)
        for kind in (Capacitor, Inductor):
            times = []
            def source(t):
                times.append(t)
                return t - 2.
            points = ramp(kind, source).transient([2., 3., 5.], method="sdirk2")
            self.assertEqual([p.time for p in points], [2., 3., 5.])
            self.assertEqual(len(times), 5)
            for t, expected in zip(times, (2., 2.+gamma, 3., 3.+2*gamma, 5.)):
                self.assertAlmostEqual(t, expected)
            # y = t-1+exp(-t) for a ramp starting at relative time zero.
            decay = 1.
            for h, p in zip((1., 2.), points[1:]):
                decay *= (1-(1-2*gamma)*h)/(1+gamma*h)**2
                value = p.voltage["b"] if kind is Capacitor else p.current["X"]
                self.assertAlmostEqual(value, p.time-3.+decay)
                self.assertEqual(p.iterations, 2)
                self.assertEqual(p.linear_solves, 4)
                self.assertLess(p.kcl_error, 1e-12)

    def test_stage_failure_does_not_advance(self):
        samples = []
        def source(t):
            samples.append(t)
            return 5. if 0. < t < 1. else 0.
        c = Circuit(VoltageSource("V", "in", "0", source), Resistor("R", "in", "b", 1e3),
                    Diode("D", "b", "0"), Capacitor("C", "b", "0", 1e-6))
        with self.assertRaisesRegex(CircuitError, "t=0.29289"):
            c.transient([0., 1., 2.], method="sdirk2", max_iterations=1)
        self.assertEqual(len(samples), 2)
        self.assertEqual(c.dc().voltage["b"], 0.)

    def test_sdirk_requires_representable_interior_time(self):
        with self.assertRaisesRegex(ValueError, "stage"):
            ramp(Capacitor).transient([1., math.nextafter(1., 2.)], method="sdirk2")


class MethodComparison(unittest.TestCase):
    def test_smooth_rc_order(self):
        from examples.transient_methods import rc
        for method in ("be", "trap", "bdf2", "sdirk2"):
            with self.subTest(method=method):
                errors = [abs(rc(method, n)[-1].voltage["out"] - math.exp(-1))
                          for n in (20, 40, 80)]
                for a, b in zip(errors, errors[1:]):
                    self.assertAlmostEqual(a / b, 2 if method == "be" else 4, delta=.25)

    def test_lossless_lc_energy_and_phase(self):
        from examples.transient_methods import lc, lc_metrics
        results = {}
        for method in ("be", "trap", "bdf2", "sdirk2"):
            points = lc(method)
            self.assertEqual(len(points), 441)
            self.assertLess(max(p.kcl_error for p in points), 1e-10)
            results[method] = lc_metrics(points)
        self.assertAlmostEqual(results["trap"]["energy"], 1., places=11)
        self.assertAlmostEqual(results["trap"]["lag"], 7.37493, places=4)
        self.assertAlmostEqual(results["be"]["energy"], 5.83058e-5, places=9)
        self.assertTrue(.8 < results["bdf2"]["energy"] < .95)
        self.assertTrue(.995 < results["sdirk2"]["energy"] < 1.)
        self.assertLess(abs(results["sdirk2"]["lag"]), 4.)

    def test_nonlinear_rectifier_against_reduced_ode(self):
        from examples.transient_methods import rectifier_reference
        from examples.rectifier import simulate, metrics
        times = [i / 10000 for i in range(401)]
        voltage, current = rectifier_reference(times)
        diode = Diode("D", "a", "b")
        for t, v, i in zip(times, voltage, current):
            vd = 5 * math.sin(100 * math.pi * t) - v - 100 * i
            self.assertAlmostEqual(diode.iv(vd)[0], i, delta=1e-12)
        for method in ("be", "trap", "bdf2", "sdirk2"):
            with self.subTest(method=method):
                points = simulate(100, cycles=2, method=method)
                self.assertEqual([p.time for p in points], times)
                self.assertLess(max(abs(p.voltage["out"]-v) for p,v in zip(points, voltage)),
                                .035 if method == "be" else .005)
                self.assertLess(max(p.kcl_error for p in points), 1e-10)
                self.assertEqual(metrics(points)["charge_error"] is None, method != "be")

import math
import unittest

from circuit import (Capacitor, Circuit, CircuitError, Diode, Inductor,
                     Resistor, VoltageSource)


def ramp(storage, source=lambda t: t):
    return Circuit(VoltageSource("V", "in", "0", source), Resistor("R", "in", "b", 1.),
                   storage("X", "b", "0", 1.))


class TransientMethods(unittest.TestCase):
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
